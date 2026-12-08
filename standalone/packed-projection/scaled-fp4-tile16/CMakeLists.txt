cmake_minimum_required(VERSION 3.20)
project(FrozenOperator NONE)

set(STSLC "" CACHE FILEPATH "StSL compiler")
set(STSL_STDLIB "" CACHE PATH "Matching StSL standard library")
if(NOT EXISTS "${STSLC}" OR NOT IS_DIRECTORY "${STSL_STDLIB}")
    message(FATAL_ERROR "Set STSLC and STSL_STDLIB to the matching StSL SDK")
endif()

add_custom_command(
    OUTPUT operator.ptx reflection.json
    COMMAND "${STSLC}" "${CMAKE_CURRENT_SOURCE_DIR}/operator.stsl"
        --entry core_scaled_fp4_linear_mmq_i8_tile16 --target ptx --stdlib-root "${STSL_STDLIB}"
        --reflection reflection.json -o operator.ptx "--backend" "api" "--numeric" "precise" "--hardware-pack" "cuda.sm89" "--profile" "sm_6_6" "--allow-inline-ptx" "--" "-D" "BASICX_SPX_CUDA_HALF_RNE=1"
    DEPENDS operator.stsl "${STSLC}"
    VERBATIM
)
add_custom_target(operator ALL DEPENDS operator.ptx reflection.json)

option(BUILD_CUDA_SMOKE "Build the independent CUDA Driver test" OFF)
if(BUILD_CUDA_SMOKE)
    enable_language(C)
    find_package(CUDAToolkit REQUIRED)
    add_executable(packed_projection_smoke packed_projection_smoke.c)
    target_compile_definitions(packed_projection_smoke PRIVATE
        SPX_EXPORT_ENTRY="core_scaled_fp4_linear_mmq_i8_tile16" SPX_EXPORT_TILE=16 SPX_EXPORT_CODEC=2)
    target_link_libraries(packed_projection_smoke PRIVATE CUDA::cuda_driver)
    add_dependencies(packed_projection_smoke operator)
    enable_testing()
    add_test(NAME packed_projection COMMAND packed_projection_smoke "${CMAKE_CURRENT_BINARY_DIR}/operator.ptx")
endif()
