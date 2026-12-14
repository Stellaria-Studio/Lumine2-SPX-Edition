# BasicX Backend SDK · Build 0B01

> For backend development, use the [BasicX SDK Developer Preview](https://github.com/Stellaria-Studio/Lumine2-SPX-Edition/releases/tag/sdk-0B01-dev5). [Run the original MP3.5b1 or MP3.5b2 model with your registered backend](../sdk/developer/MODEL.md) on Windows x64 or Linux x86-64. macOS includes graph and operator tools. The legacy service does not load developer modules.

This is a developer preview of registration ABI 1. The example exports one contiguous FP32 host square. It exercises the same registration and borrowed-view structures as BasicX. No game, Python runtime or GPU is needed for the C conformance test.

```sh
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Use CMake 3.18+ with a C11 compiler. Build on Windows with the x64 MSVC developer shell. On Linux and macOS use GCC or Clang. On a developer machine, exercise the detached-signature check using a disposable test key. Never distribute the private key. The example below uses macOS filenames. Use libsquare.so on Linux and the Release directory with square.dll and qualify.exe on Windows.

```sh
openssl genrsa -out test.key 2048
openssl rsa -in test.key -pubout -out publisher.pem
openssl dgst -sha256 -sign test.key -out square.sig build/libsquare.dylib
python3 verify.py build/qualify build/libsquare.dylib square.sig publisher.pem --trusted-key-sha256 "$(openssl dgst -sha256 publisher.pem | awk '{print $NF}')"
```

## How the host uses the ABI

Implement `basicx_describe_backend_v1` as in square.c. Return one record per exact semantic, device target, layout and numerical contract. Return zero on unknown index or incompatible caller size. Terminate strings and report the full working set, scratch, register and shared memory requirements. The host checks the file digest independently and binds it to artifactSha256. Never embed a self-referential binary hash. Host FP32 has domain and data type zero. The sample uses a 32 KiB bound and no in-place writes.

Treat every view as borrowed. Check strides, shape, device ordinal, bounds, access and aliasing. Submit device work to the supplied queue. Always retire events through waitCompletion, including error and cancellation paths. Keep the owner alive through the last access. Do not throw across C. The host retains ownership of buffers, scheduling and admission.

## Trust and scope

The native test executable directly loads code. Use only your own build in CTest. Test externally supplied code only in an isolated low-privilege environment with no credentials, private weights or network. Pin the publisher digest independently before running the signature verifier. A subprocess and a timeout are not an OS sandbox. Audit exports with nm or dumpbin and include only the registration entry. Experimental ROCm developers can use these headers to start a backend. The runner validates the sample semantic only. A full host also needs independent numerical, resource, throughput, tail latency and energy measurements for each target. A passing test grants no runtime access. The 0B01 application does not load arbitrary third-party plugins.

The SDK headers and sample are Apache-2.0. The separately distributed BasicX runtime has its own SCL-TP terms.
