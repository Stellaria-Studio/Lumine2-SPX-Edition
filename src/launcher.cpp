#include <windows.h>
#include <filesystem>
#include <string>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, LPWSTR, int) {
    wchar_t path[32768]{};
    const auto length = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    if (!length || length >= std::size(path)) return 1;
    const auto root = std::filesystem::path(path).parent_path();
    const auto python = root / L"Runtime" / L"pythonw.exe";
    std::wstring command = L"\"" + python.wstring() + L"\" -I -B -c \"from lumine2_product.app import entry;entry()\"";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(python.c_str(), command.data(), nullptr, nullptr, FALSE, 0, nullptr, root.c_str(),
                        &startup, &process)) {
        MessageBoxW(nullptr, L"无法启动内置运行时。请使用完整的软件目录。", L"Lumine 2 SPX Edition", MB_ICONERROR);
        return 1;
    }
    CloseHandle(process.hThread);
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hProcess);
    return static_cast<int>(exit_code);
}
