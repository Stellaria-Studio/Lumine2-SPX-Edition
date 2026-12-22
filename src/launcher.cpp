#include <windows.h>
#include <bcrypt.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#pragma comment(lib, "bcrypt.lib")

namespace fs = std::filesystem;
namespace {
constexpr auto title = L"Lumine 2 SPX Edition";
struct Check { const char* name; const char* sha; };
#ifdef SEALED_DESKTOP
#include "boot.h"
#else
constexpr Check boot[] = {{"Runtime/python.exe", nullptr}};
#endif

bool valid(const fs::path& root, const Check& check) {
    std::ifstream input(root / check.name, std::ios::binary);
    if (!input || !check.sha) return bool(input);
    BCRYPT_ALG_HANDLE alg{};
    BCRYPT_HASH_HANDLE hash{};
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) return false;
    bool ok = BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) >= 0;
    std::array<char, 65536> buffer;
    while (ok && input) {
        input.read(buffer.data(), buffer.size());
        if (input.gcount()) ok = BCryptHashData(hash, reinterpret_cast<PUCHAR>(buffer.data()),
                                                 static_cast<ULONG>(input.gcount()), 0) >= 0;
    }
    UCHAR result[32]{};
    ok = ok && input.eof() && BCryptFinishHash(hash, result, sizeof(result), 0) >= 0;
    if (hash) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(alg, 0);
    constexpr auto hex = "0123456789abcdef";
    for (int i = 0; ok && i < 32; ++i)
        ok = hex[result[i] >> 4] == check.sha[2*i] && hex[result[i] & 15] == check.sha[2*i+1];
    return ok;
}

DWORD run(const fs::path& root, const fs::path& exe, std::wstring args) {
    std::wstring command = L"\"" + exe.wstring() + L"\" " + args;
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, root.c_str(), &startup, &process)) return GetLastError();
    CloseHandle(process.hThread);
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD status = 1;
    GetExitCodeProcess(process.hProcess, &status);
    CloseHandle(process.hProcess);
    return status;
}
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, LPWSTR arguments, int) {
    wchar_t path[32768]{};
    const auto length = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    if (!length || length >= std::size(path)) return 1;
    const auto root = fs::path(path).parent_path();
    const std::wstring_view option(arguments);
    const bool verify = option == L"--verify";
    const bool repair = option == L"--repair";
    bool can_repair = false;
    std::wstring issue;
    for (auto& item : boot) {
        const bool ok = valid(root, item);
        if (std::string_view(item.name) == "Repair.ps1") can_repair = ok;
        if (std::string_view(item.name) == "recovery.json" && !ok) can_repair = false;
        if (!ok && issue.empty()) issue = fs::path(item.name).wstring();
    }
    if (!repair && issue.empty()) {
        auto status = run(root, root/L"Runtime"/L"python.exe", verify ?
            L"-I -B -c \"from lumine2_product.maintenance import self_test;self_test()\"" :
            L"-I -B -c \"from lumine2_product.app import entry;entry()\"");
        if (!status || verify) return status;
        issue = L"Runtime (" + std::to_wstring(status) + L")";
    }
    if (verify) return 2;
    if (can_repair) {
        if (!repair && MessageBoxW(nullptr, (issue +
            L"\n\n启动失败。关闭其他客户端后，从原版 ZIP 修复？\nStartup failed. Close other sessions and repair from the original ZIP?").c_str(),
            title, MB_YESNO|MB_ICONWARNING) != IDYES) return 1;
        wchar_t system[MAX_PATH]{};
        auto n = GetSystemDirectoryW(system, MAX_PATH);
        if (n && n < MAX_PATH && run(root, fs::path(system)/L"WindowsPowerShell/v1.0/powershell.exe",
            L"-NoProfile -STA -File \"" + (root/L"Repair.ps1").wstring() + L"\"") == 0) return 0;
    }
    MessageBoxW(nullptr, L"请将官方 0B02 ZIP 完整解压到新目录。模型和偏好设置会保留。\nExtract the official 0B02 ZIP into a new folder. Your cached models and settings are kept.",title,MB_ICONERROR);
    return 1;
}
