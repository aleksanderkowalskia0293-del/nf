// =============================================================================
// hcs_probe.cpp — standalone diagnostic, NOT part of NanoForge proper.
//
// Purpose: isolate the two unverified assumptions in sandbox_hyperv.cpp
// (HCS schema acceptance, VirtualSmb share reachability) from everything
// else — no nf_cli, no model, no agent loop. Just: create a compute
// system from a differencing disk off your base VHDX, attach a VirtualSmb
// share, start it, run one command inside it via HcsCreateProcess to list
// what the guest sees at the share, print the result, tear down.
//
// Build (from a VS Developer Command Prompt or via cl.exe directly):
//   cl /std:c++17 /EHsc hcs_probe.cpp computecore.lib shlwapi.lib
// Or via CMake — see CMakeLists.txt in this directory.
//
// Usage:
//   hcs_probe.exe <path-to-base-vhdx> <path-to-host-workspace-dir>
//
// The host workspace dir just needs to exist and contain a marker file
// (e.g. put a "hello.txt" in it) so you can visually confirm the guest
// sees the same content.
// =============================================================================
#include <windows.h>
#include <computecore.h>
#include <computedefs.h>
#pragma comment(lib, "computecore.lib")
#include <shlwapi.h>
#pragma comment(lib, "shlwapi.lib")
#pragma comment(lib, "user32.lib")

#include <string>
#include <sstream>
#include <iostream>
#include <random>

std::wstring utf8_to_wide(std::string const& s) {
    if (s.empty()) return std::wstring();
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)len, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), len);
    return w;
}

std::string wide_to_utf8(PCWSTR w) {
    if (!w || !*w) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string s((size_t)len - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), len, nullptr, nullptr);
    return s;
}

// JSON string escaping — this was MISSING in the first version of this
// probe, which is exactly what broke it: raw Windows paths like
// "C:\ProgramData\..." contain backslash sequences (\P, \M, \W, ...)
// that are not valid JSON escapes, so HCS's own JSON parser rejected the
// document outright with 0x8007000D ("invalid JSON document") before
// ever getting to schema validation. sandbox_hyperv.cpp in the real
// NanoForge tree already had this via json_escape() — this probe was
// wrongly simplified to skip it. Every path embedded in the document
// below now goes through this first.
std::string json_escape(std::string const& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

HRESULT wait_op(HCS_OPERATION op, DWORD timeout_ms, std::string* out) {
    PWSTR r = nullptr;
    HRESULT hr = HcsWaitForOperationResult(op, timeout_ms, &r);
    if (r) { if (out) *out = wide_to_utf8(r); LocalFree(r); }
    return hr;
}

void print_hr(char const* label, HRESULT hr, std::string const& result_json) {
    std::cout << label << ": hr=0x" << std::hex << hr << std::dec
        << (SUCCEEDED(hr) ? " (OK)" : " (FAILED)") << "\n";
    if (!result_json.empty()) std::cout << "  result: " << result_json << "\n";
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) {
        std::cerr << "usage: hcs_probe.exe <base.vhdx> <host-workspace-dir> [guest-username guest-password]\n"
            "  Without a username/password, HcsCreateProcess will very likely\n"
            "  fail against a full Windows VM guest: process creation needs an\n"
            "  authenticated guest logon, exactly like PowerShell Direct does.\n"
            "  A guest account with a BLANK password will not work either --\n"
            "  set one first with `net user <name> *` inside the guest.\n";
        return 1;
    }
    std::string base_vhd = argv[1];
    std::string workspace = argv[2];
    std::string guest_user = argc == 5 ? argv[3] : std::string();
    std::string guest_pass = argc == 5 ? argv[4] : std::string();

    if (!PathFileExistsA(base_vhd.c_str())) {
        std::cerr << "base VHDX not found: " << base_vhd << "\n";
        return 1;
    }
    if (!PathFileExistsA(workspace.c_str())) {
        std::cerr << "workspace dir not found: " << workspace << "\n";
        return 1;
    }

    // 1) Create a differencing disk so we never touch the base image.
    std::mt19937_64 rng{ std::random_device{}() };
    std::ostringstream idoss;
    idoss << "hcs-probe-" << std::hex << rng();
    std::string session_id = idoss.str();
    std::string diff_vhd = base_vhd.substr(0, base_vhd.find_last_of("\\/") + 1) + session_id + ".vhdx";

    std::ostringstream cmd;
    cmd << "powershell.exe -NoProfile -NonInteractive -Command "
        << "\"New-VHD -Differencing -Path '" << diff_vhd << "' -ParentPath '" << base_vhd << "'\"";
    std::cout << "Creating differencing disk...\n";
    int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        std::cerr << "New-VHD failed, exit " << rc << "\n";
        return 1;
    }
    std::cout << "  -> " << diff_vhd << "\n";

    // 2) Build the compute system document: boot disk + VirtualSmb share,
    // nothing else (no network, minimal memory/cpu — this is just a
    // reachability probe, not a real workload). Every path is run
    // through json_escape() — this is the fix for the 0x8007000D
    // "invalid JSON document" failure from the first version.
    std::ostringstream doc;
    doc << "{"
        << "\"Owner\":\"hcs-probe\","
        << "\"SchemaVersion\":{\"Major\":2,\"Minor\":2},"
        << "\"VirtualMachine\":{"
        << "\"Chipset\":{\"Uefi\":{\"BootThis\":{\"DeviceType\":\"ScsiDrive\",\"DiskNumber\":0}}},"
        << "\"ComputeTopology\":{"
        << "\"Memory\":{\"SizeInMB\":2048,\"AllowOvercommit\":false},"
        << "\"Processor\":{\"Count\":2}"
        << "},"
        << "\"Devices\":{"
        << "\"Scsi\":{\"boot\":{\"Attachments\":{\"0\":{\"Type\":\"VirtualDisk\",\"Path\":\""
        << json_escape(diff_vhd) << "\"}}}},"
        << "\"VirtualSmb\":{\"Shares\":[{\"Name\":\"workspace\",\"Path\":\""
        << json_escape(workspace) << "\",\"Options\":{\"ReadOnly\":false}}]}"
        << "}"
        << "}"
        << "}";

    std::wstring id_w = utf8_to_wide(session_id);
    std::wstring doc_w = utf8_to_wide(doc.str());

    std::cout << "\nCompute system document:\n" << doc.str() << "\n\n";

    HCS_SYSTEM system_handle = nullptr;
    HCS_OPERATION op = HcsCreateOperation(nullptr, nullptr);
    HRESULT hr = HcsCreateComputeSystem(id_w.c_str(), doc_w.c_str(), op, nullptr, &system_handle);
    std::string result_json;
    HRESULT wait_hr = wait_op(op, INFINITE, &result_json);
    HcsCloseOperation(op);
    print_hr("HcsCreateComputeSystem", FAILED(hr) ? hr : wait_hr, result_json);
    if (FAILED(hr) || FAILED(wait_hr)) {
        std::cerr << "\nSTOP HERE: the compute system document was rejected. If the error\n"
            "mentions 'invalid JSON document', check for an unescaped backslash\n"
            "or quote in one of the paths printed above. Otherwise this means the\n"
            "schema needs adjusting (field names/casing) for your exact Windows\n"
            "Server 2022 build.\n";
        DeleteFileA(diff_vhd.c_str());
        return 1;
    }

    op = HcsCreateOperation(nullptr, nullptr);
    hr = HcsStartComputeSystem(system_handle, op, nullptr);
    result_json.clear();
    wait_hr = wait_op(op, INFINITE, &result_json);
    HcsCloseOperation(op);
    print_hr("HcsStartComputeSystem", FAILED(hr) ? hr : wait_hr, result_json);
    if (FAILED(hr) || FAILED(wait_hr)) {
        std::cerr << "\nSTOP HERE: the VM was created but wouldn't start. Check\n"
            "Event Viewer -> Applications and Services Logs -> Microsoft ->\n"
            "Windows -> Hyper-V-Compute for the real underlying reason.\n";
        HcsCloseComputeSystem(system_handle);
        return 1;
    }

    std::cout << "\nVM started. Waiting 45s for guest OS + integration services to come up...\n"
        "(this is a flat wait, not a poll -- bump it higher if your guest\n"
        "boots slower than that, especially under host memory pressure)\n";
    Sleep(45000);

    // 3) Run a command inside the guest to see what it finds at the share.
    // `net use` shows any auto-mapped drive letters; `dir \\workspace\`
    // shows whether the UNC path is directly reachable without mapping.
    std::string probe_cmdline =
        "cmd.exe /c \"echo ---NET USE---&& net use "
        "&& echo ---DIR UNC---&& dir \\\\workspace\\ "
        "&& echo ---DIR END---\"";

    std::ostringstream params;
    params << "{\"CommandLine\":\"" << json_escape(probe_cmdline) << "\",";
    if (!guest_user.empty()) {
        // HCS_PROCESS_PARAMETERS supports User/Password for a full VM guest
        // logon -- this was previously missing entirely, which is almost
        // certainly why HcsCreateProcess failed even after the VM was fully
        // booted and the Guest Service Interface was running: a blank- or
        // absent-credential guest logon is rejected the same way PowerShell
        // Direct rejects a blank-password account.
        params << "\"User\":\"" << json_escape(guest_user) << "\","
            << "\"Password\":\"" << json_escape(guest_pass) << "\",";
    }
    params << "\"CreateStdOutPipe\":true,\"CreateStdErrPipe\":true}";
    std::wstring params_w = utf8_to_wide(params.str());

    HCS_PROCESS process_handle = nullptr;
    op = HcsCreateOperation(nullptr, nullptr);
    hr = HcsCreateProcess(system_handle, params_w.c_str(), op, nullptr, &process_handle);
    HCS_PROCESS_INFORMATION proc_info{};
    wait_hr = HcsWaitForOperationResultAndProcessInfo(op, 30000, &proc_info, nullptr);
    HcsCloseOperation(op);
    print_hr("HcsCreateProcess", FAILED(hr) ? hr : wait_hr, std::string());

    if (SUCCEEDED(hr) && SUCCEEDED(wait_hr)) {
        std::cout << "\nProcess launched inside the guest. Its stdout/stderr are on\n"
            "proc_info.StdOutput/StdError HANDLEs -- reading them needs a\n"
            "ReadFile loop this quick probe doesn't implement. Instead,\n"
            "open a console to the VM (Hyper-V Manager -> Connect) and run\n"
            "manually:\n\n"
            "    net use\n"
            "    dir \\\\workspace\\\n\n"
            "to see the same thing interactively -- that's really what this\n"
            "probe exists to make you go check by hand.\n";
    }
    else {
        std::cerr << "\nHcsCreateProcess failed -- this likely means the Guest Service\n"
            "Interface integration component isn't responding. Re-check\n"
            "Get-VMIntegrationService from the host.\n";
    }

    std::cout << "\nPress Enter to tear down the compute system...\n";
    std::cin.get();

    op = HcsCreateOperation(nullptr, nullptr);
    HcsTerminateComputeSystem(system_handle, op, nullptr);
    wait_op(op, 30000, nullptr);
    HcsCloseOperation(op);
    HcsCloseComputeSystem(system_handle);
    DeleteFileA(diff_vhd.c_str());

    std::cout << "Torn down and differencing disk deleted.\n";
    return 0;
}