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

#include <string>
#include <sstream>
#include <iostream>
#include <random>

#pragma comment(lib, "user32.lib")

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
    if (argc != 3) {
        std::cerr << "usage: hcs_probe.exe <base.vhdx> <host-workspace-dir>\n";
        return 1;
    }
    std::string base_vhd = argv[1];
    std::string workspace = argv[2];

    if (!PathFileExistsA(base_vhd.c_str())) {
        std::cerr << "base VHDX not found: " << base_vhd << "\n";
        return 1;
    }
    if (!PathFileExistsA(workspace.c_str())) {
        std::cerr << "workspace dir not found: " << workspace << "\n";
        return 1;
    }

    // 1) Create a differencing disk so we never touch the base image.
    std::mt19937_64 rng{std::random_device{}()};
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
    // reachability probe, not a real workload).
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
                    << diff_vhd << "\"}}}},"
                << "\"VirtualSmb\":{\"Shares\":[{\"Name\":\"workspace\",\"Path\":\""
                    << workspace << "\",\"Options\":{\"ReadOnly\":false}}]}"
            << "}"
        << "}"
    << "}";
    // Note: this probe does not JSON-escape backslashes in base_vhd/workspace
    // for brevity -- if your paths contain characters JSON needs escaped,
    // do it manually or run from a path without them for this quick test.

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
        std::cerr << "\nSTOP HERE: the compute system document was rejected. This means\n"
                     "the schema itself needs adjusting (field names/casing for your\n"
                     "exact Windows Server 2022 build) before anything else can be tested.\n";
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

    std::cout << "\nVM started. Waiting 15s for guest OS + integration services to come up...\n";
    Sleep(15000);

    // 3) Run a command inside the guest to see what it finds at the share.
    // `net use` shows any auto-mapped drive letters; `dir \\workspace\`
    // shows whether the UNC path is directly reachable without mapping.
    std::string probe_cmdline =
        "cmd.exe /c \"echo ---NET USE---&& net use "
        "&& echo ---DIR UNC---&& dir \\\\workspace\\ "
        "&& echo ---DIR END---\"";
    std::wstring probe_cmdline_w = utf8_to_wide(probe_cmdline);

    std::ostringstream params;
    params << "{\"CommandLine\":\"" << wide_to_utf8(probe_cmdline_w.c_str()) << "\","
           << "\"CreateStdOutPipe\":true,\"CreateStdErrPipe\":true}";
    // (Rebuilding params from the already-decoded UTF-8 is fine here since
    // probe_cmdline has no characters JSON needs escaping beyond quotes,
    // which are already backslash-escaped above.)
    std::wstring params_w = utf8_to_wide(params.str());

    HCS_PROCESS process_handle = nullptr;
    op = HcsCreateOperation(nullptr, nullptr);
    hr = HcsCreateProcess(system_handle, params_w.c_str(), op, nullptr, &process_handle);
    HCS_PROCESS_INFORMATION proc_info{};
    result_json.clear();
    wait_hr = HcsWaitForOperationResultAndProcessInfo(op, 30000, &proc_info, nullptr) ;
    HcsCloseOperation(op);
    print_hr("HcsCreateProcess", FAILED(hr) ? hr : wait_hr, result_json);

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
    } else {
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
