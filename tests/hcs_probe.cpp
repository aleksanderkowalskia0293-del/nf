// =============================================================================
// hcs_probe.cpp — standalone diagnostic, NOT part of NanoForge proper.
//
// Purpose: isolate the unverified assumptions in sandbox_hyperv.cpp (HCS
// schema acceptance, VirtualSmb share reachability, guest exec) from
// everything else — no nf_cli, no model, no agent loop. Just: create a
// compute system from a differencing disk off your base VHDX, attach a
// VirtualSmb share, start it, run one command inside it, print the
// result, tear down.
//
// IMPORTANT: this no longer uses HcsCreateProcess to run the command.
// Confirmed by hand against a real Windows 11 host + a real Windows
// guest VHDX: HcsCreateProcess returns ERROR_NOT_SUPPORTED (0x80070032,
// "Żądanie nie jest obsługiwane" / "The request is not supported") every
// single time against a full desktop/server Windows VM guest, regardless
// of boot wait, Guest Service Interface state, or credentials passed in
// the process params -- that API path is built for container / minimal-
// utility-VM guests with a purpose-built init process listening for HCS
// exec requests, which a normal Windows install doesn't have. This probe
// now uses PowerShell Direct (Invoke-Command -VMId) instead, which was
// separately confirmed working end-to-end against the same guest.
//
// Build (from a VS Developer Command Prompt or via cl.exe directly):
//   cl /std:c++17 /EHsc hcs_probe.cpp computecore.lib shlwapi.lib user32.lib
// Or via CMake — see CMakeLists.txt in this directory.
//
// Usage:
//   hcs_probe.exe <path-to-base-vhdx> <path-to-host-workspace-dir> <guest-username> <guest-password>
//
// The guest username/password are now REQUIRED (not optional) since
// PowerShell Direct needs an authenticated guest logon, and a blank
// guest password is rejected the same way normal network logon is --
// set one first with `net user <name> *` inside the guest if it doesn't
// have one.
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
#include <vector>

std::wstring utf8_to_wide (std::string const& s) {
    if (s.empty ()) return std::wstring ();
    int len = MultiByteToWideChar (CP_UTF8, 0, s.data (), (int) s.size (), nullptr, 0);
    std::wstring w ((size_t) len, L'\0');
    MultiByteToWideChar (CP_UTF8, 0, s.data (), (int) s.size (), w.data (), len);
    return w;
}

std::string wide_to_utf8 (PCWSTR w) {
    if (!w || !*w) return {};
    int len = WideCharToMultiByte (CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string s ((size_t) len - 1, '\0');
    WideCharToMultiByte (CP_UTF8, 0, w, -1, s.data (), len, nullptr, nullptr);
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
std::string json_escape (std::string const& s) {
    std::string out;
    out.reserve (s.size () + 8);
    for (char c : s) {
        if (c == '\\')
            out += "\\\\";
        else if (c == '"')
            out += "\\\"";
        else if (c == '\n')
            out += "\\n";
        else
            out += c;
    }
    return out;
}

HRESULT wait_op (HCS_OPERATION op, DWORD timeout_ms, std::string* out) {
    PWSTR r = nullptr;
    HRESULT hr = HcsWaitForOperationResult (op, timeout_ms, &r);
    if (r) {
        if (out) *out = wide_to_utf8 (r);
        LocalFree (r);
    }
    return hr;
}

void print_hr (char const* label, HRESULT hr, std::string const& result_json) {
    std::cout << label << ": hr=0x" << std::hex << hr << std::dec
              << (SUCCEEDED (hr) ? " (OK)" : " (FAILED)") << "\n";
    if (!result_json.empty ()) std::cout << "  result: " << result_json << "\n";
}

// Minimal, non-general "find a top-level string field" extractor -- good
// enough for this throwaway diagnostic, not a real JSON parser. Looks
// for "<key>":"<value>" (with optional whitespace after the colon) and
// returns value with \\ and \" unescaped. Returns empty string if not
// found. This is deliberately much dumber than tiny_json.hpp (the real
// parser used in sandbox_hyperv.cpp / agent_config.cpp) since pulling in
// that header here would mean linking more of the NanoForge tree into
// what's meant to be a single self-contained probe file.
std::string extract_json_string_field (std::string const& json, std::string const& key) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find (needle);
    if (pos == std::string::npos) return {};
    pos = json.find (':', pos + needle.size ());
    if (pos == std::string::npos) return {};
    pos = json.find ('"', pos);
    if (pos == std::string::npos) return {};
    ++pos;
    std::string out;
    while (pos < json.size () && json[pos] != '"') {
        if (json[pos] == '\\' && pos + 1 < json.size ()) {
            char next = json[pos + 1];
            if (next == '\\' || next == '"') {
                out += next;
                pos += 2;
                continue;
            }
        }
        out += json[pos];
        ++pos;
    }
    return out;
}

// Same PowerShell single-quoted-literal quoting as sandbox_hyperv.cpp's
// ps_quote() -- see that file's comment for why single-quoting is used
// (no backtick/escape ambiguity; only a literal ' needs doubling).
std::string ps_quote (std::string const& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'')
            out += "''";
        else
            out += c;
    }
    out += "'";
    return out;
}

// Same UTF-16LE base64 encoding as sandbox_hyperv.cpp's
// base64_encode_utf16le() -- required format for powershell.exe
// -EncodedCommand (base64'd UTF-16LE, NOT UTF-8).
std::string base64_encode_utf16le (std::wstring const& w) {
    static const char* kAlphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<unsigned char> bytes (w.size () * 2);
    for (size_t i = 0; i < w.size (); ++i) {
        bytes[i * 2] = static_cast<unsigned char> (w[i] & 0xFF);
        bytes[i * 2 + 1] = static_cast<unsigned char> ((w[i] >> 8) & 0xFF);
    }
    std::string out;
    size_t i = 0;
    for (; i + 2 < bytes.size (); i += 3) {
        unsigned int n = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
        out += kAlphabet[(n >> 18) & 0x3F];
        out += kAlphabet[(n >> 12) & 0x3F];
        out += kAlphabet[(n >> 6) & 0x3F];
        out += kAlphabet[n & 0x3F];
    }
    size_t remaining = bytes.size () - i;
    if (remaining == 1) {
        unsigned int n = bytes[i] << 16;
        out += kAlphabet[(n >> 18) & 0x3F];
        out += kAlphabet[(n >> 12) & 0x3F];
        out += "==";
    }
    else if (remaining == 2) {
        unsigned int n = (bytes[i] << 16) | (bytes[i + 1] << 8);
        out += kAlphabet[(n >> 18) & 0x3F];
        out += kAlphabet[(n >> 12) & 0x3F];
        out += kAlphabet[(n >> 6) & 0x3F];
        out += "=";
    }
    return out;
}

int main (int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: hcs_probe.exe <base.vhdx> <host-workspace-dir> <guest-username> <guest-password>\n"
                     "  Username/password are required: this probe runs the guest command\n"
                     "  via PowerShell Direct (Invoke-Command -VMId), which needs an\n"
                     "  authenticated guest logon. A blank guest password will be\n"
                     "  rejected -- set one first with `net user <name> *` inside the\n"
                     "  guest if it doesn't have one.\n";
        return 1;
    }
    std::string base_vhd = argv[1];
    std::string workspace = argv[2];
    std::string guest_user = argv[3];
    std::string guest_pass = argv[4];

    if (!PathFileExistsA (base_vhd.c_str ())) {
        std::cerr << "base VHDX not found: " << base_vhd << "\n";
        return 1;
    }
    if (!PathFileExistsA (workspace.c_str ())) {
        std::cerr << "workspace dir not found: " << workspace << "\n";
        return 1;
    }

    // 1) Create a differencing disk so we never touch the base image.
    std::mt19937_64 rng{std::random_device{}()};
    std::ostringstream idoss;
    idoss << "hcs-probe-" << std::hex << rng ();
    std::string session_id = idoss.str ();
    std::string diff_vhd = base_vhd.substr (0, base_vhd.find_last_of ("\\/") + 1) + session_id + ".vhdx";

    // Uses pwsh.exe (PowerShell 7+), not powershell.exe (Windows
    // PowerShell 5.1) -- confirmed by hand that powershell.exe's own
    // built-in Microsoft.PowerShell.Security module failed to autoload
    // on the test machine this was debugged against (ConvertTo-SecureString
    // errored with "the module could not be loaded"), while pwsh.exe
    // worked fine. See the matching comment in sandbox_hyperv.cpp's
    // create() for more detail.
    //
    // Note: New-VHD and Invoke-Command -VMId both come from the Hyper-V
    // module, which historically shipped only for Windows PowerShell
    // 5.1. pwsh 7 generally loads WinPS-only modules fine through its
    // built-in compatibility layer (implicit remoting into a hidden
    // Windows PowerShell process), and this worked in testing here, but
    // if New-VHD below fails with a module-not-found-style error rather
    // than the ConvertTo-SecureString error this fix targets, that's the
    // compat layer, not the credential-cmdlet problem -- a different fix
    // (e.g. explicitly `Import-Module Hyper-V -UseWindowsPowerShell`)
    // would be needed.
    std::ostringstream cmd;
    cmd << "pwsh.exe -NoProfile -NonInteractive -Command "
        << "\"New-VHD -Differencing -Path '" << diff_vhd << "' -ParentPath '" << base_vhd << "'\"";
    std::cout << "Creating differencing disk...\n";
    int rc = std::system (cmd.str ().c_str ());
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
        << json_escape (diff_vhd) << "\"}}}},"
        << "\"VirtualSmb\":{\"Shares\":[{\"Name\":\"workspace\",\"Path\":\""
        << json_escape (workspace) << "\",\"Options\":{\"ReadOnly\":false}}]}"
        << "}"
        << "}"
        << "}";

    std::wstring id_w = utf8_to_wide (session_id);
    std::wstring doc_w = utf8_to_wide (doc.str ());

    std::cout << "\nCompute system document:\n"
              << doc.str () << "\n\n";

    HCS_SYSTEM system_handle = nullptr;
    HCS_OPERATION op = HcsCreateOperation (nullptr, nullptr);
    HRESULT hr = HcsCreateComputeSystem (id_w.c_str (), doc_w.c_str (), op, nullptr, &system_handle);
    std::string result_json;
    HRESULT wait_hr = wait_op (op, INFINITE, &result_json);
    HcsCloseOperation (op);
    print_hr ("HcsCreateComputeSystem", FAILED (hr) ? hr : wait_hr, result_json);
    if (FAILED (hr) || FAILED (wait_hr)) {
        std::cerr << "\nSTOP HERE: the compute system document was rejected. If the error\n"
                     "mentions 'invalid JSON document', check for an unescaped backslash\n"
                     "or quote in one of the paths printed above. Otherwise this means the\n"
                     "schema needs adjusting (field names/casing) for your exact Windows\n"
                     "Server 2022 build.\n";
        DeleteFileA (diff_vhd.c_str ());
        return 1;
    }

    op = HcsCreateOperation (nullptr, nullptr);
    hr = HcsStartComputeSystem (system_handle, op, nullptr);
    result_json.clear ();
    wait_hr = wait_op (op, INFINITE, &result_json);
    HcsCloseOperation (op);
    print_hr ("HcsStartComputeSystem", FAILED (hr) ? hr : wait_hr, result_json);
    if (FAILED (hr) || FAILED (wait_hr)) {
        std::cerr << "\nSTOP HERE: the VM was created but wouldn't start. Check\n"
                     "Event Viewer -> Applications and Services Logs -> Microsoft ->\n"
                     "Windows -> Hyper-V-Compute for the real underlying reason.\n";
        HcsCloseComputeSystem (system_handle);
        return 1;
    }

    // The GUID lookup right below only queries HCS's own metadata about
    // the compute system, not the guest OS, so it doesn't need to wait
    // for boot. PowerShell Direct does, though -- confirmed by hand that
    // a real Windows guest here can take well over a minute to reach a
    // state where vmicguestinterface is actually running, especially
    // under host memory pressure. This wait is deliberately generous;
    // shrink it once you've confirmed your specific guest's real boot
    // time.
    std::cout << "\nWaiting 90s for the guest OS to finish booting before trying\n"
                 "PowerShell Direct (this guest was observed taking well over a\n"
                 "minute in prior testing)...\n";
    Sleep (90000);

    // Look up the compute system's actual runtime VM GUID.
    // PowerShell Direct (Invoke-Command -VMId) needs THIS value, not
    // session_id -- HCS assigns its own separate GUID internally,
    // confirmed by hand: `hcsdiag list` shows a compute system created
    // with Owner/Id "hcs-probe-<hex>" running under an unrelated GUID
    // like "9EA5BDB9-11D0-...". The exact field name for it in the
    // properties JSON isn't pinned down by SDK header comments, so this
    // tries a few likely candidates and prints the raw JSON either way
    // so you can see the real field name if all guesses miss.
    op = HcsCreateOperation (nullptr, nullptr);
    hr = HcsGetComputeSystemProperties (system_handle, op, nullptr);
    result_json.clear ();
    wait_hr = wait_op (op, 10000, &result_json);
    HcsCloseOperation (op);
    print_hr ("HcsGetComputeSystemProperties", FAILED (hr) ? hr : wait_hr, result_json);

    std::string runtime_guid = extract_json_string_field (result_json, "RuntimeId");
    if (runtime_guid.empty ()) runtime_guid = extract_json_string_field (result_json, "Id");
    if (runtime_guid.empty ()) runtime_guid = extract_json_string_field (result_json, "SystemId");
    if (runtime_guid.empty ()) {
        std::cerr << "\nSTOP HERE: could not find a GUID field (tried RuntimeId, Id,\n"
                     "SystemId) in the properties JSON printed above. Look at that JSON by\n"
                     "eye for whatever field actually holds the VM GUID, or cross-check\n"
                     "with `hcsdiag list` run from a second window while this probe is\n"
                     "waiting (the compute system shows there as \""
                  << session_id << "\"\n"
                                   "with some GUID next to it -- that GUID is what PowerShell Direct\n"
                                   "needs). Once you know the right field name, fix extract_json_string_field's\n"
                                   "call sites above (and the matching lookup in sandbox_hyperv.cpp's\n"
                                   "create()).\n";
    }
    else {
        std::cout << "  -> runtime VM GUID: " << runtime_guid << "\n";
    }

    if (!runtime_guid.empty ()) {
        std::cout << "\nRunning a command in the guest via PowerShell Direct "
                     "(Invoke-Command -VMId)...\n";

        // Remote script: list `net use` mappings and try `dir \\workspace\`,
        // same probe command as before, just executed via PowerShell
        // Direct's ScriptBlock instead of HcsCreateProcess's CommandLine.
        std::string remote_script =
            "$netUse = (net use) -join \"`n\"\n"
            "$dirErr = $null; $dirOut = $null\n"
            "try { $dirOut = (Get-ChildItem '\\\\workspace\\' | Out-String) }\n"
            "catch { $dirErr = $_.Exception.Message }\n"
            "[PSCustomObject]@{ net_use = $netUse; dir_output = $dirOut; dir_error = $dirErr } "
            "| ConvertTo-Json -Compress\n";

        std::ostringstream driver;
        driver << "$ErrorActionPreference = 'Stop';"
               << "$sec = ConvertTo-SecureString " << ps_quote (guest_pass) << " -AsPlainText -Force;"
               << "$cred = New-Object System.Management.Automation.PSCredential("
               << ps_quote (guest_user) << ", $sec);"
               << "$sb = [ScriptBlock]::Create(" << ps_quote (remote_script) << ");"
               << "try {"
               << "  $r = Invoke-Command -VMId " << ps_quote (runtime_guid)
               << " -Credential $cred -ScriptBlock $sb -ErrorAction Stop;"
               << "  Write-Output $r"
               << "} catch {"
               << "  [PSCustomObject]@{ net_use=''; dir_output=''; dir_error=$_.Exception.Message }"
               << "    | ConvertTo-Json -Compress | Write-Output"
               << "}";

        std::wstring script_w = utf8_to_wide (driver.str ());
        std::string encoded = base64_encode_utf16le (script_w);
        std::string cmdline_str = "pwsh.exe -NoProfile -NonInteractive -EncodedCommand " + encoded;

        std::cout << "(this runs as a HOST-side powershell.exe subprocess, driving the\n"
                     "guest via PowerShell Direct -- not another HCS call. If this hangs,\n"
                     "it's most likely still waiting on the guest to finish booting.)\n\n";

        // std::system() is fine here (unlike the real sandbox_hyperv.cpp's
        // exec(), which needs precise output capture + a timeout via
        // CreateProcess+pipe): this is a one-shot manual diagnostic run,
        // and letting powershell.exe just inherit this console's stdout
        // directly is simpler and lets you watch it live. Note:
        // std::system() on Windows runs this through cmd.exe /c, which
        // has a ~8191-character command-line limit -- fine for this
        // probe's small script, but if the remote_script above grows
        // much larger, switch to CreateProcessW directly (as
        // sandbox_hyperv.cpp's exec() already does) to avoid that cap.
        int ps_rc = std::system (cmdline_str.c_str ());
        std::cout << "\n(powershell.exe driver exited with code " << ps_rc << ")\n";
    }

    std::cout << "\nPress Enter to tear down the compute system...\n";
    std::cin.get ();

    op = HcsCreateOperation (nullptr, nullptr);
    HcsTerminateComputeSystem (system_handle, op, nullptr);
    wait_op (op, 30000, nullptr);
    HcsCloseOperation (op);
    HcsCloseComputeSystem (system_handle);
    DeleteFileA (diff_vhd.c_str ());

    std::cout << "Torn down and differencing disk deleted.\n";
    return 0;
}
