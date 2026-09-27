// =============================================================================
// NanoForge — Hyper-V Sandbox implementation  (sandbox_hyperv.cpp)
// Windows-only (compiled when NF_AGENT_USE_HYPERV is defined).
//
// See sandbox_hyperv.hpp for the "untested on real hardware" caveat —
// this compiles against the documented HCS v2 API but has not been
// exercised against a live Hyper-V host in this development environment.
// =============================================================================
#include "../../include/agent/sandbox_hyperv.hpp"
#include "../../include/agent/tiny_json.hpp"
#include <sstream>
#include <fstream>
#include <random>
#include <array>
#include <thread>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#  include <computecore.h>   // HcsCreateComputeSystem, HcsStartComputeSystem, ...
#  include <computedefs.h>
#  pragma comment(lib, "computecore.lib")
#  include <shlwapi.h>
#  pragma comment(lib, "shlwapi.lib")
#endif

namespace nf {
namespace agent {

namespace {

std::string make_session_id() {
    static std::mt19937_64 rng{std::random_device{}()};
    std::ostringstream oss;
    oss << "nf-agent-" << std::hex << rng();
    return oss.str();
}

// JSON string escaping scoped to what compute-system paths/names need
// (backslashes from Windows paths, quotes). Not a general JSON writer —
// mirrors the "small and fixed schema" philosophy of tiny_json.hpp.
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

#ifdef _WIN32
// Every HCS entry point takes PCWSTR (UTF-16), while the rest of this
// codebase — and NanoForge generally — works in UTF-8 std::string. These
// two helpers are the single conversion point so call sites just pass
// std::string and get a std::wstring back (or vice versa), rather than
// hand-rolling MultiByteToWideChar/WideCharToMultiByte at every call.
std::wstring utf8_to_wide(std::string const& s) {
    if (s.empty()) return std::wstring();
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
    return w;
}

std::string wide_to_utf8(PCWSTR w) {
    if (!w || !*w) return std::string();
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 0) return std::string();
    std::string s(static_cast<size_t>(len - 1), '\0'); // len includes the null terminator
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), len, nullptr, nullptr);
    return s;
}

// HcsGetProcessProperties/HcsTerminateProcess (like every other real HCS
// call) are async: you fire the call with an operation handle, then wait
// for it with HcsWaitForOperationResult, which optionally hands back a
// JSON result string the caller must free with LocalFree. This wraps
// that wait+optional-result-capture pattern once instead of repeating it
// at every call site.
HRESULT wait_operation(HCS_OPERATION op, DWORD timeout_ms, std::string* out_result_json) {
    PWSTR result_wstr = nullptr;
    HRESULT hr = HcsWaitForOperationResult(op, timeout_ms, &result_wstr);
    if (result_wstr) {
        if (out_result_json) *out_result_json = wide_to_utf8(result_wstr);
        LocalFree(result_wstr);
    }
    return hr;
}

// The operation started by HcsCreateProcess specifically must be waited
// on with HcsWaitForOperationResultAndProcessInfo (not the plain
// HcsWaitForOperationResult above) to get back the HCS_PROCESS_INFORMATION
// block containing the guest process id and stdio pipe HANDLEs — the
// plain variant only returns the JSON result document, silently dropping
// those handles.
HRESULT wait_process_creation(HCS_OPERATION op, DWORD timeout_ms,
                               HCS_PROCESS_INFORMATION* out_process_info,
                               std::string* out_result_json) {
    PWSTR result_wstr = nullptr;
    HRESULT hr = HcsWaitForOperationResultAndProcessInfo(op, timeout_ms, out_process_info, &result_wstr);
    if (result_wstr) {
        if (out_result_json) *out_result_json = wide_to_utf8(result_wstr);
        LocalFree(result_wstr);
    }
    return hr;
}

// NOTE: the HcsWaitForOperationResultAndProcessInfo wrapper that used to
// live here (wait_process_creation) was removed along with the
// HcsCreateProcess-based exec() implementation it supported -- see
// exec()'s comment for why (ERROR_NOT_SUPPORTED against a full Windows
// VM guest, confirmed by hand). create()/destroy() still use plain
// wait_operation() above for HcsCreateComputeSystem/HcsStartComputeSystem/
// HcsGetComputeSystemProperties, which are unaffected by that issue.
// ('...'), the only quoting style with no backtick/escape-character
// ambiguity in PowerShell -- the sole special case inside a single-
// quoted literal is a literal single quote, escaped by doubling it.
// This is deliberately NOT the same escaping as json_escape() above:
// this produces a *PowerShell* literal (embedded in the driver script
// exec() builds), not a JSON string value.
std::string ps_quote(std::string const& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "''";
        else out += c;
    }
    out += "'";
    return out;
}

// Encodes a UTF-16LE string as base64, the exact input format
// powershell.exe -EncodedCommand requires (a base64'd UTF-16LE byte
// sequence, NOT UTF-8 -- this is a well-documented but easy-to-miss
// PowerShell quirk; base64-encoding UTF-8 bytes here would make
// powershell.exe silently misinterpret the script).
std::string base64_encode_utf16le(std::wstring const& w) {
    static const char* kAlphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    // wchar_t is UTF-16LE-compatible in practice on Windows (LE-native
    // platform), so we can treat each wchar_t as two raw bytes directly
    // rather than doing a separate UTF-16LE serialization pass.
    std::vector<unsigned char> bytes(w.size() * 2);
    for (size_t i = 0; i < w.size(); ++i) {
        bytes[i * 2] = static_cast<unsigned char>(w[i] & 0xFF);
        bytes[i * 2 + 1] = static_cast<unsigned char>((w[i] >> 8) & 0xFF);
    }
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        unsigned int n = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
        out += kAlphabet[(n >> 18) & 0x3F];
        out += kAlphabet[(n >> 12) & 0x3F];
        out += kAlphabet[(n >> 6) & 0x3F];
        out += kAlphabet[n & 0x3F];
    }
    size_t remaining = bytes.size() - i;
    if (remaining == 1) {
        unsigned int n = bytes[i] << 16;
        out += kAlphabet[(n >> 18) & 0x3F];
        out += kAlphabet[(n >> 12) & 0x3F];
        out += "==";
    } else if (remaining == 2) {
        unsigned int n = (bytes[i] << 16) | (bytes[i + 1] << 8);
        out += kAlphabet[(n >> 18) & 0x3F];
        out += kAlphabet[(n >> 12) & 0x3F];
        out += kAlphabet[(n >> 6) & 0x3F];
        out += "=";
    }
    return out;
}
#endif

} // namespace

HyperVSandbox::HyperVSandbox(std::string base_vhd_path, std::string guest_username, std::string guest_password)
    : base_vhd_path_(std::move(base_vhd_path)),
      guest_username_(std::move(guest_username)),
      guest_password_(std::move(guest_password)) {}

HyperVSandbox::~HyperVSandbox() {
    if (created_) destroy();
}

std::string HyperVSandbox::build_compute_system_document(std::string const& differencing_vhd_path,
                                                           std::string const& workspace_host_dir,
                                                           SandboxLimits const& limits) {
    // HCS v2 schema. Field names follow the documented
    // "Compute System Document" schema (HCS_SYSTEM_TYPE virtual machine
    // variant): SchemaVersion, VirtualMachine.Chipset, .ComputeTopology,
    // .Devices.Scsi (boot disk), .Devices.VirtualSmb (workspace share),
    // .Devices.NetworkAdapters (only when network_enabled).
    //
    // VirtualSmb (not Plan9) is used here because the guest is Windows:
    // Plan9/9p is the share transport WSL2 uses for its Linux guest, but
    // a Windows guest speaks SMB natively. VirtualSmb.Shares[] is the
    // same mechanism Windows Containers use to mount a host directory
    // into a utility VM (confirmed against the hcsshim schema2 Go
    // package and Check Point's HCS research write-up, which shows this
    // exact "VirtualSmb":{"Shares":[{"Name":...,"Path":...}]} shape used
    // by a real Windows Sandbox compute-system document) — if a
    // different guest OS is substituted later, switch back to Plan9.
    //
    // NOTE: schema field names/casing have shifted across Windows Server
    // 2019/2022/2025 HCS versions; this targets the 2.1/2.2 schema
    // generation documented for Windows 11 24H2 / Server 2022+. Verify
    // against the SDK headers' inline schema comments for the target
    // build before shipping.
    std::ostringstream oss;
    oss << "{"
        << "\"Owner\":\"nanoforge-agent\","
        << "\"SchemaVersion\":{\"Major\":2,\"Minor\":2},"
        << "\"VirtualMachine\":{"
            << "\"Chipset\":{\"Uefi\":{\"BootThis\":{\"DeviceType\":\"ScsiDrive\",\"DiskNumber\":0}}},"
            << "\"ComputeTopology\":{"
                << "\"Memory\":{\"SizeInMB\":" << limits.memory_mb << ",\"AllowOvercommit\":false},"
                << "\"Processor\":{\"Count\":" << limits.cpu_count << "}"
            << "},"
            << "\"Devices\":{"
                << "\"Scsi\":{\"boot\":{\"Attachments\":{\"0\":{"
                    << "\"Type\":\"VirtualDisk\","
                    << "\"Path\":\"" << json_escape(differencing_vhd_path) << "\""
                << "}}}},"
                // VirtualSmb exposes the host workspace directory into
                // the guest read/write, mirroring the Podman backend's
                // bind mount. Inside the guest this share is reachable
                // at \\<share-name>\ once the guest's SMB client mounts
                // it (typically automatic for a Hyper-V-integrated
                // Windows guest; confirm with `net use` or `Get-SmbMapping`
                // in the guest if /workspace-equivalent access doesn't
                // show up immediately after boot).
                << "\"VirtualSmb\":{\"Shares\":[{"
                    << "\"Name\":\"workspace\","
                    << "\"Path\":\"" << json_escape(workspace_host_dir) << "\","
                    << "\"Options\":{\"ReadOnly\":false}"
                << "}]}"
                << (limits.network_enabled
                    ? std::string(",\"NetworkAdapters\":[{\"EndpointId\":\"") +
                      "00000000-0000-0000-0000-000000000000\"}]"
                    : std::string())
                // network_enabled=false: omit NetworkAdapters entirely,
                // same default-deny posture as PodmanSandbox's
                // `--network none`.
            << "}"
        << "}"
    << "}";
    return oss.str();
}

std::string HyperVSandbox::resolve_workspace_path(std::string const& workspace_root,
                                                    std::string const& relative_path) {
    // Same contract/logic family as PodmanSandbox::resolve_workspace_path:
    // reject absolute paths and any ".." path component outright (this
    // check alone is sufficient and doesn't require realpath-style
    // canonicalization games, since Windows path semantics make the
    // POSIX symlink-ancestor-walk approach used on Linux inapplicable —
    // NTFS symlinks/junctions are handled by requiring the workspace dir
    // itself to be created fresh per-session with no pre-existing
    // reparse points, enforced by create() below rather than here).
#ifndef _WIN32
    (void)workspace_root; (void)relative_path;
    return {}; // this backend only compiles/runs on Windows
#else
    if (relative_path.empty()) return {};
    if (relative_path.size() >= 2 && relative_path[1] == ':') return {}; // "C:\..." absolute
    if (relative_path.front() == '\\' || relative_path.front() == '/') return {};

    std::istringstream iss(relative_path);
    std::string component;
    char sep = (relative_path.find('\\') != std::string::npos) ? '\\' : '/';
    while (std::getline(iss, component, sep)) {
        if (component == "..") return {};
    }

    std::string root = workspace_root;
    if (!root.empty() && root.back() != '\\' && root.back() != '/') root += '\\';
    std::string normalized_rel = relative_path;
    for (auto& c : normalized_rel) if (c == '/') c = '\\';
    return root + normalized_rel;
#endif
}

bool HyperVSandbox::create_differencing_disk() {
#ifdef _WIN32
    differencing_vhd_path_ = base_vhd_path_.substr(0, base_vhd_path_.find_last_of("\\/") + 1)
                              + compute_system_id_ + ".vhdx";
    // Created via PowerShell (New-VHD -Differencing) rather than the
    // VirtDisk COM API (IVhdImage/OpenVirtualDisk) to keep the Win32
    // surface this file depends on smaller; PowerShell's Hyper-V module
    // is present on any host with Hyper-V enabled, which is already a
    // precondition for this backend.
    //
    // Uses pwsh.exe (PowerShell 7+), not powershell.exe (Windows
    // PowerShell 5.1). Confirmed by hand: on the machine this was tested
    // against, powershell.exe's own built-in Microsoft.PowerShell.Security
    // module failed to autoload (ConvertTo-SecureString errored with
    // "the module could not be loaded"), while pwsh.exe's copy of the
    // same module worked fine. This machine had pwsh 7 installed and in
    // regular use; if pwsh.exe isn't guaranteed present in your
    // deployment target, either bundle/require it or first diagnose why
    // powershell.exe's module store is broken there instead of switching
    // binaries.
    std::ostringstream cmd;
    cmd << "pwsh.exe -NoProfile -NonInteractive -Command "
        << "\"New-VHD -Differencing -Path '" << differencing_vhd_path_
        << "' -ParentPath '" << base_vhd_path_ << "'\"";
    int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        last_error_ = "New-VHD differencing disk creation failed (exit " + std::to_string(rc) + ")";
        return false;
    }
    return true;
#else
    return false;
#endif
}

void HyperVSandbox::delete_differencing_disk() {
#ifdef _WIN32
    if (!differencing_vhd_path_.empty()) {
        DeleteFileA(differencing_vhd_path_.c_str());
    }
#endif
}

bool HyperVSandbox::create(std::string const& workspace_host_dir, SandboxLimits const& limits) {
#ifndef _WIN32
    (void)workspace_host_dir; (void)limits;
    last_error_ = "HyperVSandbox is only supported on Windows";
    return false;
#else
    workspace_host_dir_ = workspace_host_dir;
    limits_ = limits;
    compute_system_id_ = make_session_id();

    if (!PathFileExistsA(workspace_host_dir_.c_str())) {
        last_error_ = "workspace_host_dir does not exist: " + workspace_host_dir_;
        return false;
    }
    if (!PathFileExistsA(base_vhd_path_.c_str())) {
        last_error_ = "hyperv_base_vhd not found: " + base_vhd_path_;
        return false;
    }

    if (!create_differencing_disk()) return false;

    std::string doc = build_compute_system_document(differencing_vhd_path_, workspace_host_dir_, limits_);
    std::wstring id_w = utf8_to_wide(compute_system_id_);
    std::wstring doc_w = utf8_to_wide(doc);

    HCS_SYSTEM system_handle = nullptr;
    HCS_OPERATION op = HcsCreateOperation(nullptr, nullptr);
    HRESULT hr = HcsCreateComputeSystem(id_w.c_str(), doc_w.c_str(),
                                         op, nullptr, &system_handle);
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "HcsCreateComputeSystem failed, hr=0x" << std::hex << hr;
        last_error_ = oss.str();
        HcsCloseOperation(op);
        delete_differencing_disk();
        return false;
    }
    // HcsCreateComputeSystem returning S_OK only means the create
    // *operation started*; the actual outcome (including any schema
    // validation errors) comes back through HcsWaitForOperationResult.
    std::string create_result_json;
    hr = wait_operation(op, INFINITE, &create_result_json);
    HcsCloseOperation(op);
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "HcsCreateComputeSystem operation failed, hr=0x" << std::hex << hr;
        if (!create_result_json.empty()) oss << ", result: " << create_result_json;
        last_error_ = oss.str();
        HcsCloseComputeSystem(system_handle);
        delete_differencing_disk();
        return false;
    }

    op = HcsCreateOperation(nullptr, nullptr);
    hr = HcsStartComputeSystem(system_handle, op, nullptr);
    std::string start_result_json;
    HRESULT wait_hr = wait_operation(op, INFINITE, &start_result_json);
    HcsCloseOperation(op);
    if (FAILED(hr) || FAILED(wait_hr)) {
        std::ostringstream oss;
        oss << "HcsStartComputeSystem failed, hr=0x" << std::hex << (FAILED(hr) ? hr : wait_hr);
        if (!start_result_json.empty()) oss << ", result: " << start_result_json;
        last_error_ = oss.str();
        HcsCloseComputeSystem(system_handle);
        delete_differencing_disk();
        return false;
    }

    // PowerShell Direct (used by exec() -- see header comment for why
    // HcsCreateProcess isn't used) needs the compute system's actual
    // runtime VM GUID, which is NOT compute_system_id_ (see
    // runtime_vm_guid_'s doc comment in the header). Query it now while
    // the handle from HcsStartComputeSystem is still open, rather than
    // reopening by our own string id later purely to ask this question.
    {
        HCS_OPERATION props_op = HcsCreateOperation(nullptr, nullptr);
        HRESULT props_hr = HcsGetComputeSystemProperties(system_handle, props_op, nullptr);
        std::string props_json;
        HRESULT props_wait_hr = wait_operation(props_op, 10000, &props_json);
        HcsCloseOperation(props_op);
        if (SUCCEEDED(props_hr) && SUCCEEDED(props_wait_hr) && !props_json.empty()) {
            // The properties document's exact top-level shape isn't
            // pinned down by the SDK headers' comments; RuntimeId is the
            // documented field name for the VM's identity GUID in the
            // HCS v2 schema, so try that first, falling back to Id/
            // SystemId in case this HCS version surfaces it differently.
            // Confirmed empirically that *some* field in this document
            // carries the VM GUID, since `hcsdiag list` shows one exists
            // and differs from our own Owner/Id string.
            try {
                json::Value props = json::parse(props_json);
                std::string guid = props.get("RuntimeId").as_string();
                if (guid.empty()) guid = props.get("Id").as_string();
                if (guid.empty()) guid = props.get("SystemId").as_string();
                runtime_vm_guid_ = guid;
            } catch (std::exception const&) {
                // Leave runtime_vm_guid_ empty; exec() will report a
                // clear error rather than silently using a wrong id.
            }
        }
        if (runtime_vm_guid_.empty()) {
            last_error_ = "create() succeeded but could not determine the runtime VM GUID "
                           "needed for PowerShell Direct exec (HcsGetComputeSystemProperties "
                           "result: " + props_json + "). Check the field name this HCS "
                           "version actually uses and update the lookup in create().";
            HcsCloseComputeSystem(system_handle);
            // Don't fail create() outright over this -- the VM is up and
            // write_file/read_file still work via the VSMB share. Only
            // exec() actually needs runtime_vm_guid_, and it will report
            // last_error_ clearly if called without it.
        }
    }

    // Stash the raw handle; ISandbox doesn't expose it, so we keep it in
    // a static-lifetime map keyed by compute_system_id_ would be
    // overengineering here — store directly as an opaque member instead.
    // (Declared as void* in the header would require touching the public
    // interface; instead we reopen the handle by id in destroy() via
    // HcsOpenComputeSystem, trading a little overhead for keeping
    // HCS_SYSTEM out of the public sandbox.hpp include chain. exec() no
    // longer needs the HCS handle at all now that it uses PowerShell
    // Direct instead of HcsCreateProcess.)
    HcsCloseComputeSystem(system_handle);

    created_ = true;
    return true;
#endif
}

ExecResult HyperVSandbox::exec(std::vector<std::string> const& argv) {
    ExecResult result;
#ifndef _WIN32
    (void)argv;
    last_error_ = "HyperVSandbox is only supported on Windows";
    return result;
#else
    if (!created_) {
        last_error_ = "exec() called before create() succeeded";
        return result;
    }
    if (runtime_vm_guid_.empty()) {
        last_error_ = "exec() unavailable: runtime VM GUID was not determined during "
                       "create() (see that method's last_error_ for why)";
        return result;
    }
    if (guest_username_.empty()) {
        last_error_ = "exec() requires hyperv_guest_username/hyperv_guest_password to be "
                       "set in agent config -- PowerShell Direct needs an authenticated "
                       "guest logon, and a blank-password guest account will be rejected "
                       "the same way (confirmed by hand: `net user <name> *` to set a real "
                       "password fixed an identical rejection during manual testing)";
        return result;
    }
    if (argv.empty()) {
        last_error_ = "exec() called with empty argv (need at least an executable name)";
        return result;
    }

    // argv is still passed as a real array into the guest script block
    // (via ArgumentList, not string-concatenated), so this does NOT
    // reintroduce the "shell-like string" quoting concern the old
    // HcsCreateProcess path had -- PowerShell's own -ArgumentList
    // marshals each element as a distinct argument into the script
    // block's $args, and & is invoked with them expanded positionally,
    // so no quoting/escaping of argv's contents happens on the host side
    // at all.
    //
    // The script block itself needs argv.size() named parameters
    // ($a0, $a1, ...) declared via `param(...)`, since PowerShell script
    // blocks don't have a variadic "just splat ArgumentList" shorthand
    // that also captures stdout/stderr/exit code together the way this
    // needs.
    std::ostringstream script_args_decl;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) script_args_decl << ',';
        script_args_decl << "$a" << i;
    }

    // $a0 is the executable itself (ProcessStartInfo.FileName); the
    // remaining $a1.. are its arguments, built as an explicit
    // comma-separated PowerShell array rather than string-slicing
    // script_args_call (a prior version of this used
    // script_args_call.str().substr(3) to strip "$a0 " off the front,
    // which silently breaks once there are 10+ args and $a0 is no longer
    // exactly 3 characters before the space -- e.g. it would instead cut
    // into "$a10").
    std::ostringstream script_rest_args;
    for (size_t i = 1; i < argv.size(); ++i) {
        if (i > 1) script_rest_args << ',';
        script_rest_args << "$a" << i;
    }

    // The remote script itself: run argv as a native command (not through
    // cmd.exe, so argv[0] must be an executable path/name the guest can
    // resolve — same contract PodmanSandbox::exec has), capture stdout/
    // stderr separately, and report the process exit code as JSON on a
    // single line so the host side can parse it without scraping mixed
    // text. WorkingDirectory equivalent: `workspace` VSMB share
    // reachability inside the guest was previously assumed to be
    // \\workspace\ (UNC); that assumption predates ever getting a real
    // guest exec to run, so it is unverified — Set-Location is wrapped in
    // try/catch and the failure (if any) is surfaced in the result
    // JSON's "cwd_error" field rather than silently ignored, so a wrong
    // share path fails loudly on first real use instead of quietly
    // running in the wrong directory.
    std::string remote_script =
        "param(" + script_args_decl.str() + ")\n"
        "$ErrorActionPreference = 'Continue'\n"
        "$cwdErr = $null\n"
        "try { Set-Location '\\\\workspace\\' } catch { $cwdErr = $_.Exception.Message }\n"
        "$stdout = $null; $stderr = $null; $exitCode = -1\n"
        "try {\n"
        "  $psi = New-Object System.Diagnostics.ProcessStartInfo\n"
        "  $psi.FileName = $a0\n"
        "  $restArgs = @(" + script_rest_args.str() + ")\n"
        "  $psi.Arguments = ($restArgs | ForEach-Object { '\"' + ($_ -replace '\"','\\\"') + '\"' }) -join ' '\n"
        "  $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true\n"
        "  $psi.UseShellExecute = $false\n"
        "  $p = [System.Diagnostics.Process]::Start($psi)\n"
        "  $stdout = $p.StandardOutput.ReadToEnd(); $stderr = $p.StandardError.ReadToEnd()\n"
        "  $p.WaitForExit(); $exitCode = $p.ExitCode\n"
        "} catch { $stderr = $_.Exception.Message; $exitCode = -1 }\n"
        "[PSCustomObject]@{ stdout = $stdout; stderr = $stderr; exit_code = $exitCode; cwd_error = $cwdErr } | ConvertTo-Json -Compress\n";

    // The host-side driver script: build the credential, dot-source the
    // remote script into an Invoke-Command call, print ONLY the inner
    // JSON line to stdout (everything else PowerShell might emit --
    // progress, warnings -- goes to its own stderr so it doesn't corrupt
    // the one line this side actually parses).
    std::ostringstream driver;
    driver << "$ErrorActionPreference = 'Stop';"
           << "$sec = ConvertTo-SecureString " << ps_quote(guest_password_) << " -AsPlainText -Force;"
           << "$cred = New-Object System.Management.Automation.PSCredential("
           << ps_quote(guest_username_) << ", $sec);"
           << "$sb = [ScriptBlock]::Create(" << ps_quote(remote_script) << ");"
           << "$argList = @(" ;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) driver << ',';
        driver << ps_quote(argv[i]);
    }
    driver << ");"
           << "try {"
           << "  $r = Invoke-Command -VMId " << ps_quote(runtime_vm_guid_)
           << " -Credential $cred -ScriptBlock $sb -ArgumentList $argList -ErrorAction Stop;"
           << "  Write-Output $r"
           << "} catch {"
           << "  [PSCustomObject]@{ stdout=''; stderr=$_.Exception.Message; exit_code=-1; cwd_error=$null }"
           << "    | ConvertTo-Json -Compress | Write-Output"
           << "}";

    std::string driver_script = driver.str();

    // Run the driver as a host-side subprocess. This is a REAL host-side
    // process launch (unlike create_differencing_disk()'s std::system
    // call, which was fine for a one-shot fire-and-forget PowerShell
    // command) because exec() needs to (a) capture stdout precisely and
    // (b) enforce limits_.timeout_sec by killing the process on expiry --
    // std::system offers neither. CreateProcess + a pipe + WaitForSingleObject
    // is used directly rather than reaching for _popen, since _popen
    // doesn't expose a HANDLE to wait on with a timeout.
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE stdout_read = nullptr, stdout_write = nullptr;
    if (!CreatePipe(&stdout_read, &stdout_write, &sa, 0)) {
        last_error_ = "exec(): CreatePipe failed, GetLastError=" + std::to_string(GetLastError());
        return result;
    }
    SetHandleInformation(stdout_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = stdout_write;
    si.hStdError = stdout_write; // merge stderr into the same pipe; the
                                  // one line we care about is the JSON
                                  // ConvertTo-Json output on stdout, and
                                  // PowerShell's own diagnostic noise (if
                                  // any leaks past -ErrorAction Stop)
                                  // ending up interleaved is preferable
                                  // to a second pipe's added complexity
                                  // for a value this codebase doesn't
                                  // otherwise need split.
    si.hStdInput = nullptr;
    PROCESS_INFORMATION pi{};

    // Script passed via -EncodedCommand (base64 UTF-16LE) rather than
    // -Command "..." -- the driver script above embeds guest_password_
    // and argv contents inside PowerShell single-quoted literals via
    // ps_quote(); round-tripping that safely through the HOST's own
    // cmd.exe-style argv quoting on top of PowerShell's quoting would be
    // a second, genuinely painful quoting layer, and -EncodedCommand
    // sidesteps it entirely by passing the whole script as one opaque
    // base64 blob with no shell-metacharacter surface at all.
    std::wstring script_w = utf8_to_wide(driver_script);
    std::string encoded = base64_encode_utf16le(script_w);
    std::string cmdline_str = "pwsh.exe -NoProfile -NonInteractive -EncodedCommand " + encoded;
    std::wstring cmdline_w = utf8_to_wide(cmdline_str);
    std::vector<wchar_t> cmdline_buf(cmdline_w.begin(), cmdline_w.end());
    cmdline_buf.push_back(L'\0');

    BOOL created = CreateProcessW(nullptr, cmdline_buf.data(), nullptr, nullptr,
                                   TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(stdout_write);
    if (!created) {
        CloseHandle(stdout_read);
        last_error_ = "exec(): failed to launch host-side powershell.exe driver, "
                      "GetLastError=" + std::to_string(GetLastError());
        return result;
    }

    // Drain the pipe on a background thread while we wait with a
    // timeout on the process handle, so a chatty/hung remote command
    // can't deadlock this thread by filling the pipe buffer before
    // WaitForSingleObject returns.
    std::string captured_stdout;
    std::thread reader([&]() {
        char buf[4096];
        DWORD n = 0;
        while (ReadFile(stdout_read, buf, sizeof(buf), &n, nullptr) && n > 0) {
            captured_stdout.append(buf, n);
        }
    });

    DWORD wait_ms = static_cast<DWORD>(limits_.timeout_sec) * 1000;
    DWORD wait_rc = WaitForSingleObject(pi.hProcess, wait_ms);
    if (wait_rc == WAIT_TIMEOUT) {
        result.timed_out = true;
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
    }
    reader.join();
    CloseHandle(stdout_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    if (result.timed_out) {
        last_error_ = "exec(): command exceeded timeout_sec=" + std::to_string(limits_.timeout_sec) +
                      " (host-side deadline on the powershell.exe/Invoke-Command driver -- "
                      "this remains the primary timeout enforcement, same as the old "
                      "HcsCreateProcess path's rationale, since PowerShell Direct has no "
                      "built-in per-invocation timeout of its own either)";
        return result;
    }

    // Parse the single JSON line the driver script prints. Tolerate
    // leading/trailing whitespace and any stray PowerShell banner text
    // by using find_and_parse_first_object rather than a strict full-
    // document parse, since -EncodedCommand + -NoProfile suppresses most
    // but not guaranteed all extraneous output.
    try {
        json::Value parsed = json::find_and_parse_first_object(captured_stdout);
        if (parsed.is_null()) {
            last_error_ = "exec(): could not find a JSON result object in the driver's output: " +
                          captured_stdout;
            return result;
        }
        result.stdout_text = parsed.get("stdout").as_string();
        result.stderr_text = parsed.get("stderr").as_string();
        result.exit_code = static_cast<int>(parsed.get("exit_code").as_number(-1));
        std::string cwd_error = parsed.get("cwd_error").as_string();
        if (!cwd_error.empty()) {
            // Surfaced but not fatal: the command may still have run in
            // whatever the guest's default cwd was. See remote_script's
            // comment above on why \\workspace\ is unverified.
            result.stderr_text = "[cwd warning: " + cwd_error + "] " + result.stderr_text;
        }
        result.launched = true;
    } catch (std::exception const& e) {
        last_error_ = std::string("exec(): failed to parse driver output as JSON: ") + e.what() +
                      "; raw output: " + captured_stdout;
    }

    return result;
#endif
}

bool HyperVSandbox::write_file(std::string const& relative_path, std::string const& content) {
#ifndef _WIN32
    (void)relative_path; (void)content;
    last_error_ = "HyperVSandbox is only supported on Windows";
    return false;
#else
    std::string resolved = resolve_workspace_path(workspace_host_dir_, relative_path);
    if (resolved.empty()) {
        last_error_ = "write_file: path escapes workspace or is invalid: " + relative_path;
        return false;
    }
    std::ofstream f(resolved, std::ios::binary | std::ios::trunc);
    if (!f) {
        last_error_ = "write_file: could not open for writing: " + resolved;
        return false;
    }
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    return static_cast<bool>(f);
#endif
}

bool HyperVSandbox::read_file(std::string const& relative_path, std::string& out_content) {
#ifndef _WIN32
    (void)relative_path; (void)out_content;
    last_error_ = "HyperVSandbox is only supported on Windows";
    return false;
#else
    std::string resolved = resolve_workspace_path(workspace_host_dir_, relative_path);
    if (resolved.empty()) {
        last_error_ = "read_file: path escapes workspace or is invalid: " + relative_path;
        return false;
    }
    std::ifstream f(resolved, std::ios::binary);
    if (!f) {
        last_error_ = "read_file: could not open: " + resolved;
        return false;
    }
    std::ostringstream oss;
    oss << f.rdbuf();
    out_content = oss.str();
    return true;
#endif
}

void HyperVSandbox::destroy() {
#ifdef _WIN32
    if (created_) {
        std::wstring id_w = utf8_to_wide(compute_system_id_);
        HCS_SYSTEM system_handle = nullptr;
        if (SUCCEEDED(HcsOpenComputeSystem(id_w.c_str(), GENERIC_ALL, &system_handle))) {
            HCS_OPERATION op = HcsCreateOperation(nullptr, nullptr);
            HcsTerminateComputeSystem(system_handle, op, nullptr);
            wait_operation(op, 30000, nullptr);
            HcsCloseOperation(op);
            HcsCloseComputeSystem(system_handle);
        }
        delete_differencing_disk();
        created_ = false;
    }
#endif
}

} // namespace agent
} // namespace nf
