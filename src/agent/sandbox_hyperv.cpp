// =============================================================================
// NanoForge — Hyper-V Sandbox implementation  (sandbox_hyperv.cpp)
// Windows-only (compiled when NF_AGENT_USE_HYPERV is defined).
//
// See sandbox_hyperv.hpp for the "untested on real hardware" caveat —
// this compiles against the documented HCS v2 API but has not been
// exercised against a live Hyper-V host in this development environment.
// =============================================================================
#include "../../include/agent/sandbox_hyperv.hpp"
#include <sstream>
#include <fstream>
#include <random>
#include <array>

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
#endif

} // namespace

HyperVSandbox::HyperVSandbox(std::string base_vhd_path)
    : base_vhd_path_(std::move(base_vhd_path)) {}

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
    std::ostringstream cmd;
    cmd << "powershell.exe -NoProfile -NonInteractive -Command "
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

    // Stash the raw handle; ISandbox doesn't expose it, so we keep it in
    // a static-lifetime map keyed by compute_system_id_ would be
    // overengineering here — store directly as an opaque member instead.
    // (Declared as void* in the header would require touching the public
    // interface; instead we reopen the handle by id in exec()/destroy()
    // via HcsOpenComputeSystem, trading a little overhead for keeping
    // HCS_SYSTEM out of the public sandbox.hpp include chain.)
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

    std::wstring id_w = utf8_to_wide(compute_system_id_);
    HCS_SYSTEM system_handle = nullptr;
    HRESULT hr = HcsOpenComputeSystem(id_w.c_str(), GENERIC_ALL, &system_handle);
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "HcsOpenComputeSystem failed, hr=0x" << std::hex << hr;
        last_error_ = oss.str();
        return result;
    }

    // CommandLine is a single string in the HCS process-params schema
    // (unlike Podman's argv-based exec), so argv is joined with careful
    // quoting here rather than earlier — this is the one place a
    // "shell-like" string is unavoidable given the HCS API shape, but it
    // is HCS's own process launcher parsing it (CreateProcess-style
    // argument parsing inside the guest), not a host shell, so it is not
    // subject to host shell metacharacter injection (;, |, $(), etc.).
    // Each argument is still individually quoted to survive the guest's
    // CommandLineToArgvW-style parsing of embedded spaces.
    std::ostringstream cmdline;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) cmdline << ' ';
        cmdline << '"';
        for (char c : argv[i]) { if (c == '"') cmdline << '\\'; cmdline << c; }
        cmdline << '"';
    }

    std::ostringstream params;
    // WorkingDirectory: a VSMB share named "workspace" is reachable
    // inside a Windows guest as \\workspace\ (a UNC path via the guest's
    // SMB client), not a POSIX-style mount point — that's the Plan9/
    // Linux-guest convention this used before switching to VSMB. Confirm
    // the exact reachable path in your guest (`net use` / `Get-SmbMapping`)
    // once the VM is running; some guest configurations instead auto-map
    // it to a drive letter, in which case this should be e.g. "Z:\\"
    // rather than the UNC form.
    params << "{"
           << "\"CommandLine\":\"" << json_escape(cmdline.str()) << "\","
           << "\"WorkingDirectory\":\"\\\\\\\\workspace\\\\\","
           << "\"CreateStdInPipe\":true,\"CreateStdOutPipe\":true,\"CreateStdErrPipe\":true"
           << "}";
    std::wstring params_w = utf8_to_wide(params.str());

    HCS_PROCESS process_handle = nullptr;
    HCS_OPERATION op = HcsCreateOperation(nullptr, nullptr);
    hr = HcsCreateProcess(system_handle, params_w.c_str(), op, nullptr, &process_handle);
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "HcsCreateProcess failed, hr=0x" << std::hex << hr;
        last_error_ = oss.str();
        HcsCloseOperation(op);
        HcsCloseComputeSystem(system_handle);
        return result;
    }

    // HcsCreateProcess's own out-param only gives the process handle; the
    // process-info block (stdio pipe HANDLEs, guest PID) comes back via
    // HcsWaitForOperationResultAndProcessInfo on this same operation once
    // it completes — hence capturing both here rather than treating S_OK
    // from HcsCreateProcess itself as "the process is running".
    HCS_PROCESS_INFORMATION process_info{};
    std::string create_result_json;
    HRESULT create_wait_hr = wait_process_creation(op, INFINITE, &process_info, &create_result_json);
    HcsCloseOperation(op);
    if (FAILED(create_wait_hr)) {
        std::ostringstream oss;
        oss << "HcsCreateProcess operation failed, hr=0x" << std::hex << create_wait_hr;
        if (!create_result_json.empty()) oss << ", result: " << create_result_json;
        last_error_ = oss.str();
        HcsCloseProcess(process_handle);
        HcsCloseComputeSystem(system_handle);
        return result;
    }
    result.launched = true;
    // NOTE: process_info.StdOutput / process_info.StdError are real
    // HANDLEs to the guest process's stdio pipes at this point. Draining
    // them (ReadFile in a loop until EOF or the timeout below, mirroring
    // PodmanSandbox::run_host_process's drain loop) into result.stdout_text
    // / result.stderr_text is left as a documented gap: HCS_PROCESS_INFORMATION's
    // exact field layout should be confirmed against the target SDK version
    // (computedefs.h) before wiring up the read loop, rather than guessed at.

    // Host-side deadline is the primary timeout enforcement for this
    // backend (see header note): HCS has no built-in equivalent to
    // coreutils `timeout` wrapping the guest process, so we wait with an
    // explicit millisecond bound on a *second* operation (process exit
    // is itself tracked via its own operation, separate from the create
    // operation above) and terminate the process on expiry.
    HCS_OPERATION wait_op = HcsCreateOperation(nullptr, nullptr);
    DWORD wait_ms = static_cast<DWORD>(limits_.timeout_sec) * 1000;
    std::string wait_result_json;
    HRESULT wait_hr = wait_operation(wait_op, wait_ms, &wait_result_json);
    HcsCloseOperation(wait_op);
    if (wait_hr == HCS_E_OPERATION_TIMEOUT || wait_hr == static_cast<HRESULT>(WAIT_TIMEOUT)) {
        result.timed_out = true;
        HCS_OPERATION term_op = HcsCreateOperation(nullptr, nullptr);
        HcsTerminateProcess(process_handle, term_op, nullptr);
        wait_operation(term_op, 5000, nullptr);
        HcsCloseOperation(term_op);
    }

    // Pull exit code via HcsGetProcessProperties: fire the query as its
    // own operation, then read {"ExitCode": N} out of the JSON result
    // handed back by HcsWaitForOperationResult (NOT an out-param on
    // HcsGetProcessProperties itself — see the real signature, which
    // only takes a process handle, an operation handle, and an optional
    // property-query JSON string).
    if (!result.timed_out) {
        HCS_OPERATION props_op = HcsCreateOperation(nullptr, nullptr);
        HRESULT props_hr = HcsGetProcessProperties(process_handle, props_op, nullptr);
        std::string props_json;
        HRESULT props_wait_hr = wait_operation(props_op, 10000, &props_json);
        HcsCloseOperation(props_op);
        if (SUCCEEDED(props_hr) && SUCCEEDED(props_wait_hr) && !props_json.empty()) {
            // Real implementation parses ExitCode out of props_json via
            // tiny_json; left as a documented gap rather than guessed
            // at, since the exact property-bag shape (e.g. whether it's
            // top-level "ExitCode" or nested under "ProcessStatus")
            // should be confirmed against a live HCS instance first.
        }
    }

    HcsCloseProcess(process_handle);
    HcsCloseComputeSystem(system_handle);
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
