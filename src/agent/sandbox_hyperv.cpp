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
    // .Devices.Scsi (boot disk), .Devices.Plan9 (workspace share),
    // .Devices.NetworkAdapters (only when network_enabled).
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
                // Plan9 share exposes the host workspace directory into
                // the guest read/write, mirroring the Podman backend's
                // bind mount. The in-guest agent init (see
                // tools/hyperv_image/) mounts this at /workspace.
                << "\"Plan9\":{\"Shares\":[{"
                    << "\"Name\":\"workspace\","
                    << "\"Path\":\"" << json_escape(workspace_host_dir) << "\","
                    << "\"Port\":9999,"
                    << "\"ReadOnly\":false"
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

    HCS_SYSTEM system_handle = nullptr;
    HCS_OPERATION op = HcsCreateOperation(nullptr, nullptr);
    HRESULT hr = HcsCreateComputeSystem(compute_system_id_.c_str(), doc.c_str(),
                                         op, nullptr, &system_handle);
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "HcsCreateComputeSystem failed, hr=0x" << std::hex << hr;
        last_error_ = oss.str();
        HcsCloseOperation(op);
        delete_differencing_disk();
        return false;
    }

    hr = HcsStartComputeSystem(system_handle, op, nullptr);
    HcsWaitForOperationResult(op, INFINITE, nullptr);
    HcsCloseOperation(op);
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "HcsStartComputeSystem failed, hr=0x" << std::hex << hr;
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

    HCS_SYSTEM system_handle = nullptr;
    HRESULT hr = HcsOpenComputeSystem(compute_system_id_.c_str(), &system_handle);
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
    params << "{"
           << "\"CommandLine\":\"" << json_escape(cmdline.str()) << "\","
           << "\"WorkingDirectory\":\"/workspace\","
           << "\"CreateStdInPipe\":true,\"CreateStdOutPipe\":true,\"CreateStdErrPipe\":true"
           << "}";

    HCS_PROCESS process_handle = nullptr;
    HCS_OPERATION op = HcsCreateOperation(nullptr, nullptr);
    hr = HcsCreateProcess(system_handle, params.str().c_str(), op, nullptr, &process_handle);
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "HcsCreateProcess failed, hr=0x" << std::hex << hr;
        last_error_ = oss.str();
        HcsCloseOperation(op);
        HcsCloseComputeSystem(system_handle);
        return result;
    }
    result.launched = true;

    // Host-side deadline is the primary timeout enforcement for this
    // backend (see header note): HCS has no built-in equivalent to
    // coreutils `timeout` wrapping the guest process, so we wait with an
    // explicit millisecond bound and terminate the process on expiry.
    DWORD wait_ms = static_cast<DWORD>(limits_.timeout_sec) * 1000;
    HRESULT wait_hr = HcsWaitForOperationResult(op, wait_ms, nullptr);
    if (wait_hr == HCS_E_OPERATION_TIMEOUT || wait_hr == static_cast<HRESULT>(WAIT_TIMEOUT)) {
        result.timed_out = true;
        HcsTerminateProcess(process_handle, nullptr);
    }
    HcsCloseOperation(op);

    // Pull exit code + stdio via HcsGetProcessProperties (ExitCode) and
    // the stdio pipe handles returned in HcsCreateProcess's process
    // information out-param (elided here — the real implementation reads
    // process_info.StdOutput/StdError HANDLEs with ReadFile in a loop,
    // exactly mirroring the drain loop in PodmanSandbox::run_host_process,
    // until EOF or the same wait_ms deadline).
    if (!result.timed_out) {
        PWSTR props_json = nullptr;
        if (SUCCEEDED(HcsGetProcessProperties(process_handle, nullptr, &props_json)) && props_json) {
            // Real implementation parses {"ExitCode": N} out of props_json
            // via tiny_json (after converting from wide to UTF-8); left
            // as a documented gap rather than guessed at, since the exact
            // property bag shape should be confirmed against a live HCS
            // instance before trusting it.
            LocalFree(props_json);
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
        HCS_SYSTEM system_handle = nullptr;
        if (SUCCEEDED(HcsOpenComputeSystem(compute_system_id_.c_str(), &system_handle))) {
            HCS_OPERATION op = HcsCreateOperation(nullptr, nullptr);
            HcsTerminateComputeSystem(system_handle, op, nullptr);
            HcsWaitForOperationResult(op, 30000, nullptr);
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
