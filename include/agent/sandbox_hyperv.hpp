#pragma once
// =============================================================================
// NanoForge — Hyper-V Sandbox  (sandbox_hyperv.hpp)
//
// ISandbox implementation backed by a Hyper-V utility VM, driven through
// the Host Compute Service (HCS) API (vmcompute.dll / computecore.dll,
// declared in <computecore.h>/<computedefs.h> from the Windows SDK).
// Windows-only; compiled only when NF_AGENT_USE_HYPERV is defined (see
// CMakeLists.txt, which also gates this on MSVC + Windows SDK presence).
//
// This talks to the same underlying service Windows Containers and WSL2
// use (HCS), but drives it directly rather than going through Docker
// Desktop or wsl.exe, per the "raw Hyper-V" requirement: no Docker
// Desktop dependency, no WSL distro dependency — just the HCS API plus a
// prepared utility-VM VHDX (hyperv_base_vhd in AgentConfig) containing a
// minimal Linux or Windows guest with an init process that can accept
// exec requests.
//
// Lifecycle:
//   create()  -> HcsCreateComputeSystem() with a JSON document describing
//                a VM: base VHDX (copy-on-write differencing disk per
//                session so the base image is never mutated), memory/CPU
//                limits, a Plan9/VSMB share mapping workspace_host_dir
//                into the guest, and NIC settings (omitted entirely when
//                network_enabled=false, matching Podman's --network none).
//                HcsStartComputeSystem() then boots it.
//   exec()    -> HcsCreateProcess() inside the running compute system,
//                with stdio pipes wired to HCS's process host, and a
//                host-side wait timeout mirroring the Podman backend's
//                `timeout` wrapper (HCS has no in-guest timeout binary
//                equivalent to coreutils `timeout` by default, so the
//                host-side deadline here is the *primary* enforcement,
//                not a secondary net as in the Podman backend).
//   write/read_file() -> host filesystem I/O against workspace_host_dir,
//                the same directory that's VSMB/Plan9-shared into the
//                guest, exactly mirroring the Podman backend's approach
//                of using the bind mount rather than a guest-side copy
//                command — same path-confinement logic is reused.
//   destroy() -> HcsTerminateComputeSystem() + HcsCloseComputeSystem(),
//                then delete the differencing disk.
//
// IMPORTANT — untested on real hardware: this backend is written against
// the documented HCS API surface and its JSON compute-system schema, but
// has only been compiled (not run) in this environment, since HCS is
// Windows-only and this development sandbox is Linux. Treat this as a
// solid, conventions-following starting point that needs validation on
// an actual Windows machine with Hyper-V enabled and a prepared base VHDX
// before trusting it in production — in particular: (1) the exact JSON
// schema field names for the HCS version in use (v2 schema shifts
// between Windows releases), (2) VSMB share permissions/ACL setup for
// the workspace mount, and (3) differencing-disk creation via
// `Get-VHD`/`New-VHD -ParentPath` (done via PowerShell subprocess here
// rather than the VirtDisk API, to keep the Win32 surface smaller).
// =============================================================================
#include "../../include/agent/sandbox.hpp"
#include <string>

namespace nf {
namespace agent {

class HyperVSandbox : public ISandbox {
public:
    // base_vhd_path: path to the golden/parent VHDX for the utility VM.
    // Must already have a guest OS + minimal agent init process installed
    // (see tools/hyperv_image/ for the packer script that builds this).
    explicit HyperVSandbox(std::string base_vhd_path);
    ~HyperVSandbox() override;

    bool create(std::string const& workspace_host_dir, SandboxLimits const& limits) override;
    ExecResult exec(std::vector<std::string> const& argv) override;
    bool write_file(std::string const& relative_path, std::string const& content) override;
    bool read_file(std::string const& relative_path, std::string& out_content) override;
    void destroy() override;
    const char* backend_name() const override { return "hyperv"; }
    std::string const& last_error() const override { return last_error_; }

    // Builds the HCS v2 schema JSON document for HcsCreateComputeSystem
    // from limits/workspace/base disk. Exposed for unit testing the
    // document shape without a live HCS service (e.g. on the Linux CI
    // machine that builds this file only up to -fsyntax-only, or via a
    // JSON-schema snapshot test on Windows).
    static std::string build_compute_system_document(std::string const& differencing_vhd_path,
                                                        std::string const& workspace_host_dir,
                                                        SandboxLimits const& limits);

    // Same path-confinement contract as PodmanSandbox::resolve_workspace_path
    // (".." / absolute-path / symlink-escape rejection); duplicated rather
    // than shared across the Windows/Linux compile boundary since the two
    // backends are never linked into the same TU guard.
    static std::string resolve_workspace_path(std::string const& workspace_root,
                                                std::string const& relative_path);

private:
    std::string base_vhd_path_;
    std::string differencing_vhd_path_;
    std::string workspace_host_dir_;
    std::string compute_system_id_;
    SandboxLimits limits_;
    bool created_ = false;
    mutable std::string last_error_;

    bool create_differencing_disk();
    void delete_differencing_disk();
};

} // namespace agent
} // namespace nf
