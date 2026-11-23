#pragma once
// =============================================================================
// NanoForge — Sandbox Factory  (sandbox_factory.hpp)
//
// Single point that turns an AgentConfig into a concrete ISandbox. Keeps
// the #ifdef NF_AGENT_USE_HYPERV / NF_AGENT_USE_PODMAN compile-guard logic
// in one .cpp instead of scattered across the agent loop.
// =============================================================================
#include "sandbox.hpp"
#include "agent_config.hpp"
#include <memory>

namespace nf {
namespace agent {

// Resolves cfg.sandbox_backend (including Auto) and constructs the
// matching sandbox implementation. Returns nullptr if the resolved
// backend was not compiled into this binary (check nf_agent_capabilities()
// beforehand to give the user a clear error instead of a null deref).
std::unique_ptr<ISandbox> make_sandbox (AgentConfig const& cfg);

// Human-readable summary of which sandbox backends this binary was built
// with, e.g. "podman: yes, hyperv: no (built on non-Windows)". Mirrors the
// style of nf_backend_capabilities() in the core API.
const char* agent_sandbox_capabilities ();

} // namespace agent
} // namespace nf
