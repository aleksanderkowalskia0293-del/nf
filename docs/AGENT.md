# NanoForge Coding Agent

`nf_cli agent` runs a generate → parse → execute → feed-back loop on top of
the existing NanoForge inference engine, letting a model act as a coding
agent: it runs shell commands and reads/writes files inside an isolated
sandbox, one JSON tool call per turn, until it reports the task done.

```
nf_cli agent --model <file.nfw> [--tok <file.nft>] --task "..."
             [--agent-config agent.json] [--sandbox auto|hyperv|podman|none]
```

See `agent-config-example.json` for a starting config.

## Sandbox backends

| Backend | Platform | Isolation mechanism | Build flag |
|---|---|---|---|
| Podman  | Linux / macOS | Rootless container (`podman run`) | `NF_AGENT_USE_PODMAN` (default ON on non-Windows) |
| Hyper-V | Windows | Utility VM via the Host Compute Service (HCS) API | `NF_AGENT_USE_HYPERV` (default ON on Windows) |

`sandbox_backend: "auto"` in the config resolves to whichever backend
matches the host OS *and* was compiled in. Setting it explicitly to a
backend that wasn't compiled in produces a clear error at startup rather
than a confusing failure mid-session.

Both backends: default-deny network (`limits.network_enabled: false`),
per-command timeouts, CPU/memory caps, and file access confined to a
single workspace directory (`workspace_dir`) that's the only thing bind-
mounted / share-mounted into the sandbox. Path traversal (`..`, absolute
paths, symlink escapes) is rejected before touching the filesystem.

**Podman** needs the `podman` CLI on `PATH` (or set
`podman_binary_path`) and a pullable image (`podman_image`) with whatever
toolchain the task needs — a language-specific dev image, not bare
`alpine`, if the agent will be compiling code.

**Hyper-V** needs Hyper-V enabled and a prepared parent VHDX
(`hyperv_base_vhd`) containing a guest OS with an init process that can
accept exec requests over the HCS process API; a fresh copy-on-write
differencing disk is created per session and discarded afterward, so the
base image is never mutated. This backend has been written against the
documented HCS v2 API and compiles cleanly, but has not been exercised
against a live Hyper-V host — validate the exact JSON schema field names
for your Windows SDK version (they've shifted across releases) before
relying on it.

## Tool-call protocol

NanoForge's model output is plain text — there's no native concept of
tools. The agent loop looks for a single JSON object, optionally inside a
` ```json ` fence, on its own in the model's output each turn:

```json
{"tool": "exec", "args": {"argv": ["cargo", "build"]}}
{"tool": "write_file", "args": {"path": "src/main.rs", "content": "..."}}
{"tool": "read_file", "args": {"path": "src/main.rs"}}
{"tool": "finish", "args": {"summary": "Implemented the feature."}}
```

- `exec.argv` is a literal argument list, run with `cwd` at the workspace
  root — never a shell string. For shell features (pipes, globs), the
  model should emit `["/bin/sh", "-c", "..."]` explicitly.
- `write_file`/`read_file` paths are relative to the workspace root.
- `finish` ends the session; `args.summary` becomes the session's result.
- If a turn's output has no recognizable tool call, or the JSON is
  malformed, the loop tells the model so in the next turn instead of
  crashing the session — see `tool_protocol.hpp` (`ToolKind::NoToolCall`,
  `ParseError`, `Unknown`).

The exact system prompt sent to the model (which explains this
convention) is built by `build_system_prompt()` in `agent_loop.cpp` and
can be inspected directly if you want to adapt it for a specific model's
tool-calling style.

## Config reference (agent.json)

| Field | Default | Notes |
|---|---|---|
| `sandbox_backend` | `"auto"` | `auto` \| `hyperv` \| `podman` \| `none` |
| `workspace_dir` | `./nf_agent_workspace` | Host directory mounted into the sandbox |
| `max_agent_turns` | 25 | Hard cap on the generate↔exec cycle |
| `max_tool_output_bytes` | 8192 | Per-call output truncated (keeping the tail) before being fed back into context |
| `podman_binary_path` | `podman` | Resolved via `PATH` if not absolute |
| `podman_image` | `alpine:3.20` | Should match the task's toolchain |
| `hyperv_base_vhd` | — | Required if using the Hyper-V backend |
| `hyperv_vm_memory_mb` / `hyperv_vm_cpu_count` | 2048 / 2 | VM sizing |
| `limits.cpu_count` | 2 | |
| `limits.memory_mb` | 2048 | |
| `limits.timeout_sec` | 60 | Per-command wall-clock timeout |
| `limits.disk_quota_mb` | 4096 | Workspace size cap |
| `limits.network_enabled` | `false` | Default-deny; most coding tasks don't need it |

## Known limitations

- The growing transcript (system prompt + task + every prior turn) will
  eventually exceed the model's context window on long sessions; the
  loop stops cleanly when this happens rather than crashing, but there's
  currently no automatic summarization/trimming of older turns.
- The Hyper-V backend's live-hardware behavior (exact HCS schema, VSMB
  share permissions, differencing-disk creation) should be validated on
  a real Windows/Hyper-V host before production use.
