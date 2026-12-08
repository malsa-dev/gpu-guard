# gpu-guard

[![CI](https://github.com/malsa-dev/gpu-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/malsa-dev/gpu-guard/actions/workflows/ci.yml)
[![npm version](https://img.shields.io/npm/v/%40malsa-dev%2Fgpu-guard.svg)](https://www.npmjs.com/package/@malsa-dev/gpu-guard)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Stop OOM crashes without serializing a 32 GB GPU or a 128 GB unified-memory machine.**

Zero-dependency cross-platform GPU & unified-memory guard for local AI workflows and coding agents (**Claude Code**, **Codex**, **Antigravity**).

https://github.com/user-attachments/assets/2d57b6f6-c538-4a07-8914-fe60a751bd88

---

## Why `gpu-guard`?

When multiple terminals, background jobs, or coding-agent subagents launch local inference, image generation, or training on the same machine, two opposite failure modes happen:

1. **No guard -> OOM crashes**: Two models load at once, exhaust VRAM or system RAM, and crash both jobs (or freeze the desktop).
2. **Naive 1-at-a-time mutex -> wasted hardware**: Hard-coding "only one GPU job at a time" works on an 8–16 GB card, but bottlenecks a **24–32 GB GPU** (RTX 4090 / 5090), **48 GB workstation GPU**, or **128 GB unified-memory host** (NVIDIA DGX Spark, Apple Silicon Mac Studio) that can comfortably run multiple 8–12 GB jobs in parallel.

`gpu-guard` lets each user configure **when** the guard engages on their own machine:

```bash
# Auto-detect your GPU / unified memory and apply a tailored preset
gpu-guard doctor --apply

# Or set your own trigger: engage queue only when free memory drops below 12 GB
gpu-guard config set --when-free-lt 12GB

# Or engage queue only when used memory reaches 16 GB or more
gpu-guard config set --when-used-ge 16GB

# Or enforce strict 1-at-a-time on smaller GPUs
gpu-guard config set --mode exclusive --min-free-ram 4GB
```

---

## Key Features

- **Threshold-triggered concurrency (`threshold` mode)**: Run jobs in parallel while memory is below your limit, and automatically FIFO-queue new jobs once `--when-used-ge <size>` or `--when-free-lt <size>` is reached. Clearing all thresholds automatically returns `threshold` to `exclusive`.
- **Fail-safe lifetime `--need` reservation (2-tier model)**:
  - **Tier 1 (per-process VRAM telemetry)**: On `nvidia-smi` and Windows PDH, VRAM is attributed across each lease's timestamp-verified descendant process tree (wrapper, child shims like venv `python.exe`, and spawned workers — rejecting older orphan trees from recycled Windows PIDs) so `pending = max(0, need - actualVram)` tracks remaining reservations without double-counting once weights load.
  - **Tier 2 (pessimistic aggregate fallback)**: On aggregate-only backends (Apple Silicon UMA, DGX Spark UMA, Linux `amdgpu` sysfs) or while a process is cold-starting at 0 B, pure `--need` workloads use `pending = min(sumNeed, max(0, maxBaseline + sumNeed - unmeasuredUsed))` so reservations persist for the full lease lifetime without double-counting once weights load, and deliberately stay conservative (fail-safe against OOM) when unbudgeted leases, cross-pool leases, or unmanaged memory drops make attribution ambiguous.
  - For jobs without `--need`, a configurable `--warmup 10s` launch gate serializes simultaneous cold starts long enough for actual memory allocation to register.
- **Budget packing (`budget` mode)**: Pack multiple `--need` workloads concurrently up to `total - headroom` (unbudgeted jobs wait for active leases rather than bypassing budget accounting).
- **Dedicated VRAM + Unified Memory (UMA) probes**:
  - **NVIDIA (Linux / Windows)**: `nvidia-smi` dedicated VRAM + per-process tracking (with Windows PDH fallback when WDDM reports `[N/A]` per-process memory); automatically promotes `[N/A]` UMA devices (e.g., NVIDIA DGX Spark GB10 / Jetson) to Linux `/proc/meminfo` `MemAvailable`.
  - **Linux AMD (`amdgpu`)**: Zero-spawn DRM sysfs (`/sys/class/drm/card*/device/mem_info_vram_*`) with `rocm-smi` fallback.
  - **macOS Apple Silicon**: Unified memory via `sysctl hw.memsize` + `vm_stat` reclaimable pages.
  - **Windows AMD / Intel / Vendor-neutral**: 64-bit `HKLM\SOFTWARE\Microsoft\DirectX` (`AdapterLuid` + `DedicatedVideoMemory`) paired 1:1 with Windows PDH `typeperf` LUIDs (handling comma-decimal locales and ignoring stale removed cards).
- **Crash-safe atomic locking & deadlock-free same-GPU nesting**: Hard-link atomic coordinator lock (`linkSync`) with safe stale-lock reclamation, attached child-PID tracking, automatic dead-PID recovery, per-GPU scoping on dedicated multi-GPU hosts, and deadlock-free same-GPU nested re-entry across all modes via `GPU_GUARD_ANCESTOR_LEASES`.
- **Built-in ComfyUI & Ollama adapters**: Auto-detects local ComfyUI queues (`/queue`) and Ollama resident models (`/api/ps`), and unloads VRAM on demand (`gpu-guard free`) or after the last active lease exits (`--unload` / config `unloadOnRelease`), plus optional trusted `onRelease` hooks.
- **Fast fail-open coding-agent `PreToolUse` hook**: Pattern-matches commands first (~0 ms probe overhead for non-GPU commands like `git status`), fails open on errors, and denies raw GPU launches when guarded so the agent wraps them with `gpu-guard run -- ...`.
- **Zero runtime dependencies**: Pure Node.js ESM (`node >= 20`).

---

## Quick Start

### 1. Install

```bash
npm install -g @malsa-dev/gpu-guard
```

Or run directly from source:

```bash
git clone https://github.com/malsa-dev/gpu-guard.git
cd gpu-guard
npm test
```

### 2. Inspect hardware & configure once

```bash
# Inspect detected GPU, memory pool, and recommended preset
gpu-guard doctor

# Apply the recommendation automatically (refuses if GPU probe fell back to RAM-only)
gpu-guard doctor --apply
```

Manual per-machine examples:

```bash
# 24-32 GB GPU (RTX 4090 / 5090): allow concurrent jobs while at least 10 GB VRAM stays free
gpu-guard config set --when-free-lt 10GB

# 32 GB GPU: engage guard once 16 GB or more VRAM is in use
gpu-guard config set --when-used-ge 16GB

# 128 GB DGX Spark / Mac Studio: unified memory pool, keep 24 GB headroom
gpu-guard config set --when-free-lt 24GB

# 16 GB GPU: strict 1-at-a-time + 4 GB system RAM floor
gpu-guard config set --mode exclusive --min-free-ram 4GB

# Budget mode: pack concurrent --need jobs while preserving 4 GB headroom
gpu-guard config set --mode budget --when-free-lt 4GB

# View or reset saved configuration
gpu-guard config show
gpu-guard config reset
```

> **Unit convention**: Size units (`KB`, `MB`, `GB`, `TB`, `KiB`, `MiB`, `GiB`, `TiB`) use binary `1024^n` multipliers to match GPU VRAM reporting (`nvidia-smi` MiB and OS GiB). Pass `off` to clear a threshold (e.g., `gpu-guard config set --when-used-ge off`).

### 3. Run GPU workloads safely

```bash
# Basic wrapped run (uses your saved machine policy)
gpu-guard run --name comfy-render -- python render.py

# Declare expected footprint for instant parallel packing with cold-start protection
gpu-guard run --name whisper --need 6GB -- whisper-cli -f audio.wav

# One-off threshold override + unload ComfyUI/Ollama VRAM when done
gpu-guard run --name train --when-free-lt 8GB --unload -- torchrun train.py

# Check status (exit 0 = ready, exit 10 = guarded/busy; read-only, never creates state dirs)
gpu-guard status
gpu-guard status --json

# Inspect active leases and FIFO waiting queue
gpu-guard queue

# Advisory wait until GPU looks ready (exit 0 = ready, exit 11 = timeout; use `run` or `acquire` for atomic admission)
gpu-guard wait --timeout 5m

# Manually flush ComfyUI / Ollama VRAM right now
gpu-guard free
```

> **Windows `.cmd`/`.bat` shims**: To avoid Windows `cmd.exe` argument injection (CVE-2024-27980), `gpu-guard run` does not implicitly route `.cmd`/`.bat` files through `cmd.exe`. Prefer invoking native `.exe` binaries directly (e.g. `node.exe`, `python.exe`). If you must run a batch shim, wrap explicitly with an absolute shell path: `gpu-guard run -- C:\Windows\System32\cmd.exe /d /c npm run build` — and never pass untrusted or quote-breaking arguments through `cmd.exe`, as `cmd.exe` still re-parses metacharacters.

---

## How Cold-Start Race Protection Works

A naive threshold check (`if free >= 12GB: run`) breaks when two agents launch 20 GB models within 100 ms of each other: both see 30 GB free before either process loads CUDA weights, both launch, and both OOM seconds later.

`gpu-guard` prevents this inside a short atomic coordinator lock (`linkSync`):

1. **With `--need <size>`**: Each lease records `needBytes`, its baseline, and its memory pool.
   - **Tier 1 (per-process tree attribution)**: When the hardware backend reports per-process VRAM (`nvidia-smi`, Windows PDH), `gpu-guard` attributes VRAM across the lease's timestamp-verified descendant process tree (wrapper PID, attached child PID, and grandchild workers — discarding edges where a child started before its parent or lacks start timestamps, which prevents recycled Windows PIDs from claiming unrelated orphan trees) and computes `pending = max(0, need - actualVram)`.
   - **Tier 2 (pessimistic aggregate fallback)**: On aggregate-only backends (Apple Silicon UMA, Linux `amdgpu` sysfs, DGX Spark UMA), daemon-held workloads (e.g., `ollama run`), or while a process is still cold-starting at 0 B:
     - Pure `--need` workloads track `effectiveUsed = measuredUsed + min(sumNeed, max(0, maxBaseline + sumNeed - unmeasuredUsed))` with zero double-counting once weights load.
     - New unbudgeted jobs are gated (`pending-budget-gate`) while unattributed `--need` reservations are still pending in `threshold` mode. Once any unbudgeted lease is active concurrently with an unattributed `--need` lease, `gpu-guard` conservatively holds the unattributed lease's full `--need` until either the unbudgeted lease exits or per-process VRAM attribution registers — preventing OOM overcommits if the budgeted job unloads and reloads between stages while the unbudgeted job grows.
     - Whenever ambiguity makes attribution impossible (e.g., an active unbudgeted lease, cross-pool leases mixing `dedicated` and `unified`, unverified process-table telemetry, or an earlier process releasing memory while a `--need` lease is active), `gpu-guard` fails safe on the **pessimistic** side rather than risking OOM overcommit.
2. **Without `--need`**: An unbudgeted lease holds a short `--warmup` launch gate (default `10s`) so the next queued job waits for actual memory usage to register, then runs in parallel if memory stays within your threshold.
3. **No self-starvation & fast impossible rejection**:
   - A standalone job on an idle lease queue is not blocked by projecting its own `--need` against `--when-free-lt` or `--when-used-ge`: as long as current unmanaged usage is already within your configured thresholds and physical free memory is at least `--need`, it starts immediately.
   - Requesting `--need` or `--when-free-lt` larger than total device memory fails immediately (`exit 2`) instead of blocking the queue forever.

---

## ComfyUI, Ollama, and Custom Unload Hooks

ComfyUI (`http://127.0.0.1:8188`) and Ollama (`http://127.0.0.1:11434`) are **auto-detected** silently when running locally (and ignored with no error when absent).

```bash
# Automatically unload ComfyUI & Ollama VRAM when the last active lease finishes
gpu-guard config set --comfyui-unload true --ollama-unload true

# Customize multiple ComfyUI ports or Ollama URL
gpu-guard config set --comfyui-url http://127.0.0.1:8188,http://127.0.0.1:8189 --ollama-url http://127.0.0.1:11434

# Optional custom release command (stored with 0600 permissions in your trusted user config)
gpu-guard config set --on-release "curl -s -X POST http://127.0.0.1:8000/sleep"
```

---

## Coding Agent Integration

Generate ready-to-paste `PreToolUse` hook configs for **Claude Code** / **Codex** and a 3-line instruction rule for `AGENTS.md` / `CLAUDE.md` / `GEMINI.md`:

```bash
gpu-guard init --harness all
```

`gpu-guard hook` checks command patterns first (~0 ms hardware probe overhead for non-GPU commands) and fails open on malformed input or broken config so it never bricks your shell.

---

## Exit Codes

| Code | Meaning |
| :--- | :--- |
| `0` | Ready (`status`, `wait`), command succeeded (`run`), or hook allowed |
| `2` | Invalid CLI usage/arguments, impossible `--need`, refused `doctor --apply`, or Codex `hook` deny |
| `10` | GPU is currently guarded/busy (`status`) |
| `11` | Timeout waiting for GPU availability (`wait`, `run`, `acquire`) |
| *child* | `run` forwards the wrapped command's exact exit code (`128 + signal` on POSIX signals) |

---

## Security & Trust Boundaries

- **No untrusted repo config auto-loading**: `gpu-guard` never loads `./gpu-guard.config.json` from the current working directory. Policies and `onRelease` hooks are read strictly from your user config path (`0600` mode) or explicit `--config` / `GPU_GUARD_CONFIG`.
- **Trusted binary resolution & CWD hijack protection**: On Windows, internal probe utilities (`reg.exe`, `typeperf.exe`, `powershell.exe`, `cmd.exe`, `nvidia-smi.exe`) are resolved strictly from `%SystemRoot%\System32` / `%ProgramFiles%\NVIDIA Corporation\NVSMI`. For wrapped `gpu-guard run -- <exe>`, bare command names are resolved strictly from absolute directories in `PATH` (never CWD) across all supported Node versions (`>= 20`) without mutating child environment variables.
- **Per-user verified state directory**: State defaults to `LOCALAPPDATA\gpu-guard` (Windows), `$XDG_RUNTIME_DIR/gpu-guard` (Linux), or `$TMPDIR/gpu-guard-<uid>` verified via `lstat` (non-symlink, current-user owned, `0700`). Read-only `status` never creates directories or deletes files, and foreign `*.json` files are never touched.
- **Sanitized JSON output**: `status --json` omits external process command lines to prevent leaking arguments into agent transcripts.

---

## Limitations

- **Per-user coordination only**: State directories enforce current-user ownership (`0700` on POSIX) to prevent symlink and cross-user tampering; separate OS user accounts on a shared host do not share leases.
- **Unload safety with concurrent leases**: `run --unload` and `release --unload` skip adapter unloading while other active leases are still running (to avoid evicting another job's loaded model); use `gpu-guard free` when you explicitly want an immediate global unload.
- **Aggregate-only backends (no per-process VRAM)**: On backends without per-process VRAM telemetry (macOS unified memory, Linux `amdgpu` sysfs, DGX Spark UMA) or when VRAM is held by an external daemon outside the wrapped process tree (e.g., `ollama serve`):
  - External unmanaged memory spikes *after* a `--need` lease is admitted cannot be distinguished from the budgeted lease loading its own weights.
  - Conversely, when an external process releases memory or any unbudgeted lease runs concurrently with an unattributed `--need` lease, `gpu-guard` intentionally stays **pessimistic** (holding the unattributed lease's full `--need` until the unbudgeted lease exits, per-process attribution registers, or the active lease set drains) so stage switches or concurrent memory shifts never cause OOM overcommit. While held, additional unbudgeted jobs wait at `pending-budget-gate` (and occupy the strict FIFO head); passing `--need` consistently on aggregate-only hosts avoids conservative holds.
- **Nested re-entry**: Calling `gpu-guard run` inside an already-guarded process on the same GPU (or `unified` pool) reuses the ancestor lease to prevent deadlocks (any larger inner `--need` is advisory and logs a status notice); targeting a different `--gpu <index>` on dedicated multi-GPU hosts acquires an independent lease for that GPU.
- **Testing hook (`GPU_GUARD_MOCK_SNAPSHOT`)**: Setting `GPU_GUARD_MOCK_SNAPSHOT` (inline JSON or `@/path/to/file.json`) overrides hardware probing for automated testing and CI simulations; leave unset in production.
- **Advisory `wait`**: `gpu-guard wait` does not reserve a lease; use `gpu-guard run` or `gpu-guard acquire` for race-free admission.
- **Strict FIFO queue**: Admission checks the head of the queue (`position === 1`) to guarantee fairness and prevent large-job starvation; a small job queued behind a waiting large job waits its turn.
- **Platform probe boundaries**: Linux sysfs (`mem_info_vram_*`) covers `amdgpu` drivers; macOS `vm_stat` estimates reclaimable unified memory without querying private Metal working-set counters; Windows/macOS verify PID liveness via `process.kill(pid, 0)` (Linux also checks `/proc/<pid>/stat` start ticks against PID reuse).
- **Cooperative enforcement**: `gpu-guard` coordinates wrapped jobs and detects unmanaged heavy GPU processes, but does not forcefully kill external programs.

---

## License

MIT © 2026 Malsa Dev
