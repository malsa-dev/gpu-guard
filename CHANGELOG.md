# Changelog

All notable changes to `@malsa-dev/gpu-guard` will be documented in this file.

## [0.1.0] - 2026-12-08

### Added
- Zero-dependency cross-platform GPU & unified-memory guard CLI (`@malsa-dev/gpu-guard`, `node >= 20`).
- Three guard modes: `exclusive` (1-at-a-time), `threshold` (engage only when `--when-used-ge` or `--when-free-lt` triggers), and `budget` (pack concurrent `--need` jobs while keeping headroom).
- Fail-safe 2-tier lifetime `--need` reservation model: Tier 1 timestamp-verified descendant-process-tree VRAM attribution (`nvidia-smi`, Windows PDH, protecting against Windows orphan PID reuse) plus Tier 2 pessimistic aggregate fallback preventing cold-start OOM stampedes, mixed unbudgeted/budgeted overcommits, and cross-pool baseline confusion, alongside a `--warmup` launch gate for unbudgeted jobs.
- Trusted cross-platform hardware probes (never resolving Windows binaries from CWD):
  - NVIDIA (`nvidia-smi`), including automatic DGX Spark / Jetson UMA `[N/A]` promotion and Windows WDDM PDH fallback.
  - Linux `amdgpu` DRM sysfs (`mem_info_vram_{total,used}`) with `rocm-smi` fallback.
  - macOS Apple Silicon unified memory (`sysctl hw.memsize` + `vm_stat`).
  - Windows 64-bit `HKLM\SOFTWARE\Microsoft\DirectX` (`AdapterLuid` + `DedicatedVideoMemory`) paired 1:1 with PDH `typeperf` LUIDs and comma-decimal locale support.
- Hard-link atomic coordinator lock (`linkSync`) with safe stale-lock reclamation, attached child-PID tracking, FIFO waiting queue, per-GPU scoping on dedicated multi-GPU hosts, and deadlock-free nested re-entry across all modes.
- Built-in auto-detected ComfyUI (`/queue`, `/free`) and Ollama (`/api/ps`, `keep_alive: 0` with `/api/embed` fallback) adapters, plus optional trusted `onRelease` hooks.
- Hardware diagnostics & one-command preset setup (`gpu-guard doctor [--apply]`).
- Fast fail-open coding-agent `PreToolUse` hook (`gpu-guard hook`) and snippet generator (`gpu-guard init`).
