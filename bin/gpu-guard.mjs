#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { unloadAdapters } from '../src/adapters.mjs';
import { DEFAULT_CONFIG, MODES, POOLS, applyConfigPatch, defaultConfigPath, defaultStateDir, loadConfig, normAdapterState, recommendPreset, saveConfig } from '../src/config.mjs';
import { acquireLease, evaluateAgentHook, inspectStatus, matchesHookCommand, runGuarded, waitUntilReady } from '../src/scheduler.mjs';
import { StateStore } from '../src/state.mjs';
import { formatBytes, formatDuration, parseBytes, parseDurationMs } from '../src/units.mjs';

const BIN_PATH = fileURLToPath(import.meta.url);
const PKG = JSON.parse(fs.readFileSync(path.resolve(path.dirname(BIN_PATH), '..', 'package.json'), 'utf8'));

const HELP = `gpu-guard v${PKG.version} — Cross-platform GPU & unified-memory guard

Usage:
  gpu-guard status [--json] [--when-used-ge <size>] [--when-free-lt <size>]
  gpu-guard queue [--json]
  gpu-guard run [--name <job>] [--need <size>] [--mode <m>] [--when-used-ge <size>] [--when-free-lt <size>] [--min-free-ram <size>] [--warmup <dur>] [--timeout <dur>] [--unload] -- <cmd...>
  gpu-guard wait [--need <size>] [--timeout <dur>] [--json]
  gpu-guard acquire --name <job> --pid <pid> [--need <size>] [--timeout <dur>]
  gpu-guard release --pid <pid> [--unload]
  gpu-guard free [--json]
  gpu-guard config show|set|reset|path [options]
  gpu-guard doctor [--apply] [--json]
  gpu-guard init [--harness all|claude|codex|antigravity]
  gpu-guard hook [--harness auto|claude|codex|antigravity]

Policy Options:
  --mode <exclusive|threshold|budget>   Guard mode (auto-switches when limits are set/cleared)
  --pool <auto|dedicated|unified>       Memory pool (dedicated VRAM vs unified memory)
  --when-used-ge <size|off>             Engage guard when memory used >= size (e.g. 16GB)
  --when-free-lt <size|off>             Engage guard when free memory < size (e.g. 12GB)
  --min-free-ram <size|off>             Minimum free system RAM floor on dedicated-GPU hosts
  --need <size>                         Declare expected footprint to prevent cold-start OOM races
  --warmup <dur>                        Cold-start launch gate for unbudgeted jobs (default 10s)
  --poll <dur>                          Queue polling interval (default 2s, min 200ms)
  --gpu <index>                         GPU index (default 0)

Exit codes: 0 ready/ok | 10 guarded/busy | 11 timeout | 2 usage/hook deny
`;

const parseBool = (v) => {
  if (typeof v === 'boolean') return v;
  const s = String(v).trim().toLowerCase();
  if (['1', 'true', 'yes', 'on'].includes(s)) return true;
  if (['0', 'false', 'no', 'off'].includes(s)) return false;
  throw new Error(`Invalid boolean "${v}"`);
};

const OPT_SPECS = {
  '--mode': { key: 'mode', req: true, cfg: true, parse: (v) => { if (!MODES.has(v)) throw new Error(`Invalid --mode "${v}" (use exclusive, threshold, budget)`); return v; } },
  '--pool': { key: 'pool', req: true, cfg: true, parse: (v) => { if (!POOLS.has(v)) throw new Error(`Invalid --pool "${v}" (use auto, dedicated, unified)`); return v; } },
  '--gpu': { key: 'gpuIndex', cfg: true, parse: (v) => { const n = Number(v); if (!Number.isInteger(n) || n < 0) throw new Error(`Invalid --gpu "${v}"`); return n; } },
  '--state-dir': { key: 'stateDir', cfg: true, parse: (v) => (v === 'off' ? null : v) },
  '--when-used-ge': { key: 'engageUsedAtBytes', req: true, cfg: true, parse: (v) => { const b = parseBytes(v, { allowNull: true }); if (b === 0) throw new Error('--when-used-ge must be > 0 or off'); return b; } },
  '--when-free-lt': { key: 'minFreeBytes', req: true, cfg: true, parse: (v) => parseBytes(v, { allowNull: true }) },
  '--min-free-ram': { key: 'minFreeRamBytes', req: true, cfg: true, parse: (v) => parseBytes(v, { allowNull: true }) },
  '--need': { key: 'needBytes', req: true, parse: (v) => parseBytes(v, { allowNull: true }) },
  '--default-need': { key: 'defaultNeedBytes', cfg: true, parse: (v) => parseBytes(v, { allowNull: true }) },
  '--unmanaged-vram': { key: 'unmanagedVramBytes', cfg: true, parse: (v) => parseBytes(v, { allowNull: true }) },
  '--warmup': { key: 'warmupMs', req: true, cfg: true, parse: parseDurationMs },
  '--poll': { key: 'pollMs', req: true, cfg: true, parse: (v) => Math.max(200, parseDurationMs(v)) },
  '--comfyui': { key: 'comfyuiEnabled', cfg: true, parse: (v) => normAdapterState(v, 'auto') },
  '--comfyui-url': { key: 'comfyuiUrls', cfg: true, parse: (v) => v.split(',').map((s) => s.trim()).filter(Boolean) },
  '--comfyui-unload': { key: 'comfyuiUnload', cfg: true, parse: parseBool },
  '--comfyui-block-queue': { key: 'comfyuiBlockOnQueue', cfg: true, parse: parseBool },
  '--ollama': { key: 'ollamaEnabled', cfg: true, parse: (v) => normAdapterState(v, 'auto') },
  '--ollama-url': { key: 'ollamaUrl', cfg: true, parse: (v) => v },
  '--ollama-unload': { key: 'ollamaUnload', cfg: true, parse: parseBool },
  '--on-release': { key: 'onRelease', cfg: true, parse: (v) => (v === 'off' ? null : v) },
  '--config': { parse: (v) => v },
  '--name': { parse: (v) => v },
  '--pid': { parse: Number },
  '--timeout': { parse: parseDurationMs },
  '--harness': { parse: (v) => v },
};
const BOOL_FLAGS = new Set(['--json', '--unload', '--apply']);
const INIT_HARNESSES = new Set(['all', 'claude', 'codex', 'antigravity']);
const HOOK_HARNESSES = new Set(['auto', 'claude', 'codex', 'antigravity']);

const POLICY_REQ_FLAGS = ['--mode', '--pool', '--when-used-ge', '--when-free-lt', '--min-free-ram', '--need'];
const COMMON_FLAGS = ['--config', '--gpu', '--state-dir'];
const CFG_FLAGS = Object.entries(OPT_SPECS).filter(([, s]) => s.cfg).map(([f]) => f);

const ALLOWED_FLAGS = {
  status: new Set([...COMMON_FLAGS, ...POLICY_REQ_FLAGS, '--json']),
  queue: new Set([...COMMON_FLAGS, '--json']),
  wait: new Set([...COMMON_FLAGS, ...POLICY_REQ_FLAGS, '--poll', '--timeout', '--json']),
  acquire: new Set([...COMMON_FLAGS, ...POLICY_REQ_FLAGS, '--warmup', '--poll', '--name', '--pid', '--timeout']),
  release: new Set(['--config', '--state-dir', '--pid', '--unload']),
  free: new Set([...COMMON_FLAGS, '--json']),
  run: new Set([...COMMON_FLAGS, ...POLICY_REQ_FLAGS, '--warmup', '--poll', '--name', '--timeout', '--unload']),
  doctor: new Set([...COMMON_FLAGS, '--apply', '--json']),
  init: new Set(['--harness']),
  hook: new Set(['--config', '--harness']),
  'config:show': new Set(['--config', '--json']),
  'config:set': new Set(['--config', '--json', ...CFG_FLAGS]),
  'config:reset': new Set(['--config', '--json']),
  'config:path': new Set(['--config']),
};

function parseFlags(args, { stopAtPositional = false } = {}) {
  const flags = {};
  const positional = [];
  for (let i = 0; i < args.length; i++) {
    const tok = args[i];
    if (tok.startsWith('-') && tok.length > 1 && !tok.startsWith('--')) {
      throw new Error(`Unknown option "${tok}". Use double-dash flags (e.g. "--${tok.slice(1)}"). Run "gpu-guard --help".`);
    }
    if (!tok.startsWith('--')) {
      if (stopAtPositional) { positional.push(...args.slice(i)); break; }
      positional.push(tok);
      continue;
    }
    const eq = tok.indexOf('=');
    const key = eq === -1 ? tok : tok.slice(0, eq);
    const isBool = BOOL_FLAGS.has(key);
    if (!(key in OPT_SPECS) && !isBool) throw new Error(`Unknown option "${key}". Run "gpu-guard --help".`);
    if (eq !== -1) {
      const val = tok.slice(eq + 1);
      flags[key] = isBool ? parseBool(val) : val;
    } else if (!isBool) {
      if (i + 1 >= args.length) throw new Error(`Missing value for ${key}`);
      flags[key] = args[++i];
    } else {
      flags[key] = true;
    }
  }
  for (const [flag, val] of Object.entries(flags)) {
    const spec = OPT_SPECS[flag];
    if (spec) spec.parse(val);
  }
  return { flags, positional };
}

function validateCommandFlags(cmd, sub, flags, positional, hasSep) {
  const key = cmd === 'config' ? `config:${sub}` : cmd;
  const allowed = ALLOWED_FLAGS[key];
  if (cmd === 'config' && !allowed) {
    throw new Error(`Unknown config subcommand "${sub}" (use show, set, reset, or path)`);
  }
  if (!allowed) return;
  if (cmd === 'config' && positional.length > 1) {
    throw new Error(`Unexpected argument "${positional[1]}" for "gpu-guard config ${sub}"`);
  }
  if (cmd === 'run' && hasSep && positional.length > 0) {
    throw new Error(`Unexpected argument "${positional[0]}" before "--"`);
  }
  if (cmd !== 'config' && cmd !== 'run' && positional.length > 0) {
    throw new Error(`Unexpected argument "${positional[0]}" for "gpu-guard ${cmd}"`);
  }
  for (const flag of Object.keys(flags)) {
    if (allowed.has(flag)) continue;
    if (key === 'config:set' && flag === '--need') {
      throw new Error('Option "--need" is not valid with "gpu-guard config set" (use "--default-need" instead)');
    }
    const label = cmd === 'config' ? `gpu-guard config ${sub}` : `gpu-guard ${cmd}`;
    throw new Error(`Option "${flag}" is not valid with "${label}"`);
  }
}

function mapFlags(flags, kind) {
  const out = {};
  for (const [flag, spec] of Object.entries(OPT_SPECS)) {
    if (spec[kind] && flags[flag] !== undefined) out[spec.key] = spec.parse(flags[flag]);
  }
  if (kind === 'req' && !out.mode && (out.engageUsedAtBytes != null || out.minFreeBytes != null)) out.mode = 'threshold';
  return out;
}

const formatTriggers = (c) => {
  const parts = [];
  if (c.engageUsedAtBytes !== null) parts.push(`used >= ${formatBytes(c.engageUsedAtBytes)}`);
  if (c.minFreeBytes !== null) parts.push(`free < ${formatBytes(c.minFreeBytes)}`);
  return parts.length ? parts.join(' OR ') : 'off';
};

function printStatus(st, cfg) {
  const e = st.effective;
  console.log(`Status:  ${st.busy ? 'GUARDED (busy)' : 'READY'}  [mode=${st.mode}, pool=${e.pool}, backend=${e.backend}]`);
  console.log(`GPU:     ${e.gpuName}`);
  const pending = e.pendingReservedBytes > 0 ? ` (+${formatBytes(e.pendingReservedBytes)} reserved)` : '';
  console.log(`Memory:  used ${formatBytes(e.measuredUsedBytes)}${pending} / total ${formatBytes(e.totalBytes)} (free ${formatBytes(e.effectiveFreeBytes)})`);
  if (e.pool !== 'unified') console.log(`RAM:     free ${formatBytes(e.ramFreeBytes)} / total ${formatBytes(e.ramTotalBytes)}${cfg.minFreeRamBytes ? ` (floor ${formatBytes(cfg.minFreeRamBytes)})` : ''}`);
  const trig = formatTriggers(cfg);
  if (trig !== 'off') console.log(`Trigger: ${trig}`);
  else if (st.mode === 'threshold') console.log('Trigger: none (set --when-free-lt or --when-used-ge, or switch to --mode exclusive)');
  if (st.leases.length) console.log(`Leases:  ${st.leases.map((l) => `${l.name}(pid=${l.pid}${l.needBytes ? `,need=${formatBytes(l.needBytes)}` : ''})`).join(', ')}`);
  if (st.queue.length) console.log(`Queue:   ${st.queue.length} waiting`);
  if (st.reasons.length) { console.log('Reasons:'); for (const r of st.reasons) console.log(`  - ${r.kind}: ${r.message || JSON.stringify(r)}`); }
  if (st.info.length) { console.log('Info:'); for (const item of st.info) console.log(`  - ${item.kind}: ${JSON.stringify(item)}`); }
  for (const err of st.errors || []) console.log(`Warning: ${err}`);
}

function printInit(harness) {
  if (!INIT_HARNESSES.has(harness)) throw new Error(`Invalid --harness "${harness}" (use all, claude, codex, or antigravity)`);
  const hookCmd = `node ${JSON.stringify(BIN_PATH)} hook`;
  const hookJson = (matcher, h) => JSON.stringify({ hooks: { PreToolUse: [{ matcher, hooks: [{ type: 'command', command: `${hookCmd} --harness ${h}`, timeout: 15 }] }] } }, null, 2);
  const blocks = [];
  if (harness === 'all' || harness === 'claude') blocks.push(`# Claude Code (~/.claude/settings.json)\n${hookJson('Bash|PowerShell', 'claude')}`);
  if (harness === 'all' || harness === 'codex') blocks.push(`# Codex (~/.codex/hooks.json)\n${hookJson('Bash|Shell|PowerShell', 'codex')}`);
  if (harness === 'all' || harness === 'antigravity') {
    blocks.push('# AGENTS.md / CLAUDE.md / GEMINI.md (3-line rule)\n- Check GPU availability with `gpu-guard status` before local ML, inference, or render jobs.\n- Wrap GPU workloads with `gpu-guard run --name <job> [--need <size>] -- <command>`.\n- Configure per-machine thresholds once via `gpu-guard doctor --apply` or `gpu-guard config set --when-free-lt <size>`.');
  }
  console.log(blocks.join('\n\n'));
}

async function readStdin() {
  if (process.stdin.isTTY) return '';
  let data = '';
  for await (const chunk of process.stdin) data += chunk;
  return data;
}

async function handleHook(args) {
  try {
    const { flags, positional } = parseFlags(args);
    validateCommandFlags('hook', '', flags, positional, false);
    const harness = flags['--harness'] || 'auto';
    if (!HOOK_HARNESSES.has(harness)) throw new Error(`Invalid --harness "${harness}"`);
    const raw = await readStdin();
    if (!raw.trim()) return 0;
    const payload = JSON.parse(raw);
    const { config } = loadConfig({ configPath: flags['--config'] });
    const cmd = String(payload?.tool_input?.command || payload?.tool_input?.CommandLine || payload?.input?.command || '').trim();
    // Hot path: return immediately (~0ms probe cost) for non-GPU commands
    if (!matchesHookCommand(cmd, config)) return 0;

    const result = evaluateAgentHook(payload, await inspectStatus({ config }), config);
    if (result.decision === 'allow') return 0;
    if (harness === 'claude' || (harness === 'auto' && payload.hook_event_name === 'PreToolUse' && payload.tool_name)) {
      console.log(JSON.stringify({ hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: 'deny', permissionDecisionReason: result.reason } }));
      return 0;
    }
    console.error(result.reason);
    return 2;
  } catch (err) {
    console.error(`[gpu-guard] hook fail-open (${err.message})`);
    return 0;
  }
}

async function runCli(argv = process.argv.slice(2)) {
  const sep = argv.indexOf('--');
  const own = sep === -1 ? argv : argv.slice(0, sep);
  const passthrough = sep === -1 ? [] : argv.slice(sep + 1);
  const cmd = own[0];
  if (!cmd || cmd === '-h' || cmd === '--help' || cmd === 'help') { console.log(HELP); return 0; }
  if (cmd === '-v' || cmd === '--version') { console.log(PKG.version); return 0; }
  if (cmd === 'hook') return handleHook(own.slice(1));

  const { flags, positional } = parseFlags(own.slice(1), { stopAtPositional: cmd === 'run' && sep === -1 });
  validateCommandFlags(cmd, positional[0] || 'show', flags, positional, sep !== -1);
  const jsonOut = Boolean(flags['--json']);

  if (cmd === 'init') { printInit(flags['--harness'] || 'all'); return 0; }

  // Allow `config path` and `config reset` to succeed even when the existing config file is malformed
  if (cmd === 'config') {
    const sub = positional[0] || 'show';
    const targetPath = flags['--config'] ? path.resolve(flags['--config']) : defaultConfigPath();
    if (sub === 'path') { console.log(targetPath); return 0; }
    if (sub === 'reset') {
      const saved = saveConfig(DEFAULT_CONFIG, { configPath: targetPath });
      console.log(jsonOut ? JSON.stringify(saved, null, 2) : `Reset config to defaults at ${saved.configPath}`);
      return 0;
    }
  }

  const { config, configPath } = loadConfig({ configPath: flags['--config'] });
  if (flags['--gpu'] !== undefined) config.gpuIndex = OPT_SPECS['--gpu'].parse(flags['--gpu']);
  if (flags['--state-dir'] !== undefined) config.stateDir = flags['--state-dir'] === 'off' ? undefined : flags['--state-dir'];

  const request = mapFlags(flags, 'req');
  const timeoutMs = flags['--timeout'] !== undefined ? parseDurationMs(flags['--timeout']) : null;

  if (cmd === 'status') {
    const st = await inspectStatus({ config, request });
    if (jsonOut) console.log(JSON.stringify(st, null, 2));
    else printStatus(st, { ...config, ...request });
    return st.busy ? 10 : 0;
  }

  if (cmd === 'queue') {
    const st = await inspectStatus({ config });
    const out = { mode: config.mode, leases: st.leases, waiting: st.queue, memory: st.effective };
    if (jsonOut) console.log(JSON.stringify(out, null, 2));
    else {
      console.log(`Active leases (${out.leases.length}):`);
      for (const l of out.leases) console.log(`  - ${l.name} (pid=${l.pid}${l.childPid ? `, child=${l.childPid}` : ''}, mode=${l.mode}${l.needBytes ? `, need=${formatBytes(l.needBytes)}` : ''})`);
      console.log(`Waiting queue (${out.waiting.length}):`);
      for (const q of out.waiting) console.log(`  #${q.position} ${q.name} (pid=${q.targetPid || q.pid}${q.needBytes ? `, need=${formatBytes(q.needBytes)}` : ''})`);
      console.log(`Memory: free ${formatBytes(out.memory.effectiveFreeBytes)} / ${formatBytes(out.memory.totalBytes)} (${out.memory.pool})`);
    }
    return 0;
  }

  if (cmd === 'wait') {
    try {
      const st = await waitUntilReady({ config, request, timeoutMs, onWait: (s) => console.error(`[gpu-guard] waiting: ${s.reasons.map((r) => r.message || r.kind).join('; ')}`) });
      if (jsonOut) console.log(JSON.stringify(st, null, 2));
      else printStatus(st, { ...config, ...request });
      return 0;
    } catch (err) {
      if (err.code === 'GPU_GUARD_TIMEOUT') {
        console.error(jsonOut ? JSON.stringify({ error: err.message, status: err.status }) : `[gpu-guard] ${err.message}`);
        return 11;
      }
      throw err;
    }
  }

  if (cmd === 'acquire') {
    const name = flags['--name'];
    const pid = Number(flags['--pid']);
    if (!name || !Number.isInteger(pid) || pid <= 0) throw new Error('acquire requires --name <job> and --pid <positive-int>');
    try {
      const res = await acquireLease({ config, name, pid, request, timeoutMs, onWait: ({ position, gate }) => console.error(`[gpu-guard] queued "${name}" (#${position}): ${gate.reasons.map((r) => r.message || r.kind).join('; ') || 'waiting'}`) });
      console.log(JSON.stringify({ acquired: true, reentrant: res.reentrant, lease: res.lease }));
      return 0;
    } catch (err) {
      if (err.code === 'GPU_GUARD_TIMEOUT') { console.error(JSON.stringify({ error: err.message })); return 11; }
      throw err;
    }
  }

  if (cmd === 'release') {
    const pid = Number(flags['--pid']);
    if (!Number.isInteger(pid) || pid <= 0) throw new Error('release requires --pid <positive-int>');
    const store = new StateStore(defaultStateDir(config));
    const count = store.releaseLeasesByPid(pid);
    const remaining = store.listLeases({ readonly: true }).length;
    const forceUnload = Boolean(flags['--unload']);
    const shouldUnload = remaining === 0 && (forceUnload || count > 0);
    const unloadActions = shouldUnload ? await unloadAdapters(config, { force: forceUnload }) : [];
    const out = { released: count > 0, count, remainingLeases: remaining, unloadActions };
    if (forceUnload && remaining > 0) out.unloadSkipped = `${remaining} other active lease(s) still running`;
    console.log(JSON.stringify(out));
    return 0;
  }

  if (cmd === 'free') {
    const actions = await unloadAdapters(config, { force: true });
    const st = await inspectStatus({ config });
    if (jsonOut) console.log(JSON.stringify({ actions, memory: st.effective }, null, 2));
    else {
      console.log(actions.length ? `Unloaded: ${actions.map((a) => `${a.adapter}${a.model ? `(${a.model})` : ''}=${a.unloaded ? 'ok' : 'fail'}`).join(', ')}` : 'No reachable ComfyUI/Ollama servers to unload.');
      console.log(`Memory: free ${formatBytes(st.effective.measuredFreeBytes)} / ${formatBytes(st.effective.totalBytes)}`);
    }
    return 0;
  }

  if (cmd === 'run') {
    const command = passthrough.length ? passthrough : positional;
    if (!command.length) throw new Error('run requires a command after -- (e.g. gpu-guard run --name train -- python train.py)');
    try {
      const { exitCode } = await runGuarded({
        config, name: flags['--name'] || path.basename(command[0]), command, request, timeoutMs,
        unload: Boolean(flags['--unload']), onStatus: (m) => console.error(`[gpu-guard] ${m}`),
      });
      return exitCode;
    } catch (err) {
      if (err.code === 'GPU_GUARD_TIMEOUT') { console.error(`[gpu-guard] ${err.message}`); return 11; }
      throw err;
    }
  }

  if (cmd === 'config') {
    const sub = positional[0] || 'show';
    if (sub === 'show') {
      if (jsonOut) console.log(JSON.stringify({ configPath, config }, null, 2));
      else {
        console.log(`Config:   ${configPath}`);
        console.log(`Mode:     ${config.mode}  (pool=${config.pool}, gpu=${config.gpuIndex})`);
        console.log(`Triggers: ${formatTriggers(config)}`);
        console.log(`Safety:   min-free-ram=${config.minFreeRamBytes === null ? 'off' : formatBytes(config.minFreeRamBytes)} | warmup=${formatDuration(config.warmupMs)} | poll=${formatDuration(config.pollMs)}`);
        console.log(`Adapters: comfyui=${config.adapters.comfyui.enabled}(unload=${config.adapters.comfyui.unloadOnRelease}) | ollama=${config.adapters.ollama.enabled}(unload=${config.adapters.ollama.unloadOnRelease})`);
        if (config.onRelease) console.log(`Hook:     onRelease=${config.onRelease}`);
      }
      return 0;
    }
    if (sub === 'set') {
      // Load raw file without env overrides so transient env vars never persist to disk
      const disk = loadConfig({ configPath, applyEnv: false }).config;
      const saved = saveConfig(applyConfigPatch(disk, mapFlags(flags, 'cfg')), { configPath });
      if (jsonOut) console.log(JSON.stringify(saved, null, 2));
      else console.log(`Saved config to ${saved.configPath}\nMode:     ${saved.config.mode} (pool=${saved.config.pool})\nTriggers: ${formatTriggers(saved.config)}`);
      return 0;
    }
    throw new Error(`Unknown config subcommand "${sub}" (use show, set, reset, or path)`);
  }

  if (cmd === 'doctor') {
    const st = await inspectStatus({ config });
    const rec = recommendPreset(st.snapshot);
    let applied = null;
    if (flags['--apply']) {
      if (!rec.applicable || !rec.settings) {
        throw new Error(`Refusing to apply preset (${rec.profile}): ${rec.reason}`);
      }
      const disk = loadConfig({ configPath, applyEnv: false }).config;
      applied = saveConfig(applyConfigPatch(disk, rec.settings), { configPath });
    }
    const report = {
      configPath,
      detected: {
        gpuName: st.snapshot.gpuName, backend: st.snapshot.backend, pool: st.snapshot.pool,
        total: formatBytes(st.snapshot.memory.totalBytes), used: formatBytes(st.snapshot.memory.usedBytes),
        free: formatBytes(st.snapshot.memory.freeBytes), ramFree: formatBytes(st.snapshot.ram.freeBytes), ramTotal: formatBytes(st.snapshot.ram.totalBytes),
      },
      adapters: st.adapters, recommendation: rec, applied: Boolean(applied), errors: st.errors,
    };
    if (jsonOut) console.log(JSON.stringify(report, null, 2));
    else {
      console.log(`Hardware: ${report.detected.gpuName} (${report.detected.pool}, backend=${report.detected.backend})`);
      console.log(`Memory:   ${report.detected.used} used / ${report.detected.total} total (${report.detected.free} free)`);
      if (report.detected.pool !== 'unified') console.log(`Sys RAM:  ${report.detected.ramFree} free / ${report.detected.ramTotal} total`);
      console.log(`Profile:  ${rec.profile} — ${rec.reason}\nApply:    ${rec.command}`);
      if (rec.alternative) console.log(`Or:       ${rec.alternative}`);
      if (applied) console.log(`Applied recommendation to ${applied.configPath}`);
      for (const err of st.errors || []) console.log(`Warning:  ${err}`);
    }
    return 0;
  }

  throw new Error(`Unknown command "${cmd}". Run "gpu-guard --help" for usage.`);
}

runCli()
  .then((code) => process.exit(code))
  .catch((err) => { console.error(`[gpu-guard] error: ${err.message}`); process.exit(2); });
