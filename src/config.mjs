import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { GiB, formatBytes, parseBytes, parseDurationMs } from './units.mjs';

export const MODES = new Set(['exclusive', 'threshold', 'budget']);
export const POOLS = new Set(['auto', 'dedicated', 'unified']);
export const ADAPTER_STATES = new Set(['auto', 'on', 'off']);
const BYTE_KEYS = ['engageUsedAtBytes', 'minFreeBytes', 'minFreeRamBytes', 'defaultNeedBytes', 'unmanagedVramBytes'];

export const DEFAULT_CONFIG = Object.freeze({
  version: 1,
  mode: 'exclusive',
  pool: 'auto',
  gpuIndex: 0,
  engageUsedAtBytes: null,
  minFreeBytes: null,
  minFreeRamBytes: 4 * GiB,
  defaultNeedBytes: null,
  warmupMs: 10_000,
  pollMs: 2_000,
  unmanagedVramBytes: 2 * GiB,
  ignoreProcesses: ['dwm.exe', 'csrss.exe', 'explorer.exe', 'windowserver', 'xorg', 'xwayland', 'gnome-shell', 'kwin_wayland'],
  ignoreCmdPatterns: ['--type=gpu-process'],
  adapters: {
    comfyui: { enabled: 'auto', urls: ['http://127.0.0.1:8188'], unloadOnRelease: false, blockOnQueue: true },
    ollama: { enabled: 'auto', url: 'http://127.0.0.1:11434', unloadOnRelease: false },
  },
  onRelease: null,
  hookCommands: [
    '^(?:comfy|comfyui)(?:\\.exe)?\\s+(?:launch|run|main\\.py)\\b',
    '^ollama(?:\\.exe)?\\s+(?:run|create)\\b',
    '^(?:(?:torchrun|deepspeed)(?:\\.exe)?|accelerate(?:\\.exe)?\\s+launch|vllm(?:\\.exe)?\\s+serve)\\b',
    '^(?:whisper-cli|whisper-server)(?:\\.exe)?\\b',
  ],
});

export function defaultConfigPath(env = process.env, platform = process.platform) {
  if (env.GPU_GUARD_CONFIG) return path.resolve(env.GPU_GUARD_CONFIG);
  const base = platform === 'win32'
    ? (env.APPDATA || path.join(os.homedir(), 'AppData', 'Roaming'))
    : (env.XDG_CONFIG_HOME || path.join(os.homedir(), '.config'));
  return path.join(base, 'gpu-guard', 'config.json');
}

export function defaultStateDir(config = {}, env = process.env, platform = process.platform) {
  if (env.GPU_GUARD_STATE_DIR) return path.resolve(env.GPU_GUARD_STATE_DIR);
  if (config.stateDir) return path.resolve(config.stateDir);
  if (platform === 'win32') return path.join(env.LOCALAPPDATA || os.tmpdir(), 'gpu-guard');
  if (env.XDG_RUNTIME_DIR) return path.join(env.XDG_RUNTIME_DIR, 'gpu-guard');
  const uid = typeof process.getuid === 'function' ? process.getuid() : 'user';
  return path.join(os.tmpdir(), `gpu-guard-${uid}`);
}

const checkEnum = (val, set, label) => {
  if (!set.has(val)) throw new Error(`Invalid ${label} "${val}" (use ${[...set].join(', ')})`);
  return val;
};

export const normAdapterState = (val, fb) =>
  val === undefined ? fb : val === true ? 'on' : val === false ? 'off' : checkEnum(String(val).toLowerCase(), ADAPTER_STATES, 'adapter state');

export function normalizeConfig(raw = {}) {
  const cfg = structuredClone(DEFAULT_CONFIG);
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return cfg;

  if (raw.mode !== undefined) cfg.mode = checkEnum(raw.mode, MODES, 'mode');
  if (raw.pool !== undefined) cfg.pool = checkEnum(raw.pool, POOLS, 'pool');
  if (raw.gpuIndex !== undefined) {
    const idx = Number(raw.gpuIndex);
    if (!Number.isInteger(idx) || idx < 0) throw new Error(`Invalid gpuIndex "${raw.gpuIndex}"`);
    cfg.gpuIndex = idx;
  }
  if (raw.stateDir) cfg.stateDir = String(raw.stateDir);
  for (const k of BYTE_KEYS) if (raw[k] !== undefined) cfg[k] = parseBytes(raw[k], { allowNull: true });
  if (cfg.engageUsedAtBytes === 0) throw new Error('engageUsedAtBytes (--when-used-ge) must be > 0 or off');
  if (raw.warmupMs !== undefined) cfg.warmupMs = parseDurationMs(raw.warmupMs, { defaultUnit: 'ms' });
  if (raw.pollMs !== undefined) cfg.pollMs = Math.max(200, parseDurationMs(raw.pollMs, { defaultUnit: 'ms' }));
  if (Array.isArray(raw.ignoreProcesses)) cfg.ignoreProcesses = raw.ignoreProcesses.map((s) => String(s).toLowerCase());
  if (Array.isArray(raw.ignoreCmdPatterns)) cfg.ignoreCmdPatterns = raw.ignoreCmdPatterns.map(String);
  if (Array.isArray(raw.hookCommands)) cfg.hookCommands = raw.hookCommands.map(String);
  if (raw.onRelease !== undefined) cfg.onRelease = raw.onRelease ? String(raw.onRelease) : null;

  const c = raw.adapters?.comfyui;
  if (c && typeof c === 'object') {
    cfg.adapters.comfyui.enabled = normAdapterState(c.enabled, cfg.adapters.comfyui.enabled);
    if (Array.isArray(c.urls)) cfg.adapters.comfyui.urls = c.urls.map(String);
    if (typeof c.unloadOnRelease === 'boolean') cfg.adapters.comfyui.unloadOnRelease = c.unloadOnRelease;
    if (typeof c.blockOnQueue === 'boolean') cfg.adapters.comfyui.blockOnQueue = c.blockOnQueue;
  }
  const o = raw.adapters?.ollama;
  if (o && typeof o === 'object') {
    cfg.adapters.ollama.enabled = normAdapterState(o.enabled, cfg.adapters.ollama.enabled);
    if (o.url) cfg.adapters.ollama.url = String(o.url);
    if (typeof o.unloadOnRelease === 'boolean') cfg.adapters.ollama.unloadOnRelease = o.unloadOnRelease;
  }
  return cfg;
}

export function loadConfig({ configPath, env = process.env, platform = process.platform, applyEnv = true } = {}) {
  const file = configPath ? path.resolve(configPath) : defaultConfigPath(env, platform);
  let parsed = {};
  try {
    parsed = JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (err) {
    if (err.code !== 'ENOENT') throw new Error(`Failed to read config at ${file}: ${err.message}`);
  }
  const config = normalizeConfig(parsed);
  if (applyEnv) {
    if (env.GPU_GUARD_MODE) config.mode = checkEnum(env.GPU_GUARD_MODE, MODES, 'mode');
    if (env.GPU_GUARD_POOL) config.pool = checkEnum(env.GPU_GUARD_POOL, POOLS, 'pool');
    if (env.GPU_GUARD_MIN_FREE) config.minFreeBytes = parseBytes(env.GPU_GUARD_MIN_FREE, { allowNull: true });
    if (env.GPU_GUARD_ENGAGE_USED) {
      config.engageUsedAtBytes = parseBytes(env.GPU_GUARD_ENGAGE_USED, { allowNull: true });
      if (config.engageUsedAtBytes === 0) throw new Error('GPU_GUARD_ENGAGE_USED must be > 0 or off');
    }
    if (env.GPU_GUARD_MIN_RAM) config.minFreeRamBytes = parseBytes(env.GPU_GUARD_MIN_RAM, { allowNull: true });
  }
  return { config, configPath: file };
}

export function saveConfig(config, { configPath, env = process.env, platform = process.platform } = {}) {
  const file = configPath ? path.resolve(configPath) : defaultConfigPath(env, platform);
  const normalized = normalizeConfig(config);
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  const tmp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(normalized, null, 2) + '\n', { encoding: 'utf8', mode: 0o600 });
  fs.renameSync(tmp, file);
  return { config: normalized, configPath: file };
}

export function applyConfigPatch(current, patch) {
  const next = structuredClone(current);
  const hasLimitPatch = patch.engageUsedAtBytes !== undefined || patch.minFreeBytes !== undefined;
  for (const k of ['pool', 'gpuIndex', ...BYTE_KEYS, 'warmupMs', 'pollMs', 'onRelease', 'stateDir']) {
    if (patch[k] !== undefined) next[k] = patch[k];
  }
  if (patch.mode !== undefined) {
    next.mode = patch.mode;
  } else if (hasLimitPatch) {
    const hasActiveLimit = next.engageUsedAtBytes !== null || next.minFreeBytes !== null;
    if (next.mode === 'exclusive' && hasActiveLimit) next.mode = 'threshold';
    else if (next.mode === 'threshold' && !hasActiveLimit) next.mode = 'exclusive';
  }

  const c = next.adapters.comfyui;
  if (patch.comfyuiUrls !== undefined) c.urls = patch.comfyuiUrls;
  if (patch.comfyuiEnabled !== undefined) c.enabled = patch.comfyuiEnabled;
  if (patch.comfyuiUnload !== undefined) c.unloadOnRelease = patch.comfyuiUnload;
  if (patch.comfyuiBlockOnQueue !== undefined) c.blockOnQueue = patch.comfyuiBlockOnQueue;
  const o = next.adapters.ollama;
  if (patch.ollamaUrl !== undefined) o.url = patch.ollamaUrl;
  if (patch.ollamaEnabled !== undefined) o.enabled = patch.ollamaEnabled;
  if (patch.ollamaUnload !== undefined) o.unloadOnRelease = patch.ollamaUnload;
  return normalizeConfig(next);
}

export function recommendPreset(snapshot) {
  const totalGiB = (snapshot.memory.totalBytes || 0) / GiB;
  const totalLabel = formatBytes(snapshot.memory.totalBytes);

  if (snapshot.backend === 'ram-fallback') {
    return {
      profile: 'fallback-unverified',
      applicable: false,
      reason: 'No GPU probe succeeded; configure thresholds manually once GPU tooling is available.',
      settings: null,
      command: 'gpu-guard config set --when-free-lt 8GB',
    };
  }
  if (snapshot.pool === 'unified') {
    const high = totalGiB >= 60;
    const minFreeGiB = Math.round(Math.max(high ? 16 : 6, totalGiB * (high ? 0.2 : 0.25)));
    return {
      profile: high ? 'high-capacity-unified' : 'standard-unified',
      applicable: true,
      reason: `Unified memory (${totalLabel}); guard based on free system headroom instead of 1-at-a-time locking.`,
      settings: { mode: 'threshold', pool: 'auto', minFreeBytes: minFreeGiB * GiB },
      command: `gpu-guard config set --when-free-lt ${minFreeGiB}GB`,
    };
  }
  if (totalGiB >= 23) {
    const minFreeGiB = Math.round(Math.max(8, totalGiB * 0.3));
    const usedGiB = Math.round(totalGiB * 0.5);
    return {
      profile: 'high-vram-dedicated',
      applicable: true,
      reason: `High-VRAM dedicated GPU (${totalLabel}); allow concurrent light jobs until headroom drops.`,
      settings: { mode: 'threshold', pool: 'auto', minFreeBytes: minFreeGiB * GiB },
      command: `gpu-guard config set --when-free-lt ${minFreeGiB}GB`,
      alternative: `gpu-guard config set --when-used-ge ${usedGiB}GB`,
    };
  }
  const ramGiB = (snapshot.ram?.totalBytes || 0) / GiB;
  const ramFloorGiB = ramGiB > 0 ? Math.max(2, Math.min(4, Math.floor(ramGiB * 0.15))) : 4;
  return {
    profile: 'standard-dedicated',
    applicable: true,
    reason: `Dedicated GPU (${totalLabel}); exclusive 1-at-a-time prevents OOM on heavy models.`,
    settings: { mode: 'exclusive', pool: 'auto', minFreeRamBytes: ramFloorGiB * GiB },
    command: `gpu-guard config set --mode exclusive --min-free-ram ${ramFloorGiB}GB`,
    alternative: totalGiB >= 12 ? `gpu-guard config set --when-free-lt ${Math.max(4, Math.round(totalGiB * 0.35))}GB` : null,
  };
}
