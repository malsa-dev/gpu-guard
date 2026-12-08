import fs from 'node:fs';
import os from 'node:os';
import { execTrusted } from './exec.mjs';
import { MiB } from './units.mjs';

const UNIFIED_VRAM_CEILING = 512 * MiB;
const WIN_EPOCH_TICKS = 621355968000000000n;

function compareHexLuid(a, b) {
  try {
    const diff = BigInt(`0x${a}`) - BigInt(`0x${b}`);
    return diff < 0n ? -1 : diff > 0n ? 1 : 0;
  } catch {
    return String(a).localeCompare(String(b));
  }
}

const defaultDeps = () => ({
  platform: process.platform,
  arch: process.arch,
  env: process.env,
  exec: (name, args, timeout) => execTrusted(name, args, timeout, { platform: process.platform, env: process.env }),
  readFile: (p) => fs.readFileSync(p, 'utf8'),
  readdir: (p) => fs.readdirSync(p),
  freemem: () => os.freemem(),
  totalmem: () => os.totalmem(),
});

const memObj = (totalBytes, usedBytes, freeBytes = Math.max(0, totalBytes - usedBytes)) => ({
  totalBytes,
  usedBytes: Math.max(0, usedBytes),
  freeBytes: Math.min(totalBytes, Math.max(0, freeBytes)),
});

function parseLocaleNumber(raw) {
  const s = String(raw ?? '').trim().replace(',', '.');
  if (!/^\d+(?:\.\d+)?$/.test(s)) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

export function parseProcMeminfo(text) {
  const map = {};
  for (const line of String(text || '').split(/\r?\n/)) {
    const m = line.match(/^(\w+):\s+(\d+)\s*kB/i);
    if (m) map[m[1]] = Number(m[2]) * 1024;
  }
  if (!map.MemTotal) return null;
  const free = map.MemAvailable ?? ((map.MemFree || 0) + (map.Buffers || 0) + (map.Cached || 0));
  return memObj(map.MemTotal, map.MemTotal - free, free);
}

export function parseVmStat(text, totalBytes) {
  const pageSize = Number(String(text || '').match(/page size of (\d+) bytes/i)?.[1]) || 16384;
  const pages = (k) => Number(String(text || '').match(new RegExp(`^${k}:\\s+(\\d+)\\.?`, 'mi'))?.[1]) || 0;
  const free = (pages('Pages free') + pages('Pages inactive') + pages('Pages speculative') + pages('Pages purgeable')) * pageSize;
  return memObj(totalBytes, totalBytes - free, free);
}

export async function probeRam(deps = defaultDeps()) {
  if (deps.platform === 'linux') {
    try {
      const parsed = parseProcMeminfo(deps.readFile('/proc/meminfo'));
      if (parsed) return parsed;
    } catch {}
  }
  if (deps.platform === 'darwin') {
    const [memOut, vmOut] = await Promise.all([deps.exec('sysctl', ['-n', 'hw.memsize'], 3000), deps.exec('vm_stat', [], 3000)]);
    const total = Number(String(memOut || '').trim()) || deps.totalmem();
    if (vmOut && total > 0) return parseVmStat(vmOut, total);
  }
  const total = deps.totalmem();
  const free = deps.freemem();
  return memObj(total, total - free, free);
}

export function parseCsvLine(line) {
  const out = [];
  let cur = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (quoted && line[i + 1] === '"') { cur += '"'; i++; }
      else quoted = !quoted;
    } else if (ch === ',' && !quoted) { out.push(cur); cur = ''; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

export function parseNvidiaSmi(gpuCsv, appsCsv = '') {
  const numMiB = (v) => { const n = parseLocaleNumber(v); return n === null ? null : Math.round(n * MiB); };
  const gpus = String(gpuCsv || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean).map((l, i) => {
    const p = l.split(',').map((s) => s.trim());
    if (p.length < 5) return null;
    const [totalBytes, usedBytes, freeBytes] = [numMiB(p[2]), numMiB(p[3]), numMiB(p[4])];
    return { index: Number(p[0]) || i, name: p[1], unified: totalBytes === null || freeBytes === null, totalBytes, usedBytes, freeBytes, uuid: p[5] || null };
  }).filter(Boolean);
  if (!gpus.length) return null;

  let hasUnknownAppMem = false;
  const processes = String(appsCsv || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean).map((l) => {
    const rawParts = l.split(',');
    if (rawParts.length < 3) return null;
    const pid = Number(rawParts[0].trim());
    if (!Number.isInteger(pid) || pid <= 0) return null;
    let gpuUuid = null;
    let memIdx = rawParts.length - 1;
    const lastTrim = rawParts[rawParts.length - 1].trim();
    if (rawParts.length >= 4 && (/^(?:GPU|MIG)-/i.test(lastTrim) || (numMiB(lastTrim) === null && !/^\[?n\/a\]?$/i.test(lastTrim)))) {
      gpuUuid = lastTrim;
      memIdx = rawParts.length - 2;
    }
    const vramBytes = numMiB(rawParts[memIdx].trim());
    if (vramBytes === null) hasUnknownAppMem = true;
    const cmd = rawParts.slice(1, memIdx).join(',').trim();
    if (!cmd) return null;
    return { pid, name: cmd.split(/[\\/]/).pop().toLowerCase(), cmd, vramBytes: vramBytes || 0, gpuUuid };
  }).filter(Boolean);
  return { gpus, processes, hasUnknownAppMem };
}

export function parseWindowsDirectX(regText) {
  const byKey = new Map();
  let key = null;
  for (const raw of String(regText || '').split(/\r?\n/)) {
    const line = raw.trim();
    if (line.startsWith('HKEY_')) {
      key = /\\DirectX\\\{[^}]+\}$/i.test(line) ? line : null;
      if (key && !byKey.has(key)) byKey.set(key, {});
      continue;
    }
    if (!key || !line) continue;
    const desc = line.match(/^Description\s+REG_SZ\s+(.+)$/i);
    if (desc) { byKey.get(key).name = desc[1].trim(); continue; }
    const luid = line.match(/^AdapterLuid\s+REG_QWORD\s+(0x[0-9a-f]+|\d+)$/i);
    if (luid) { byKey.get(key).luid = BigInt(luid[1]).toString(16); continue; }
    const vram = line.match(/^DedicatedVideoMemory\s+REG_QWORD\s+(0x[0-9a-f]+|\d+)$/i);
    if (vram) byKey.get(key).totalBytes = Number(BigInt(vram[1]));
  }
  return [...byKey.values()]
    .filter((e) => e.luid && (e.totalBytes > 0 || !/basic render|basic display|virtual|remote/i.test(e.name || '')))
    .map((e) => ({ luid: e.luid, name: e.name || 'Windows GPU', totalBytes: e.totalBytes || 0 }));
}

function luidFromParts(hiHex, loHex) {
  return ((BigInt(`0x${hiHex}`) << 32n) | BigInt(`0x${loHex}`)).toString(16);
}

export function parseWindowsTypeperf(csvText) {
  const rows = String(csvText || '').split(/\r?\n/).map((l) => l.trim()).filter((l) => l.startsWith('"')).map(parseCsvLine).filter((r) => r.length > 1);
  if (rows.length < 2) return null;
  const adapters = new Map();
  const procByLuid = new Map();
  const procAll = new Map();

  for (let i = 1; i < rows[0].length; i++) {
    const val = parseLocaleNumber(rows[1][i]);
    if (val === null) continue;
    const am = rows[0][i].match(/GPU Adapter Memory\(luid_0x([0-9a-f]+)_0x([0-9a-f]+)_phys_(\d+)\)\\(Dedicated|Shared) Usage/i);
    if (am) {
      const luid = luidFromParts(am[1], am[2]);
      const rec = adapters.get(luid) || { luid, dedicatedBytes: 0, sharedBytes: 0 };
      const field = am[4].toLowerCase() === 'dedicated' ? 'dedicatedBytes' : 'sharedBytes';
      rec[field] += Math.round(val);
      adapters.set(luid, rec);
      continue;
    }
    const pm = rows[0][i].match(/GPU Process Memory\(pid_(\d+)_luid_0x([0-9a-f]+)_0x([0-9a-f]+)_phys_(\d+)\)\\Dedicated Usage/i);
    if (pm) {
      const pid = Number(pm[1]);
      const luid = luidFromParts(pm[2], pm[3]);
      const bytes = Math.round(val);
      procAll.set(pid, (procAll.get(pid) || 0) + bytes);
      if (!procByLuid.has(luid)) procByLuid.set(luid, new Map());
      const lm = procByLuid.get(luid);
      lm.set(pid, (lm.get(pid) || 0) + bytes);
    }
  }
  return { adapters, procByLuid, procAll };
}

export function parseRocmSmiJson(text) {
  try {
    const gpus = Object.entries(JSON.parse(text)).map(([key, c], index) => {
      const totalBytes = Number(c?.['VRAM Total Memory (B)'] ?? c?.vram_total ?? 0);
      const usedBytes = Number(c?.['VRAM Total Used Memory (B)'] ?? c?.vram_used ?? 0);
      return totalBytes > 0 ? { index, name: c['Card series'] || key, ...memObj(totalBytes, usedBytes), unified: totalBytes <= UNIFIED_VRAM_CEILING } : null;
    }).filter(Boolean);
    return gpus.length ? gpus : null;
  } catch {
    return null;
  }
}

function probeLinuxSysfs(deps, gpuIndex) {
  let cards;
  try { cards = deps.readdir('/sys/class/drm').filter((n) => /^card\d+$/.test(n)).sort(); } catch { return null; }
  const gpus = [];
  for (const card of cards) {
    try {
      const base = `/sys/class/drm/${card}/device`;
      const total = Number(deps.readFile(`${base}/mem_info_vram_total`).trim());
      const used = Number(deps.readFile(`${base}/mem_info_vram_used`).trim());
      if (total > 0) gpus.push({ index: gpus.length, name: `Linux AMDGPU ${card}`, ...memObj(total, used), unified: total <= UNIFIED_VRAM_CEILING });
    } catch {}
  }
  return gpus[gpuIndex] || gpus[0] || null;
}

async function enrichWindowsProcesses(procMap, deps) {
  const processes = [...procMap.entries()]
    .filter(([, b]) => b > 0)
    .map(([pid, vramBytes]) => ({ pid, name: 'unknown', cmd: '', vramBytes }))
    .sort((a, b) => b.vramBytes - a.vramBytes);
  const heavyPids = processes.filter((p) => p.vramBytes >= 256 * MiB).slice(0, 12).map((p) => p.pid);
  if (!heavyPids.length) return processes;
  const filter = heavyPids.map((id) => `ProcessId=${id}`).join(' OR ');
  const cmdJson = await deps.exec(
    'powershell.exe',
    ['-NoProfile', '-Command', `Get-CimInstance Win32_Process -Filter "${filter}" | Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress`],
    3500,
  );
  try {
    const items = [].concat(JSON.parse(cmdJson || '[]')).filter(Boolean);
    const byPid = new Map(items.map((x) => [Number(x.ProcessId), { name: String(x.Name || 'unknown').toLowerCase(), cmd: String(x.CommandLine || '') }]));
    for (const p of processes) {
      const info = byPid.get(p.pid);
      if (info) { p.name = info.name; p.cmd = info.cmd; }
    }
  } catch {}
  return processes;
}

const buildSnapshot = ({ backend, requestedPool, detectedPool, gpuName, gpuIndex, memory, ram, processes = [], errors = [] }) => {
  const pool = requestedPool === 'auto' ? detectedPool : requestedPool;
  return { backend, pool, gpuName, gpuIndex, memory: pool === 'unified' ? ram : memory, ram, processes, errors };
};

export function parseProcStatInfo(statText) {
  const s = String(statText || '');
  const end = s.lastIndexOf(')');
  if (end === -1) return null;
  const fields = s.slice(end + 2).trim().split(/\s+/);
  const ppid = Number(fields[1]);
  if (!Number.isInteger(ppid) || ppid < 0) return null;
  const rawStart = fields[19];
  const start = rawStart && /^\d+$/.test(rawStart) ? BigInt(rawStart) : null;
  return { ppid, start, startMs: null };
}

export function parseProcStatPpid(statText) {
  return parseProcStatInfo(statText)?.ppid ?? null;
}

function parsePsElapsedSec(raw) {
  const m = String(raw || '').trim().match(/^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$/);
  if (!m) return null;
  const days = Number(m[1] || 0);
  const hours = Number(m[2] || 0);
  const mins = Number(m[3]);
  const secs = Number(m[4]);
  return days * 86400 + hours * 3600 + mins * 60 + secs;
}

export function parseProcessTable(text, { nowMs = Date.now() } = {}) {
  const map = new Map();
  const nowSec = Math.floor(nowMs / 1000);
  for (const raw of String(text || '').split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const m = line.match(/^(\d+)[\s,]+(\d+)(?:[\s,]+([^\s,]*))?$/);
    if (!m) continue;
    const pid = Number(m[1]);
    const ppid = Number(m[2]);
    if (!Number.isInteger(pid) || pid <= 0 || !Number.isInteger(ppid) || ppid < 0) continue;
    const third = m[3] || '';
    let start = null;
    let startMs = null;
    let coarse = false;
    if (/^\d+$/.test(third)) {
      const ticks = BigInt(third);
      start = ticks;
      if (ticks >= WIN_EPOCH_TICKS) startMs = Number((ticks - WIN_EPOCH_TICKS) / 10000n);
    } else if (third) {
      const elapsedSec = parsePsElapsedSec(third);
      if (elapsedSec !== null) {
        start = BigInt(nowSec - elapsedSec);
        startMs = (nowSec - elapsedSec) * 1000;
        coarse = true;
      }
    }
    map.set(pid, { ppid, start, startMs, coarse });
  }
  return map;
}

export function parsePidParentPairs(text) {
  const table = parseProcessTable(text);
  const map = new Map();
  for (const [pid, info] of table.entries()) map.set(pid, info.ppid);
  return map;
}

export async function probeProcessParents(customDeps = {}) {
  const deps = { ...defaultDeps(), ...customDeps };
  if (deps.platform === 'linux') {
    const map = new Map();
    let entries;
    try { entries = deps.readdir('/proc'); } catch { return map; }
    for (const entry of entries) {
      if (!/^\d+$/.test(entry)) continue;
      try {
        const info = parseProcStatInfo(deps.readFile(`/proc/${entry}/stat`));
        if (info) map.set(Number(entry), info);
      } catch {}
    }
    return map;
  }
  if (deps.platform === 'win32') {
    const out = await deps.exec(
      'powershell.exe',
      ['-NoProfile', '-Command', 'Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId,CreationDate | ForEach-Object { $c=$_.CreationDate; "$($_.ProcessId),$($_.ParentProcessId),$(if($c){$c.ToUniversalTime().Ticks}else{\'\'})" }'],
      8000,
    );
    return parseProcessTable(out);
  }
  if (deps.platform === 'darwin') {
    const out = await deps.exec('ps', ['-eo', 'pid=,ppid=,etime='], 3000);
    return parseProcessTable(out);
  }
  return new Map();
}

export async function probeSystem(options = {}, customDeps = {}) {
  const deps = { ...defaultDeps(), ...customDeps };
  const gpuIndex = options.gpuIndex ?? 0;
  const requestedPool = options.pool || 'auto';

  if (deps.env.GPU_GUARD_MOCK_SNAPSHOT) {
    const raw = deps.env.GPU_GUARD_MOCK_SNAPSHOT.startsWith('@')
      ? deps.readFile(deps.env.GPU_GUARD_MOCK_SNAPSHOT.slice(1))
      : deps.env.GPU_GUARD_MOCK_SNAPSHOT;
    const mock = JSON.parse(raw);
    const ram = mock.ram || memObj(32 * 1024 * MiB, 16 * 1024 * MiB);
    const pool = requestedPool === 'auto' ? (mock.pool || 'dedicated') : requestedPool;
    return {
      backend: mock.backend || 'mock',
      pool,
      gpuName: mock.gpuName || 'Mock GPU',
      gpuIndex: mock.gpuIndex ?? gpuIndex,
      memory: mock.memory || ram,
      ram,
      processes: mock.processes || [],
      parentPids: mock.parentPids || null,
      errors: mock.errors || [],
    };
  }

  const ram = await probeRam(deps);
  const errors = [];

  if (deps.platform === 'linux' || deps.platform === 'win32') {
    const [gpuCsv, appsCsv] = await Promise.all([
      deps.exec('nvidia-smi', ['--query-gpu=index,name,memory.total,memory.used,memory.free,uuid', '--format=csv,noheader,nounits'], 4000),
      deps.exec('nvidia-smi', ['--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid', '--format=csv,noheader,nounits'], 4000),
    ]);
    const nv = parseNvidiaSmi(gpuCsv, appsCsv);
    if (nv) {
      const found = nv.gpus.find((g) => g.index === gpuIndex);
      const gpu = found || nv.gpus[0];
      if (!found) errors.push(`Requested GPU index ${gpuIndex} not found (detected ${nv.gpus.length}); using GPU ${gpu.index}.`);
      let processes = nv.processes.filter((p) => !gpu.uuid || !p.gpuUuid || p.gpuUuid === gpu.uuid);
      if (deps.platform === 'win32' && nv.hasUnknownAppMem) {
        const tp = parseWindowsTypeperf(await deps.exec('typeperf', ['\\GPU Process Memory(*)\\Dedicated Usage', '-sc', '1'], 8000));
        if (tp?.procAll?.size) {
          let pdhMap = tp.procAll;
          if (nv.gpus.length > 1 && gpu.uuid && nv.processes.some((p) => p.gpuUuid)) {
            const thisGpuPids = new Set(nv.processes.filter((p) => !p.gpuUuid || p.gpuUuid === gpu.uuid).map((p) => p.pid));
            const otherGpuPids = new Set(nv.processes.filter((p) => p.gpuUuid && p.gpuUuid !== gpu.uuid).map((p) => p.pid));
            const thisOnly = new Set([...thisGpuPids].filter((pid) => !otherGpuPids.has(pid)));
            const otherOnly = new Set([...otherGpuPids].filter((pid) => !thisGpuPids.has(pid)));
            const sharedPids = new Set([...thisGpuPids].filter((pid) => otherGpuPids.has(pid)));
            const luidEntries = [...(tp.procByLuid?.entries() || [])];
            const matchingThis = thisOnly.size
              ? luidEntries.filter(([, m]) => [...thisOnly].some((pid) => (m.get(pid) || 0) > 0))
              : [];
            const nonOther = luidEntries.filter(([, m]) => ![...otherOnly].some((pid) => (m.get(pid) || 0) > 0));
            const chosenLuids = matchingThis.length === 1
              ? matchingThis
              : (nonOther.length > 0 && nonOther.length < luidEntries.length ? nonOther : null);
            if (chosenLuids) {
              const scoped = new Map();
              const multiLuid = chosenLuids.length > 1;
              for (const [, m] of chosenLuids) {
                for (const [pid, bytes] of m.entries()) {
                  if (otherOnly.has(pid) || bytes <= 0) continue;
                  if (multiLuid && sharedPids.has(pid)) {
                    scoped.set(pid, scoped.has(pid) ? Math.min(scoped.get(pid), bytes) : bytes);
                  } else {
                    scoped.set(pid, (scoped.get(pid) || 0) + bytes);
                  }
                }
              }
              pdhMap = scoped;
            } else {
              // Exclude compute processes exclusive to other GPUs while preserving multi-GPU & graphics-only processes;
              // cap multi-GPU shared PIDs conservatively to their minimum per-LUID footprint when LUID cannot be disambiguated.
              const scoped = new Map();
              for (const [pid, totalBytes] of tp.procAll.entries()) {
                if (otherOnly.has(pid) || totalBytes <= 0) continue;
                if (sharedPids.has(pid) && luidEntries.length > 1) {
                  const perLuid = luidEntries.map(([, m]) => m.get(pid) || 0).filter((b) => b > 0);
                  scoped.set(pid, perLuid.length ? Math.min(...perLuid) : totalBytes);
                } else {
                  scoped.set(pid, totalBytes);
                }
              }
              pdhMap = scoped;
            }
          }
          processes = await enrichWindowsProcesses(pdhMap, deps);
        }
      }
      return buildSnapshot({
        backend: gpu.unified ? 'nvidia-smi-unified' : 'nvidia-smi',
        requestedPool,
        detectedPool: gpu.unified ? 'unified' : 'dedicated',
        gpuName: gpu.name,
        gpuIndex: gpu.index,
        memory: memObj(gpu.totalBytes ?? ram.totalBytes, gpu.usedBytes ?? 0, gpu.freeBytes ?? undefined),
        ram,
        processes,
        errors,
      });
    }
  }

  if (deps.platform === 'linux') {
    const drm = probeLinuxSysfs(deps, gpuIndex);
    if (drm) {
      if (drm.index !== gpuIndex) errors.push(`Requested GPU index ${gpuIndex} not found; using GPU ${drm.index}.`);
      return buildSnapshot({ backend: 'linux-drm-sysfs', requestedPool, detectedPool: drm.unified ? 'unified' : 'dedicated', gpuName: drm.name, gpuIndex: drm.index, memory: drm, ram, errors });
    }
    const rocm = parseRocmSmiJson(await deps.exec('rocm-smi', ['--showmeminfo', 'vram', '--json'], 4000));
    if (rocm) {
      const gpu = rocm[gpuIndex] || rocm[0];
      if (!rocm[gpuIndex]) errors.push(`Requested GPU index ${gpuIndex} not found (detected ${rocm.length}); using GPU ${gpu.index}.`);
      return buildSnapshot({ backend: 'rocm-smi', requestedPool, detectedPool: gpu.unified ? 'unified' : 'dedicated', gpuName: gpu.name, gpuIndex: gpu.index, memory: gpu, ram, errors });
    }
  }

  if (deps.platform === 'darwin') {
    const brand = String((await deps.exec('sysctl', ['-n', 'machdep.cpu.brand_string'], 2000)) || '').trim();
    const isApple = deps.arch === 'arm64' || /apple/i.test(brand);
    return buildSnapshot({ backend: isApple ? 'macos-unified' : 'macos-vmstat', requestedPool, detectedPool: 'unified', gpuName: brand || 'Apple GPU', gpuIndex: 0, memory: ram, ram, errors });
  }

  if (deps.platform === 'win32') {
    const [dxOut, tpOut] = await Promise.all([
      deps.exec('reg', ['query', 'HKLM\\SOFTWARE\\Microsoft\\DirectX', '/s'], 4000),
      deps.exec('typeperf', ['\\GPU Adapter Memory(*)\\Dedicated Usage', '\\GPU Process Memory(*)\\Dedicated Usage', '-sc', '1'], 12000),
    ]);
    const dxAdapters = parseWindowsDirectX(dxOut);
    const tp = parseWindowsTypeperf(tpOut);
    const liveLuids = tp ? new Set(tp.adapters.keys()) : null;

    // Pair DirectX registry metadata with live PDH adapters strictly by 64-bit AdapterLuid
    const paired = [];
    const seenLuids = new Set();
    for (const dx of dxAdapters) {
      if (liveLuids && liveLuids.size > 0 && !liveLuids.has(dx.luid)) continue; // Ignore stale/removed cards
      seenLuids.add(dx.luid);
      const pdh = tp?.adapters.get(dx.luid);
      paired.push({ luid: dx.luid, name: dx.name, totalBytes: dx.totalBytes, usedBytes: pdh?.dedicatedBytes || 0 });
    }
    if (tp) {
      for (const [luid, pdh] of tp.adapters.entries()) {
        if (seenLuids.has(luid) || (pdh.dedicatedBytes === 0 && paired.length > 0)) continue;
        paired.push({ luid, name: `Windows GPU (${luid})`, totalBytes: pdh.dedicatedBytes, usedBytes: pdh.dedicatedBytes });
      }
    }
    paired.sort((a, b) => b.totalBytes - a.totalBytes || compareHexLuid(a.luid, b.luid));

    if (paired.length) {
      const selectedIdx = gpuIndex < paired.length ? gpuIndex : 0;
      const selected = paired[selectedIdx];
      if (gpuIndex >= paired.length) errors.push(`Requested GPU index ${gpuIndex} not found (detected ${paired.length}); using GPU ${selectedIdx}.`);
      if (!tp || tp.adapters.size === 0) errors.push('Windows GPU PDH counters returned 0 adapters; usage may be incomplete.');
      if (dxAdapters.length === 0) errors.push('Windows DirectX registry metadata unavailable; total VRAM could not be determined.');
      const isUnified = selected.totalBytes <= UNIFIED_VRAM_CEILING;
      const procMap = tp?.procByLuid?.size ? (tp.procByLuid.get(selected.luid) || new Map()) : (tp?.procAll || new Map());
      const processes = await enrichWindowsProcesses(procMap, deps);
      return buildSnapshot({
        backend: isUnified ? 'windows-unified' : 'windows-pdh',
        requestedPool,
        detectedPool: isUnified ? 'unified' : 'dedicated',
        gpuName: selected.name,
        gpuIndex: selectedIdx,
        memory: memObj(Math.max(selected.totalBytes, selected.usedBytes), selected.usedBytes),
        ram,
        processes,
        errors,
      });
    }
  }

  errors.push('No GPU probe succeeded; falling back to system RAM.');
  return buildSnapshot({ backend: 'ram-fallback', requestedPool, detectedPool: 'unified', gpuName: 'System Memory (no GPU detected)', gpuIndex: 0, memory: ram, ram, errors });
}
