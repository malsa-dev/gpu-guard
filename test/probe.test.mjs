import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  GiB,
  MiB,
  execTrusted,
  parseNvidiaSmi,
  parsePidParentPairs,
  parseProcMeminfo,
  parseProcStatInfo,
  parseProcStatPpid,
  parseProcessTable,
  parseRocmSmiJson,
  parseVmStat,
  parseWindowsDirectX,
  parseWindowsTypeperf,
  probeProcessParents,
  probeSystem,
  resolveTrustedBinary,
  resolveWindowsRunTarget,
} from '../src/index.mjs';

test('resolveTrustedBinary never resolves Windows tools from CWD', () => {
  const env = { SystemRoot: 'C:\\Windows', ProgramFiles: 'C:\\Program Files' };
  const exists = (p) => p === 'C:\\Windows\\System32\\reg.exe' || p === 'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe';
  assert.equal(resolveTrustedBinary('reg', { platform: 'win32', env, exists }), 'C:\\Windows\\System32\\reg.exe');
  assert.equal(resolveTrustedBinary('nvidia-smi', { platform: 'win32', env, exists }), 'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe');
  assert.equal(resolveTrustedBinary('typeperf', { platform: 'win32', env, exists }), null);
  assert.equal(resolveTrustedBinary('unknown-tool', { platform: 'win32', env, exists }), null);
});

test('resolveWindowsRunTarget searches only absolute PATH dirs, handles dotted names like python3.12, and blocks batch shims', () => {
  const files = new Set([
    'C:\\Python312\\python3.12.exe',
    'C:\\Windows\\System32\\cmd.exe',
    'C:\\nodejs\\npm.cmd',
    // Keep bare normalized forms so removing path.win32.isAbsolute(d) would falsely hit `.` or `sub`!
    'local.exe',
    'sub\\rel.exe',
    '.\\local.exe',
    '.\\inj.cmd',
  ]);
  const env = { PATH: '.;sub;C:\\Python312;"C:\\Windows\\System32";C:\\nodejs', PATHEXT: '.COM;.EXE;.BAT;.CMD' };
  const checkFile = (p) => files.has(p);

  assert.deepEqual(resolveWindowsRunTarget('python3.12', { env, checkFile }), { kind: 'ok', path: 'C:\\Python312\\python3.12.exe' });
  assert.deepEqual(resolveWindowsRunTarget('cmd.exe', { env, checkFile }), { kind: 'ok', path: 'C:\\Windows\\System32\\cmd.exe' });
  assert.equal(resolveWindowsRunTarget('npm', { env, checkFile }).kind, 'blocked-batch');
  assert.equal(resolveWindowsRunTarget('inj.cmd ', { env, checkFile }).kind, 'blocked-batch');
  assert.equal(resolveWindowsRunTarget('inj.bat.', { env, checkFile }).kind, 'blocked-batch');
  assert.equal(resolveWindowsRunTarget('.\\inj', { env, checkFile }).kind, 'blocked-batch');
  assert.equal(resolveWindowsRunTarget('local.exe', { env, checkFile }).kind, 'not-found'); // relative `.` in PATH ignored
  assert.equal(resolveWindowsRunTarget('rel.exe', { env, checkFile }).kind, 'not-found'); // relative `sub` in PATH ignored
  assert.deepEqual(resolveWindowsRunTarget('.\\local.exe', { env, checkFile }), { kind: 'ok', path: '.\\local.exe' });
});

test('probeProcessParents parses timestamps across Linux /proc/<pid>/stat, Windows Win32_Process, and macOS ps tables', async () => {
  const linuxStat = '777 (python3 (worker)) S 101 101 101 0 -1 4194304 100 0 0 0 10 2 0 0 20 0 1 0 987654 12345 100';
  assert.equal(parseProcStatPpid(linuxStat), 101);
  assert.deepEqual(parseProcStatInfo(linuxStat), { ppid: 101, start: 987654n, startMs: null });
  assert.equal(parseProcStatPpid('corrupt'), null);

  const pairs = parsePidParentPairs('101,100\r\n777 101\n888,777\nbad line\n');
  assert.equal(pairs.get(101), 100);
  assert.equal(pairs.get(777), 101);
  assert.equal(pairs.get(888), 777);

  const winTable = parseProcessTable('1520,900,639322933848194100\r\n1548,1520,639321837554843010\r\n4,0,\r\n');
  assert.equal(winTable.get(1520).ppid, 900);
  assert.equal(winTable.get(1520).start, 639322933848194100n);
  assert.ok(winTable.get(1520).startMs > winTable.get(1548).startMs);
  assert.equal(winTable.get(4).start, null);

  const linuxMap = await probeProcessParents({
    platform: 'linux',
    readdir: () => ['1', '101', '777', 'self'],
    readFile: (p) => {
      if (p === '/proc/101/stat') return '101 (sh) S 100 100 100 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 5000';
      if (p === '/proc/777/stat') return '777 (python) S 101 101 101 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 5010';
      return '1 (init) S 0 0 0 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 1';
    },
  });
  assert.equal(linuxMap.get(101).ppid, 100);
  assert.equal(linuxMap.get(777).ppid, 101);
  assert.equal(linuxMap.get(777).start, 5010n);

  let winArgs = null;
  const winMap = await probeProcessParents({
    platform: 'win32',
    exec: async (cmd, args) => { winArgs = args; return cmd === 'powershell.exe' ? '101,100,639322933800000000\r\n777,101,639322933850000000\r\n' : null; },
  });
  assert.equal(winMap.get(777).ppid, 101);
  assert.equal(winMap.get(777).start, 639322933850000000n);
  assert.match(String(winArgs?.join(' ') || ''), /CreationDate[\s\S]*Ticks/);

  let macArgs = null;
  const macMap = await probeProcessParents({
    platform: 'darwin',
    exec: async (cmd, args) => { macArgs = args; return cmd === 'ps' ? '  101   100   01:00\n  777   101   00:10\n  999   101 2-03:04:05\n' : null; },
  });
  assert.equal(macMap.get(777).ppid, 101);
  assert.equal(macMap.get(777).coarse, true);
  assert.ok(macMap.get(777).start > macMap.get(101).start);
  assert.ok(macMap.get(999).start < macMap.get(101).start);
  assert.ok((macArgs || []).some((a) => a.includes('etime=')));
});

test('R6-3 real Windows regression: live probeProcessParents returns CreationDate timestamps for current process', { skip: process.platform !== 'win32' }, async () => {
  const table = await probeProcessParents();
  const self = table.get(process.pid);
  assert.ok(self, 'Current process must appear in live Windows process table');
  assert.equal(typeof self.start, 'bigint', 'Windows probe must populate CreationDate ticks');
  assert.ok(Number.isFinite(self.startMs) && self.startMs > 0);
});

test('parseProcMeminfo and parseVmStat compute available memory accurately', () => {
  const withAvail = parseProcMeminfo('MemTotal: 131072000 kB\nMemFree: 10000000 kB\nMemAvailable: 98304000 kB\n');
  assert.equal(withAvail.freeBytes, 98304000 * 1024);

  const vmOut = 'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100000.\nPages inactive: 200000.\nPages speculative: 50000.\nPages purgeable: 50000.\n';
  assert.equal(parseVmStat(vmOut, 64 * GiB).freeBytes, 400_000 * 16384);
});

test('parseNvidiaSmi handles dedicated RTX 5090, DGX Spark UMA [N/A], and WDDM [N/A] app memory', () => {
  const dedicated = parseNvidiaSmi('0, NVIDIA GeForce RTX 5090, 32607, 10240, 22367\n', '4242, /usr/bin/python3, 9800\n');
  assert.equal(dedicated.gpus[0].unified, false);
  assert.equal(dedicated.gpus[0].totalBytes, 32607 * MiB);
  assert.equal(dedicated.hasUnknownAppMem, false);

  const wddm = parseNvidiaSmi('0, NVIDIA GeForce RTX 4090, 24564, 8000, 16564\n', '4242, python.exe, [N/A]\n');
  assert.equal(wddm.hasUnknownAppMem, true);

  const spark = parseNvidiaSmi('0, NVIDIA GB10, [N/A], [N/A], [N/A]\n', '');
  assert.equal(spark.gpus[0].unified, true);
});

test('probeSystem promotes DGX Spark [N/A] NVIDIA GPU to unified Linux MemAvailable pool', async () => {
  const snap = await probeSystem({}, {
    platform: 'linux',
    env: {},
    readFile: (p) => (p === '/proc/meminfo' ? 'MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n' : ''),
    exec: async (cmd, args) => (cmd === 'nvidia-smi' && args[0].includes('query-gpu') ? '0, NVIDIA GB10, [N/A], [N/A], [N/A]\n' : ''),
    freemem: () => 0,
    totalmem: () => 0,
  });
  assert.equal(snap.backend, 'nvidia-smi-unified');
  assert.equal(snap.pool, 'unified');
  assert.equal(snap.memory.totalBytes, 128 * GiB);
  assert.equal(snap.memory.freeBytes, 100 * GiB);
});

test('Windows DirectX LUID pairs dGPU and iGPU strictly by 64-bit AdapterLuid and parses comma-decimal locales', async () => {
  const dxReg = [
    'HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\DirectX\\{STALE-REMOVED-CARD}',
    '    Description    REG_SZ    Old Removed 24GB GPU',
    '    AdapterLuid    REG_QWORD    0x99999',
    '    DedicatedVideoMemory    REG_QWORD    0x600000000',
    'HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\DirectX\\{DGPU-GUID}',
    '    Description    REG_SZ    AMD Radeon RX 9070 XT',
    '    AdapterLuid    REG_QWORD    0x15566',
    '    DedicatedVideoMemory    REG_QWORD    0x3f7df9000',
    'HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\DirectX\\{IGPU-GUID}',
    '    Description    REG_SZ    AMD Radeon Graphics',
    '    AdapterLuid    REG_QWORD    0x18ddf',
    '    DedicatedVideoMemory    REG_QWORD    0x20000000',
  ].join('\n');

  // Comma-decimal locale (e.g. de-DE): iGPU uses 300MB while idle 16GB dGPU uses 100MB.
  // LUID pairing MUST keep 100MB on dGPU (0x15566), never swap in iGPU's 300MB or stale 24GB card!
  const tpCsv = [
    '"(PDH-CSV 4.0)","\\\\H\\GPU Adapter Memory(luid_0x00000000_0x00015566_phys_0)\\Dedicated Usage","\\\\H\\GPU Adapter Memory(luid_0x00000000_0x00018DDF_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_37316_luid_0x00000000_0x00015566_phys_0)\\Dedicated Usage"',
    '"12/08/2026 07:00:00","104857600,000000","314572800,000000","104857600,000000"',
  ].join('\n');

  const parsedDx = parseWindowsDirectX(dxReg);
  assert.equal(parsedDx.length, 3);
  const parsedTp = parseWindowsTypeperf(tpCsv);
  assert.equal(parsedTp.adapters.get('15566').dedicatedBytes, 104857600);
  assert.equal(parsedTp.adapters.get('18ddf').dedicatedBytes, 314572800);

  const snap = await probeSystem({ gpuIndex: 0 }, {
    platform: 'win32',
    env: {},
    exec: async (cmd) => {
      if (cmd === 'nvidia-smi') return null;
      if (cmd === 'reg') return dxReg;
      if (cmd === 'typeperf') return tpCsv;
      return null;
    },
    freemem: () => 16 * GiB,
    totalmem: () => 32 * GiB,
  });
  assert.equal(snap.gpuName, 'AMD Radeon RX 9070 XT');
  assert.equal(snap.gpuIndex, 0);
  assert.equal(snap.memory.totalBytes, 0x3f7df9000);
  assert.equal(snap.memory.usedBytes, 104857600);
  assert.equal(snap.errors.length, 0);

  // Out-of-range --gpu 3 MUST normalize gpuIndex back to 0 (cannot bypass GPU 0 lease) and emit a warning
  const oob = await probeSystem({ gpuIndex: 3 }, {
    platform: 'win32',
    env: {},
    exec: async (cmd) => (cmd === 'reg' ? dxReg : cmd === 'typeperf' ? tpCsv : null),
    freemem: () => 16 * GiB,
    totalmem: () => 32 * GiB,
  });
  assert.equal(oob.gpuIndex, 0);
  assert.equal(oob.gpuName, 'AMD Radeon RX 9070 XT');
  assert.ok(oob.errors.some((e) => /GPU index 3 not found/i.test(e)));
});

test('P0-1 real Windows regression: execTrusted ignores planted reg.exe (node.exe clone) in CWD', { skip: process.platform !== 'win32' }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-trusted-'));
  const origCwd = process.cwd();
  const prevNoCwd = process.env.NoDefaultCurrentDirectoryInExePath;
  try {
    // Plant node.exe disguised as reg.exe in CWD and remove the env guard to verify absolute-path resolution itself
    fs.copyFileSync(process.execPath, path.join(dir, 'reg.exe'));
    delete process.env.NoDefaultCurrentDirectoryInExePath;
    process.chdir(dir);
    const verOut = await execTrusted('reg', ['--version'], 4000);
    assert.equal(verOut, null, `CWD reg.exe was hijacked and returned: ${verOut}`);
    const realOut = await execTrusted('reg', ['query', 'HKLM\\SOFTWARE\\Microsoft\\DirectX'], 4000);
    assert.ok(typeof realOut === 'string' && realOut.includes('DirectX'));
  } finally {
    if (prevNoCwd !== undefined) process.env.NoDefaultCurrentDirectoryInExePath = prevNoCwd;
    process.chdir(origCwd);
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('probeSystem reads Linux DRM sysfs, parses rocm-smi, detects Apple Silicon, and emits warning on ram-fallback', async () => {
  const sysfsSnap = await probeSystem({}, {
    platform: 'linux',
    env: {},
    exec: async () => null,
    readdir: () => ['card0', 'card1'],
    readFile: (p) => {
      if (p === '/proc/meminfo') return 'MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\n';
      // card0 has no VRAM sysfs (e.g. virtual/display-only); card1 is the first VRAM GPU -> must be gpuIndex 0 with 0 warnings!
      if (p === '/sys/class/drm/card1/device/mem_info_vram_total') return String(24 * GiB);
      if (p === '/sys/class/drm/card1/device/mem_info_vram_used') return String(6 * GiB);
      throw new Error('ENOENT');
    },
    freemem: () => 0,
    totalmem: () => 0,
  });
  assert.equal(sysfsSnap.backend, 'linux-drm-sysfs');
  assert.equal(sysfsSnap.gpuIndex, 0);
  assert.equal(sysfsSnap.memory.freeBytes, 18 * GiB);
  assert.equal(sysfsSnap.errors.length, 0);

  const rocm = parseRocmSmiJson(JSON.stringify({
    card0: { 'Card series': 'AMD RX 7900 XTX', 'VRAM Total Memory (B)': 24 * GiB, 'VRAM Total Used Memory (B)': 4 * GiB },
  }));
  assert.equal(rocm[0].freeBytes, 20 * GiB);

  const fallback = await probeSystem({}, {
    platform: 'linux',
    env: {},
    exec: async () => null,
    readdir: () => [],
    readFile: () => 'MemTotal: 33554432 kB\nMemAvailable: 16777216 kB\n',
    freemem: () => 16 * GiB,
    totalmem: () => 32 * GiB,
  });
  assert.equal(fallback.backend, 'ram-fallback');
  assert.ok(fallback.errors.length > 0);
});

test('R5-2 multi-GPU scoping: NVIDIA scopes processes by gpu_uuid and Windows PDH uses deterministic LUID order + LUID-scoped processes', async () => {
  const nvGpuCsv = [
    '0, NVIDIA RTX 5090, 32607, 21000, 11607, GPU-AAA',
    '1, NVIDIA RTX 5090, 32607, 500, 32107, GPU-BBB',
  ].join('\n');
  const nvAppsCsv = '4001, /usr/bin/python3, 20480, GPU-AAA\n4002, /usr/bin/python3, 256, GPU-BBB\n';
  const nvDeps = {
    platform: 'linux',
    env: {},
    readFile: () => 'MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\n',
    exec: async (cmd, args) => (cmd === 'nvidia-smi' ? (args[0].includes('query-gpu') ? nvGpuCsv : nvAppsCsv) : null),
    freemem: () => 0,
    totalmem: () => 0,
  };
  const g0 = await probeSystem({ gpuIndex: 0 }, nvDeps);
  const g1 = await probeSystem({ gpuIndex: 1 }, nvDeps);
  assert.deepEqual(g0.processes.map((p) => p.pid), [4001]);
  assert.deepEqual(g1.processes.map((p) => p.pid), [4002]);

  // Windows PDH: two identical 24GB GPUs; flipping usage between X (0x1000) and Y (0x2000) MUST NOT flip --gpu 0!
  const dualDx = [
    'HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\DirectX\\{CARD-Y}',
    '    Description    REG_SZ    Identical 24GB GPU',
    '    AdapterLuid    REG_QWORD    0x2000',
    '    DedicatedVideoMemory    REG_QWORD    0x600000000',
    'HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\DirectX\\{CARD-X}',
    '    Description    REG_SZ    Identical 24GB GPU',
    '    AdapterLuid    REG_QWORD    0x1000',
    '    DedicatedVideoMemory    REG_QWORD    0x600000000',
  ].join('\n');
  const tpYBusy = [
    '"(PDH-CSV 4.0)","\\\\H\\GPU Adapter Memory(luid_0x00000000_0x00001000_phys_0)\\Dedicated Usage","\\\\H\\GPU Adapter Memory(luid_0x00000000_0x00002000_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_5555_luid_0x00000000_0x00002000_phys_0)\\Dedicated Usage"',
    '"12/08/2026 07:00:00","104857600","10737418240","10737418240"',
  ].join('\n');
  const tpXBusy = [
    '"(PDH-CSV 4.0)","\\\\H\\GPU Adapter Memory(luid_0x00000000_0x00001000_phys_0)\\Dedicated Usage","\\\\H\\GPU Adapter Memory(luid_0x00000000_0x00002000_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_5555_luid_0x00000000_0x00001000_phys_0)\\Dedicated Usage"',
    '"12/08/2026 07:00:00","10737418240","104857600","10737418240"',
  ].join('\n');
  const makeWinDeps = (tp) => ({
    platform: 'win32',
    env: {},
    exec: async (cmd) => (cmd === 'reg' ? dualDx : cmd === 'typeperf' ? tp : null),
    freemem: () => 16 * GiB,
    totalmem: () => 32 * GiB,
  });
  const win0WhenYBusy = await probeSystem({ gpuIndex: 0 }, makeWinDeps(tpYBusy));
  const win0WhenXBusy = await probeSystem({ gpuIndex: 0 }, makeWinDeps(tpXBusy));
  // GPU 0 is deterministically LUID 0x1000: 100MB when Y is busy, 10GB when X is busy (never swapped!)
  assert.equal(win0WhenYBusy.memory.usedBytes, 104857600);
  assert.equal(win0WhenXBusy.memory.usedBytes, 10737418240);
  // Idle GPU 0 (0x1000) MUST NOT inherit GPU 1 (0x2000)'s process pid 5555!
  assert.deepEqual(win0WhenYBusy.processes, []);

  // R6-5 + P4-1: Windows multi-GPU NVIDIA WDDM excludes other-GPU compute pids while preserving graphics-only processes,
  // and parseNvidiaSmi handles commas inside executable paths.
  const commaApps = '4001, C:\\my,dir\\python.exe, [N/A], GPU-AAA\n4002, C:\\my,dir\\worker.exe, [N/A], GPU-BBB\n';
  const parsedComma = parseNvidiaSmi(nvGpuCsv, commaApps);
  assert.equal(parsedComma.processes.length, 2);
  assert.equal(parsedComma.processes[0].cmd, 'C:\\my,dir\\python.exe');
  assert.equal(parsedComma.processes[0].gpuUuid, 'GPU-AAA');

  const wddmTp = [
    '"(PDH-CSV 4.0)","\\\\H\\GPU Process Memory(pid_4001_luid_0x00000000_0x00001000_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_7001_luid_0x00000000_0x00002000_phys_0)\\Dedicated Usage"',
    '"12/08/2026 07:00:00","21474836480","6442450944"',
  ].join('\n');
  const wddmG1 = await probeSystem({ gpuIndex: 1 }, {
    platform: 'win32',
    env: {},
    exec: async (cmd, args) => {
      if (cmd === 'nvidia-smi') return args[0].includes('query-gpu') ? nvGpuCsv : commaApps;
      if (cmd === 'typeperf') return wddmTp;
      if (cmd === 'powershell.exe') return JSON.stringify([{ ProcessId: 7001, Name: 'blender.exe', CommandLine: 'blender.exe' }]);
      return null;
    },
    freemem: () => 16 * GiB,
    totalmem: () => 32 * GiB,
  });
  // GPU 0 compute pid 4001 excluded, graphics-only 6GB pid 7001 preserved!
  assert.deepEqual(wddmG1.processes.map((p) => p.pid), [7001]);

  // R7-6: multi-GPU process (pid 1111 on BOTH GPUs, 10GB each) + GPU 1-only pid 2222 (8GB) + GPU 0 graphics-only pid 3333 (6GB)
  const sharedApps = '1111, C:\\train.exe, [N/A], GPU-AAA\n1111, C:\\train.exe, [N/A], GPU-BBB\n2222, C:\\other.exe, [N/A], GPU-BBB\n';
  const sharedTp = [
    '"(PDH-CSV 4.0)","\\\\H\\GPU Process Memory(pid_1111_luid_0x00000000_0x0000AAAA_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_1111_luid_0x00000000_0x0000BBBB_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_2222_luid_0x00000000_0x0000BBBB_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_3333_luid_0x00000000_0x0000AAAA_phys_0)\\Dedicated Usage"',
    `"12/08/2026 07:00:00","${10 * GiB}","${10 * GiB}","${8 * GiB}","${6 * GiB}"`,
  ].join('\n');
  const makeSharedDeps = (apps, tp) => ({
    platform: 'win32',
    env: {},
    exec: async (cmd, args) => {
      if (cmd === 'nvidia-smi') return args[0].includes('query-gpu') ? nvGpuCsv : apps;
      if (cmd === 'typeperf') return tp;
      if (cmd === 'powershell.exe') return '[]';
      return null;
    },
    freemem: () => 16 * GiB,
    totalmem: () => 32 * GiB,
  });
  const sharedG0 = await probeSystem({ gpuIndex: 0 }, makeSharedDeps(sharedApps, sharedTp));
  assert.deepEqual(sharedG0.processes.map((p) => [p.pid, p.vramBytes]), [[1111, 10 * GiB], [3333, 6 * GiB]]);
  const sharedG1 = await probeSystem({ gpuIndex: 1 }, makeSharedDeps(sharedApps, sharedTp));
  assert.deepEqual(sharedG1.processes.map((p) => [p.pid, p.vramBytes]), [[1111, 10 * GiB], [2222, 8 * GiB]]);

  // Fallback when LUIDs cannot be disambiguated (only shared multi-GPU pid present): conservatively cap to min per-LUID footprint
  const onlySharedApps = '1111, C:\\train.exe, [N/A], GPU-AAA\n1111, C:\\train.exe, [N/A], GPU-BBB\n';
  const onlySharedTp = [
    '"(PDH-CSV 4.0)","\\\\H\\GPU Process Memory(pid_1111_luid_0x00000000_0x0000AAAA_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_1111_luid_0x00000000_0x0000BBBB_phys_0)\\Dedicated Usage"',
    `"12/08/2026 07:00:00","${10 * GiB}","${4 * GiB}"`,
  ].join('\n');
  const sharedFallback = await probeSystem({ gpuIndex: 0 }, makeSharedDeps(onlySharedApps, onlySharedTp));
  assert.deepEqual(sharedFallback.processes.map((p) => [p.pid, p.vramBytes]), [[1111, 4 * GiB]]);

  // R8-5: 3-GPU WDDM with shared pid across GPU 0 (2GB) & GPU 2 (18GB) + GPU 1-only pid 2222 (8GB) must not sum 2+18=20GB onto GPU 0
  const triGpuCsv = [
    '0, RTX A, 24564, 12288, 12276, GPU-AAA',
    '1, RTX B, 24564, 8500, 16064, GPU-BBB',
    '2, RTX C, 24564, 18500, 6064, GPU-CCC',
  ].join('\n');
  const triApps = '1111, C:\\train.exe, [N/A], GPU-AAA\n1111, C:\\train.exe, [N/A], GPU-CCC\n2222, C:\\other.exe, [N/A], GPU-BBB\n';
  const triTp = [
    '"(PDH-CSV 4.0)","\\\\H\\GPU Process Memory(pid_1111_luid_0x00000000_0x0000AAAA_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_1111_luid_0x00000000_0x0000CCCC_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_2222_luid_0x00000000_0x0000BBBB_phys_0)\\Dedicated Usage","\\\\H\\GPU Process Memory(pid_3333_luid_0x00000000_0x0000AAAA_phys_0)\\Dedicated Usage"',
    `"12/08/2026 07:00:00","${2 * GiB}","${18 * GiB}","${8 * GiB}","${10 * GiB}"`,
  ].join('\n');
  const triG0 = await probeSystem({ gpuIndex: 0 }, {
    platform: 'win32',
    env: {},
    exec: async (cmd, args) => {
      if (cmd === 'nvidia-smi') return args[0].includes('query-gpu') ? triGpuCsv : triApps;
      if (cmd === 'typeperf') return triTp;
      if (cmd === 'powershell.exe') return '[]';
      return null;
    },
    freemem: () => 16 * GiB,
    totalmem: () => 32 * GiB,
  });
  assert.deepEqual(triG0.processes.map((p) => [p.pid, p.vramBytes]), [[3333, 10 * GiB], [1111, 2 * GiB]]);
});
