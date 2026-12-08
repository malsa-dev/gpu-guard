import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  DEFAULT_CONFIG,
  GiB,
  StateStore,
  acquireLease,
  applyConfigPatch,
  collectDescendantPids,
  createSignalForwarder,
  evaluateAgentHook,
  evaluateGate,
  matchesHookCommand,
  runGuarded,
} from '../src/index.mjs';

function makeSnapshot({ pool = 'dedicated', gpuIndex = 0, totalGiB = 32, usedGiB = 2, ramTotalGiB = 64, ramFreeGiB = 32, processes = [] } = {}) {
  const totalBytes = totalGiB * GiB;
  const usedBytes = usedGiB * GiB;
  return {
    backend: pool === 'unified' ? 'nvidia-smi-unified' : 'nvidia-smi',
    pool,
    gpuName: pool === 'unified' ? 'NVIDIA GB10' : 'NVIDIA GeForce RTX 5090',
    gpuIndex,
    memory: { totalBytes, usedBytes, freeBytes: Math.max(0, totalBytes - usedBytes) },
    ram: { totalBytes: ramTotalGiB * GiB, freeBytes: ramFreeGiB * GiB, usedBytes: (ramTotalGiB - ramFreeGiB) * GiB },
    processes,
    errors: [],
  };
}

test('threshold mode engages on used >= X or free < Y and handles 128GB unified memory without double RAM floor', () => {
  const cfgUsed = applyConfigPatch(DEFAULT_CONFIG, { engageUsedAtBytes: 16 * GiB });
  assert.equal(evaluateGate({ config: cfgUsed, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 12 }) }).canAcquire, true);
  assert.equal(evaluateGate({ config: cfgUsed, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 16 }) }).reasons[0].kind, 'used-threshold');

  const cfgUnified = applyConfigPatch(DEFAULT_CONFIG, { pool: 'unified', minFreeBytes: 24 * GiB });
  assert.equal(evaluateGate({ config: cfgUnified, snapshot: makeSnapshot({ pool: 'unified', totalGiB: 128, usedGiB: 90, ramTotalGiB: 128, ramFreeGiB: 38 }) }).canAcquire, true);
  const blocked = evaluateGate({ config: cfgUnified, snapshot: makeSnapshot({ pool: 'unified', totalGiB: 128, usedGiB: 108, ramTotalGiB: 128, ramFreeGiB: 20 }) });
  assert.equal(blocked.canAcquire, false);
  assert.ok(!blocked.reasons.some((r) => r.kind === 'ram-floor'));
});

test('P0-4 regression: --need reservations persist for full lease lifetime after warmup AND never double-count once loaded', () => {
  const cfg = applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 10 * GiB, warmupMs: 10_000 });
  const leaseA = { id: 'a', name: 'bigA', pid: 2001, gpuIndex: 0, needBytes: 20 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', exclusive: false, warmupUntil: 15_000 };

  // Well AFTER warmup expired (t=60s), job A is still loading (measured=1GB).
  // A second 20GB job B MUST still be blocked (no 20GB+20GB overlap!).
  const afterWarmupStillLoading = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1 }),
    leases: [leaseA],
    request: { needBytes: 20 * GiB },
    now: 60_000,
  });
  assert.equal(afterWarmupStillLoading.effective.effectiveUsedBytes, 21 * GiB);
  assert.equal(afterWarmupStillLoading.effective.pendingReservedBytes, 20 * GiB);
  assert.equal(afterWarmupStillLoading.canAcquire, false);

  // Mixed A (10GB loaded, warmup expired) + B (10GB not yet loaded): total effective used MUST be 21GB (B's 10GB preserved!)
  const leaseA10 = { id: 'a', name: 'a', pid: 2001, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', exclusive: false, warmupUntil: 15_000 };
  const leaseB10 = { id: 'b', name: 'b', pid: 2002, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', exclusive: false, warmupUntil: 65_000 };
  const mixed = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 11 }), // 1GB desktop + 10GB loaded by A
    leases: [leaseA10, leaseB10],
    request: { needBytes: 8 * GiB },
    now: 60_000,
  });
  assert.equal(mixed.effective.effectiveUsedBytes, 21 * GiB);
  assert.equal(mixed.effective.pendingReservedBytes, 10 * GiB);
  assert.equal(mixed.canAcquire, false);

  // Once BOTH A and B actually load 10GB each (measured=21GB), pending drops to 0 (NO double-counting!)
  const fullyLoaded = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 21 }),
    leases: [leaseA10, leaseB10],
    now: 70_000,
  });
  assert.equal(fullyLoaded.effective.pendingReservedBytes, 0);
  assert.equal(fullyLoaded.effective.effectiveUsedBytes, 21 * GiB);
  assert.equal(fullyLoaded.effective.effectiveFreeBytes, 11 * GiB);
});

test('R4-1..R4-3, R7-1 & B1 regression: fail-safe 2-tier reservation model blocks all overcommits while preserving zero Tier-1 phantoms', () => {
  const cfg = applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 4 * GiB, warmupMs: 1_000 });
  const cfgBudget = applyConfigPatch(DEFAULT_CONFIG, { mode: 'budget', minFreeBytes: 4 * GiB });

  // B1: A (unbudgeted, baseline 1G) loads 15G -> measured 16G -> B (--need 10G) acquires with baseline 16G
  const leaseA = { id: 'a', name: 'A', pid: 3001, gpuIndex: 0, needBytes: null, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', exclusive: false, warmupUntil: 1_000 };
  const gateForB = evaluateGate({ config: cfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 16 }), leases: [leaseA], request: { needBytes: 10 * GiB }, now: 5_000 });
  assert.equal(gateForB.canAcquire, true);
  assert.equal(gateForB.baselineForNewLease, 16 * GiB);

  // B has not loaded yet (measured still 16G); C (--need 10G) MUST see 26G effective used (10G pending) and be BLOCKED
  const leaseB = {
    id: 'b', name: 'B', pid: 3002, gpuIndex: 0, needBytes: 10 * GiB,
    baselineUnmanagedBytes: gateForB.baselineForNewLease,
    mode: 'threshold', exclusive: false, warmupUntil: 15_000,
  };
  const gateForC = evaluateGate({ config: cfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 16 }), leases: [leaseA, leaseB], request: { needBytes: 10 * GiB }, now: 6_000 });
  assert.equal(gateForC.effective.effectiveUsedBytes, 26 * GiB);
  assert.equal(gateForC.effective.pendingReservedBytes, 10 * GiB);
  assert.equal(gateForC.canAcquire, false);

  // R4-1 (P0): A (unbudgeted, base 1G) loads 2G -> B (--need 10G, base 3G) enters -> A grows to 15G (measured 16G)
  // B's 10G reservation MUST NOT be erased in threshold, budget, OR unified pool -> C (--need 10G) BLOCKED!
  const r41Leases = [
    { id: 'a', pid: 1, gpuIndex: 0, needBytes: null, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 },
    { id: 'b', pid: 2, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 3 * GiB, mode: 'threshold', warmupUntil: 0 },
  ];
  const r41Thr = evaluateGate({ config: cfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 16 }), leases: r41Leases, request: { needBytes: 10 * GiB }, now: 1e6 });
  assert.equal(r41Thr.canAcquire, false);
  assert.equal(r41Thr.effective.pendingReservedBytes, 10 * GiB);
  assert.equal(r41Thr.effective.effectiveUsedBytes, 26 * GiB);
  const r41Bud = evaluateGate({ config: cfgBudget, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 16 }), leases: r41Leases, request: { needBytes: 10 * GiB }, now: 1e6 });
  assert.equal(r41Bud.canAcquire, false);
  const r41Uma = evaluateGate({ config: cfg, snapshot: makeSnapshot({ pool: 'unified', totalGiB: 32, usedGiB: 16, ramTotalGiB: 32, ramFreeGiB: 16 }), leases: r41Leases, request: { needBytes: 10 * GiB }, now: 1e6 });
  assert.equal(r41Uma.canAcquire, false);

  // R4-2 (P1): A (unbudgeted) alive while external app grew +5G -> B (--need 6G, base 21G) enters -> A exits (measured 6G)
  // Baseline MUST NOT be optimistically lowered to 1G -> pending stays 6G -> C (--need 21G) BLOCKED (no 33G OOM)!
  const r42Lease = { id: 'b', pid: 2, gpuIndex: 0, needBytes: 6 * GiB, baselineUnmanagedBytes: 21 * GiB, mode: 'threshold', warmupUntil: 0 };
  const r42Gate = evaluateGate({ config: cfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 6 }), leases: [r42Lease], request: { needBytes: 21 * GiB }, now: 1e6 });
  assert.equal(r42Gate.canAcquire, false);
  assert.equal(r42Gate.effective.pendingReservedBytes, 6 * GiB);

  // R4-3 (P1): Tier 1 descendant PID attribution + zero unmanagedProcVram PDH saturation phantom!
  // 1) Grandchild pid 777 holds 9G without parent map (fallback to aggregate): MUST yield pending=0 (never 8G phantom!)
  const r43NoTree = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 24, usedGiB: 10, processes: [{ pid: 777, name: 'python', vramBytes: 9 * GiB }] }),
    leases: [{ id: 'l', pid: 100, childPid: 101, gpuIndex: 0, needBytes: 9 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 }],
    request: { needBytes: 8 * GiB },
    now: 1e6,
  });
  assert.equal(r43NoTree.effective.pendingReservedBytes, 0);
  assert.equal(r43NoTree.canAcquire, true);

  // 2) Grandchild pid 777 + great-grandchild 778 attributed via parentByPid -> exact Tier-1 `need - actual`!
  const tree = new Map([[101, 100], [777, 101], [778, 777]]);
  assert.deepEqual([...collectDescendantPids([100], tree)].sort((a, b) => a - b), [100, 101, 777, 778]);
  const r43Partial = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 5, processes: [{ pid: 777, name: 'python', vramBytes: 3 * GiB }, { pid: 778, name: 'python', vramBytes: 1 * GiB }] }),
    leases: [{ id: 'l', pid: 100, childPid: 101, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 16 * GiB, mode: 'threshold', warmupUntil: 0 }],
    parentByPid: tree,
    now: 1e6,
  });
  // Exact Tier 1: actual = 3+1 = 4G -> pending = 10 - 4 = 6G (NOT influenced by stale baseline 16G!)
  assert.equal(r43Partial.effective.pendingReservedBytes, 6 * GiB);
  assert.equal(r43Partial.effective.effectiveUsedBytes, 11 * GiB);

  // 3) Tier-1 attributedActualSum subtraction mutation killer:
  //    B1 (Tier 1, 10G loaded via grandchild) + B2 (Tier 2, 8G still cold-starting at 0B, base 1G), measured = 11G
  //    unmeasuredPoolUsed MUST be 11G - 10G = 1G so B2 keeps its full 8G pending (NOT 0G)!
  const tier1PlusTier2 = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 11, processes: [{ pid: 777, name: 'python', vramBytes: 10 * GiB }] }),
    leases: [
      { id: 'b1', pid: 100, childPid: 101, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 },
      { id: 'b2', pid: 200, childPid: 201, gpuIndex: 0, needBytes: 8 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 },
    ],
    parentByPid: tree,
    request: { needBytes: 10 * GiB },
    now: 1e6,
  });
  assert.equal(tier1PlusTier2.effective.pendingReservedBytes, 8 * GiB);
  assert.equal(tier1PlusTier2.effective.effectiveUsedBytes, 19 * GiB);
  assert.equal(tier1PlusTier2.canAcquire, false);

  // 4) Real Windows PDH over-reporting (process sum 8.04G > adapter used 2.76G) + 4G lease loaded (adapter 6.76G)
  //    MUST yield pending=0 and admit a second 4G job on a 16G card!
  const pdhCfg = applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 2 * GiB });
  const pdhGate = evaluateGate({
    config: pdhCfg,
    snapshot: makeSnapshot({
      totalGiB: 16,
      usedGiB: 6.76,
      processes: [
        { pid: 10, name: 'dwm.exe', vramBytes: 4.5 * GiB },
        { pid: 20, name: 'chrome.exe', vramBytes: 3.54 * GiB },
      ],
    }),
    leases: [{ id: 'w1', pid: 500, childPid: 501, gpuIndex: 0, needBytes: 4 * GiB, baselineUnmanagedBytes: 2.76 * GiB, mode: 'threshold', warmupUntil: 0 }],
    request: { needBytes: 4 * GiB },
    now: 1e6,
  });
  assert.equal(pdhGate.effective.pendingReservedBytes, 0);
  assert.equal(pdhGate.canAcquire, true);

  // R7-1 (P1): Aggregate-only mixed unbudgeted + budgeted stage switch MUST preserve full --need (no 68G/64G overcommit!).
  // B (--need 24G) finishes loading (8G -> 32G), unbudgeted U enters and grows +16G (48G), B unloads 24G between stages (24G):
  // B's full 24G stays reserved so C (--need 20G) is BLOCKED (8+16+24+20=68G > 64G), while Tier-1 attributed B keeps 0 phantom!
  const cfg64 = applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 6 * GiB, warmupMs: 0 });
  const r71Agg = evaluateGate({
    config: cfg64,
    snapshot: makeSnapshot({ totalGiB: 64, usedGiB: 24 }),
    leases: [
      { id: 'b', pid: 2, gpuIndex: 0, needBytes: 24 * GiB, baselineUnmanagedBytes: 8 * GiB, mode: 'threshold', warmupUntil: 0 },
      { id: 'u', pid: 3, gpuIndex: 0, needBytes: null, baselineUnmanagedBytes: 8 * GiB, mode: 'threshold', warmupUntil: 0 },
    ],
    request: { needBytes: 20 * GiB },
    now: 1e6,
  });
  assert.equal(r71Agg.effective.pendingReservedBytes, 24 * GiB);
  assert.equal(r71Agg.effective.effectiveUsedBytes, 48 * GiB);
  assert.equal(r71Agg.canAcquire, false);

  // Tier-1 per-process attributed B (10G actual) with concurrent unbudgeted U still has ZERO phantom pending!
  const r71Tier1 = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 12, processes: [{ pid: 200, name: 'python', vramBytes: 10 * GiB }] }),
    leases: [
      { id: 'b', pid: 200, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 },
      { id: 'u', pid: 300, gpuIndex: 0, needBytes: null, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 },
    ],
    request: { needBytes: 8 * GiB },
    now: 1e6,
  });
  assert.equal(r71Tier1.effective.pendingReservedBytes, 0);
  assert.equal(r71Tier1.canAcquire, true);

  // R3-1: Reversed order — B (--need 10G, NOT yet loaded) -> unbudgeted A enters and loads 15G (measured 16G)
  const blockUnbudgeted = evaluateGate({ config: cfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1 }), leases: [{ id: 'b0', pid: 1, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 }], request: {}, now: 5_000 });
  assert.equal(blockUnbudgeted.canAcquire, false);
  assert.ok(blockUnbudgeted.reasons.some((r) => r.kind === 'pending-budget-gate'));
  const revB = { id: 'b', pid: 1, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 };
  const revA = { id: 'a', pid: 2, gpuIndex: 0, needBytes: null, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 1100 };
  const revGate = evaluateGate({ config: cfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 16 }), leases: [revB, revA], request: { needBytes: 10 * GiB }, now: 5_000 });
  assert.equal(revGate.effective.effectiveUsedBytes, 26 * GiB);
  assert.equal(revGate.effective.pendingReservedBytes, 10 * GiB);
  assert.equal(revGate.canAcquire, false);

  // R3-4 / R4-4 on Tier-1 per-process telemetry: direct descendant attribution yields 0 phantom pending regardless of prior chain
  const leaseBTree = { id: 'b2', name: 'B2', pid: 3002, childPid: 4002, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 16 * GiB, mode: 'threshold' };
  const pidAttributed = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 11, processes: [{ pid: 5002, ppid: 4002, name: 'python.exe', vramBytes: 10 * GiB }] }),
    leases: [leaseBTree],
    request: { needBytes: 10 * GiB },
    now: 20_000,
  });
  assert.equal(pidAttributed.effective.pendingReservedBytes, 0);
  assert.equal(pidAttributed.canAcquire, true);

  // Case 2: All budgeted + unmanaged app grows by +5G between A and B
  const leaseA10 = { id: 'a10', name: 'A10', pid: 3011, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', exclusive: false, warmupUntil: 1_000 };
  const gateB2 = evaluateGate({ config: cfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 16 }), leases: [leaseA10], request: { needBytes: 10 * GiB }, now: 5_000 });
  assert.equal(gateB2.canAcquire, true);
  assert.equal(gateB2.baselineForNewLease, 6 * GiB);

  const leaseB10 = { id: 'b10', name: 'B10', pid: 3012, gpuIndex: 0, needBytes: 10 * GiB, baselineUnmanagedBytes: gateB2.baselineForNewLease, mode: 'threshold', exclusive: false, warmupUntil: 15_000 };
  const gateC2 = evaluateGate({ config: cfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 16 }), leases: [leaseA10, leaseB10], request: { needBytes: 6 * GiB }, now: 6_000 });
  assert.equal(gateC2.effective.effectiveUsedBytes, 26 * GiB);
  assert.equal(gateC2.effective.pendingReservedBytes, 10 * GiB);
  assert.equal(gateC2.canAcquire, false);
});

test('evaluateGate rejects misspelled --mode and flags impossible --when-free-lt > total', () => {
  assert.throws(
    () => evaluateGate({ config: DEFAULT_CONFIG, snapshot: makeSnapshot(), request: { mode: 'exclusiv' } }),
    /Invalid mode/,
  );
  const imp = evaluateGate({ config: DEFAULT_CONFIG, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1 }), request: { mode: 'threshold', minFreeBytes: 64 * GiB } });
  assert.equal(imp.impossible, true);
  assert.equal(imp.reasons[0].kind, 'impossible-threshold');
});

test('acquireLease syncs out-of-range ticket gpuIndex to resolved GPU and records resolved gpuIndex on lease', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-gpu-sync-'));
  try {
    const store = new StateStore(dir);
    // Pre-existing ticket waiting on GPU 0 (owned by current alive pid)
    const earlier = store.createTicket({ name: 'first', waiterPid: process.pid, targetPid: process.pid, gpuIndex: 0 });
    const cfg = applyConfigPatch(DEFAULT_CONFIG, { gpuIndex: 3, pollMs: 200, comfyuiEnabled: 'off', ollamaEnabled: 'off' });
    const deps = {
      store,
      probeSystem: async () => makeSnapshot({ gpuIndex: 0, totalGiB: 16, usedGiB: 1 }),
      probeAdapters: async () => ({ comfyui: [], ollama: null }),
    };

    // Calling acquireLease with gpuIndex=3 MUST sync its ticket to GPU 0 and wait behind `earlier` (timeout!)
    await assert.rejects(
      () => acquireLease({ config: cfg, name: 'second', pid: process.pid, timeoutMs: 250, deps }),
      /Timed out in GPU queue/,
    );

    // Once earlier ticket is removed, acquireLease with gpuIndex=3 acquires lease with gpuIndex=0 (NOT 3!)
    store.removeTicket(earlier.id);
    const res = await acquireLease({ config: cfg, name: 'second', pid: process.pid, timeoutMs: 2000, deps });
    assert.equal(res.lease.gpuIndex, 0);
    store.releaseLeaseById(res.lease.id);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('runGuarded survives attachChildPid failure without abandoning child or releasing lease early', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-attach-fail-'));
  try {
    const store = new StateStore(dir);
    store.attachChildPid = () => { throw new Error('Simulated EPERM'); };
    const cfg = applyConfigPatch(DEFAULT_CONFIG, { comfyuiEnabled: 'off', ollamaEnabled: 'off' });
    const messages = [];
    const res = await runGuarded({
      config: cfg,
      name: 'resilient',
      command: [process.execPath, '-e', 'process.exit(0)'],
      onStatus: (m) => messages.push(m),
      deps: {
        store,
        probeSystem: async () => makeSnapshot({ totalGiB: 16, usedGiB: 1 }),
        probeAdapters: async () => ({ comfyui: [], ollama: null }),
      },
    });
    assert.equal(res.exitCode, 0);
    assert.ok(messages.some((m) => /could not record child pid.*Simulated EPERM/.test(m)));
    assert.equal(store.listLeases().length, 0);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('createSignalForwarder defers Windows first SIGINT for graceful cleanup and kills on second SIGINT or timeout', async () => {
  const kills = [];
  const child = { killed: false, kill: (sig) => { kills.push(sig ?? 'DEFAULT'); child.killed = true; } };
  const f1 = createSignalForwarder({ child, platform: 'win32', isTTY: true, forceKillMs: 60 });
  f1.forward('SIGINT');
  assert.equal(kills.length, 0, 'First Windows SIGINT must not immediately TerminateProcess');
  f1.forward('SIGINT');
  assert.equal(kills.length, 1, 'Second Windows SIGINT must force-kill');
  f1.cleanup();

  const kills2 = [];
  const child2 = { killed: false, kill: (sig) => { kills2.push(sig ?? 'DEFAULT'); child2.killed = true; } };
  const f2 = createSignalForwarder({ child: child2, platform: 'win32', isTTY: true, forceKillMs: 40 });
  f2.forward('SIGINT');
  assert.equal(kills2.length, 0);
  await new Promise((r) => setTimeout(r, 90));
  assert.equal(kills2.length, 1, 'Unresponsive child must be force-killed after Windows SIGINT grace period');
  f2.cleanup();
});

test('P1-2 regression: standalone large job does not starve with desktop VRAM, blocks if physically full, and flags impossible --need', () => {
  const cfg = applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 10 * GiB });

  // Desktop uses 1.5GB (30.5GB free), no active leases -> 24GB standalone job MUST pass!
  const ok = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1.5 }),
    leases: [],
    request: { needBytes: 24 * GiB },
  });
  assert.equal(ok.canAcquire, true);

  // Unmanaged app uses 20GB (12GB free) -> 20GB job MUST wait (insufficient-free)!
  const full = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 20 }),
    leases: [],
    request: { needBytes: 20 * GiB },
  });
  assert.equal(full.canAcquire, false);
  assert.equal(full.reasons[0].kind, 'insufficient-free');

  // 40GB job on a 32GB GPU -> impossible!
  const impossible = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1 }),
    leases: [],
    request: { needBytes: 40 * GiB },
  });
  assert.equal(impossible.impossible, true);
  assert.equal(impossible.reasons[0].kind, 'impossible-need');
});

test('multi-GPU dedicated leases isolate per gpuIndex and budget mode blocks unbudgeted concurrent bypass', () => {
  const cfg = applyConfigPatch(DEFAULT_CONFIG, { mode: 'budget', minFreeBytes: 4 * GiB });
  const gpu0Lease = { id: 'l0', name: 'g0', pid: 4001, gpuIndex: 0, pool: 'dedicated', needBytes: 24 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'budget', exclusive: false, warmupUntil: 0 };

  // Unbudgeted job cannot bypass budget mode on GPU 0 while lease active
  const bypass = evaluateGate({ config: cfg, snapshot: makeSnapshot({ gpuIndex: 0, totalGiB: 32, usedGiB: 1 }), leases: [gpu0Lease] });
  assert.equal(bypass.canAcquire, false);
  assert.equal(bypass.reasons[0].kind, 'budget-need-required');

  // GPU 0 is saturated (1 + 24 + 10 = 35G > 28G), while GPU 1 is completely isolated (0 leases, 0 pending)!
  const gpu0Full = evaluateGate({ config: cfg, snapshot: makeSnapshot({ gpuIndex: 0, totalGiB: 32, usedGiB: 1 }), leases: [gpu0Lease], request: { needBytes: 10 * GiB } });
  assert.equal(gpu0Full.canAcquire, false);
  const gpu1 = evaluateGate({ config: cfg, snapshot: makeSnapshot({ gpuIndex: 1, totalGiB: 32, usedGiB: 1 }), leases: [gpu0Lease], request: { needBytes: 10 * GiB } });
  assert.equal(gpu1.canAcquire, true);
  assert.equal(gpu1.effective.pendingReservedBytes, 0);
  assert.equal(gpu1.effective.activeLeases, 0);
});

test('R5-1, R5-5 & R5-9 regression: timestamp-verified trees block recycled-PID orphans, partial Tier-1 unbudgeted keeps masking, and cross-pool leases never subtract', () => {
  const cfg = applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 4 * GiB, warmupMs: 1_000 });

  // R5-1: Recycled Windows PID 1520 (started at t=2000) must NOT claim boot-time orphan csrss/winlogon/dwm (t=100..102),
  // nor null-timestamp protected processes, while STILL claiming genuine newer children (t=2050, t=2060)!
  const winTicksTable = new Map([
    [1520, { ppid: 9000, start: 639322933848194100n, startMs: 1_796_696_584_819 }], // recycled lease PID (just started)
    [1548, { ppid: 1520, start: 639321837554843010n, startMs: 1_796_685_621_910 }], // boot-time orphan csrss
    [1632, { ppid: 1520, start: 639321837555000000n, startMs: 1_796_685_621_925 }], // boot-time orphan winlogon
    [1244, { ppid: 1632, start: 639321837559771190n, startMs: 1_796_685_621_973 }], // boot-time dwm holding 8GB
    [4000, { ppid: 1520, start: null, startMs: null }],                             // missing child timestamp -> fail closed
    [4001, { ppid: 4000, start: 639322933855000000n, startMs: 1_796_696_585_500 }], // parent (4000) has null timestamp -> fail closed
    [4002, { ppid: 9999, start: 639322933855000000n, startMs: 1_796_696_585_500 }], // parent (9999) missing from table -> fail closed
    [22000, { ppid: 1520, start: 639322933848194100n, startMs: 1_796_696_584_819 }], // genuine child with EQUAL start timestamp
    [22001, { ppid: 22000, start: 639322933860000000n, startMs: 1_796_696_586_000 }], // genuine grandchild
  ]);
  const tree = collectDescendantPids([1520], winTicksTable);
  assert.deepEqual([...tree].sort((a, b) => a - b), [1520, 22000, 22001]);
  // Parent missing timestamp (4000) or missing from table (9999) MUST NOT claim children
  assert.deepEqual([...collectDescendantPids([4000], winTicksTable)], [4000]);
  assert.deepEqual([...collectDescendantPids([9999], winTicksTable)], [9999]);

  // R5-1 exact gate reproduction: lease pid 1520 (--need 12GB, 0 loaded) + unrelated 8GB orphan dwm (pid 1244)
  // MUST preserve full 12GB pending and BLOCK a second 13GB job on 32GB GPU!
  const r51Lease = { id: 'l1520', pid: 1520, gpuIndex: 0, pool: 'dedicated', needBytes: 12 * GiB, baselineUnmanagedBytes: 10 * GiB, createdAt: 1_796_696_584_900, mode: 'threshold', warmupUntil: 0 };
  const r51Gate = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 10, processes: [{ pid: 1244, name: 'dwm.exe', vramBytes: 8 * GiB }] }),
    leases: [r51Lease],
    parentByPid: winTicksTable,
    request: { needBytes: 13 * GiB },
    now: 1_796_696_590_000,
  });
  assert.equal(r51Gate.effective.pendingReservedBytes, 12 * GiB);
  assert.equal(r51Gate.canAcquire, false);

  // Post-lease root PID reuse (wrapper startMs, childPid childAttachedAt, and Linux pidStart token)
  const reusedRootLease = { ...r51Lease, createdAt: 1_796_696_500_000 };
  const r51RootReuse = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 10, processes: [{ pid: 1520, name: 'other.exe', vramBytes: 8 * GiB }] }),
    leases: [reusedRootLease],
    parentByPid: winTicksTable,
    request: { needBytes: 13 * GiB },
    now: 1_796_696_590_000,
  });
  assert.equal(r51RootReuse.effective.pendingReservedBytes, 12 * GiB);
  assert.equal(r51RootReuse.canAcquire, false);

  const reusedChildLease = { id: 'lc', pid: 1520, childPid: 22001, gpuIndex: 0, pool: 'dedicated', needBytes: 12 * GiB, baselineUnmanagedBytes: 10 * GiB, createdAt: 1_796_696_584_900, childAttachedAt: 1_796_696_584_905, mode: 'threshold', warmupUntil: 0 };
  const childReuseTable = new Map([
    [1520, { ppid: 9000, start: 639322933848194100n, startMs: 1_796_696_584_819 }],
    [22001, { ppid: 4, start: 639322933860000000n, startMs: 1_796_696_586_000 }],
  ]);
  const r51ChildReuse = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 10, processes: [{ pid: 22001, name: 'other.exe', vramBytes: 8 * GiB }] }),
    leases: [reusedChildLease],
    parentByPid: childReuseTable,
    now: 1_796_696_590_000,
  });
  assert.equal(r51ChildReuse.effective.pendingReservedBytes, 12 * GiB);

  // Linux start token mismatch rejects reused PID even when startMs is null
  const linuxTokenTable = new Map([[700, { ppid: 1, start: 9999n, startMs: null }]]);
  const linuxReuseGate = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 10, processes: [{ pid: 700, name: 'python', vramBytes: 8 * GiB }] }),
    leases: [{ id: 'lx', pid: 700, pidStart: '5000', gpuIndex: 0, pool: 'dedicated', needBytes: 12 * GiB, baselineUnmanagedBytes: 10 * GiB, mode: 'threshold', warmupUntil: 0 }],
    parentByPid: linuxTokenTable,
    now: 1e6,
  });
  assert.equal(linuxReuseGate.effective.pendingReservedBytes, 12 * GiB);

  // R6-2: Unverified lease roots (probed table, empty timed-out table, or null table) NEVER under-reserve!
  const T0 = 1_796_000_000_000;
  const tk = (ms) => 621355968000000000n + BigInt(ms) * 10000n;
  const r62Lease = { id: 'r62', pid: 5000, childPid: 5004, gpuIndex: 0, pool: 'dedicated', needBytes: 10 * GiB, baselineUnmanagedBytes: 0, createdAt: T0, childAttachedAt: T0 + 5, mode: 'threshold', warmupUntil: T0 };
  const r62Snap = makeSnapshot({ totalGiB: 24, usedGiB: 7, processes: [{ pid: 5000, name: 'other.exe', vramBytes: 6 * GiB }, { pid: 5004, name: 'python.exe', vramBytes: 1 * GiB }] });
  const r62Good = new Map([[5000, { ppid: 4, start: tk(T0 + 3_600_000), startMs: T0 + 3_600_000 }], [5004, { ppid: 9999, start: tk(T0 + 2), startMs: T0 + 2 }]]);
  for (const [tbl, expectedMin] of [[r62Good, 9 * GiB], [new Map(), 10 * GiB], [null, 10 * GiB]]) {
    const g = evaluateGate({ config: cfg, snapshot: r62Snap, leases: [r62Lease], parentByPid: tbl, request: { needBytes: 8 * GiB }, now: T0 + 3_700_000 });
    assert.ok(g.effective.pendingReservedBytes >= expectedMin, `Expected >= ${expectedMin}, got ${g.effective.pendingReservedBytes}`);
    assert.equal(g.canAcquire, false);
  }

  // R6-1: Stage switch (B drops 3G -> 0B) or probe timeout with concurrent unbudgeted U preserves full 12GB reservation!
  const r61Table = new Map([
    [8001, { ppid: 1, start: tk(T0), startMs: T0 }],
    [8002, { ppid: 1, start: tk(T0 + 100), startMs: T0 + 100 }],
  ]);
  const r61B = { id: 'b61', pid: 8001, gpuIndex: 0, pool: 'dedicated', needBytes: 12 * GiB, baselineUnmanagedBytes: 2 * GiB, createdAt: T0 + 10, mode: 'threshold', warmupUntil: T0 };
  const r61U = { id: 'u61', pid: 8002, gpuIndex: 0, pool: 'dedicated', needBytes: null, baselineUnmanagedBytes: 2 * GiB, createdAt: T0 + 110, mode: 'threshold', warmupUntil: T0 };
  const r61Switch = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 24, usedGiB: 5, processes: [{ pid: 8002, name: 'node.exe', vramBytes: 3 * GiB }] }),
    leases: [r61B, r61U],
    parentByPid: r61Table,
    request: { needBytes: 12 * GiB },
    now: T0 + 5000,
  });
  assert.equal(r61Switch.effective.pendingReservedBytes, 12 * GiB);
  assert.equal(r61Switch.canAcquire, false);

  // R7-3 probeFailed killer: even a legacy untimestamped lease must fail closed when parentByPid probe fails (empty Map)
  const legacyProbeFail = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 24, usedGiB: 9, processes: [{ pid: 9001, name: 'other.exe', vramBytes: 8 * GiB }] }),
    leases: [{ id: 'leg', pid: 9001, gpuIndex: 0, pool: 'dedicated', needBytes: 10 * GiB, baselineUnmanagedBytes: 0, mode: 'threshold', warmupUntil: 0 }],
    parentByPid: new Map(),
    request: { needBytes: 8 * GiB },
    now: 1e6,
  });
  assert.equal(legacyProbeFail.effective.pendingReservedBytes, 10 * GiB);
  assert.equal(legacyProbeFail.canAcquire, false);

  // R5-5: Prior unbudgeted lease A has 1GB visible in Tier-1 processes + 10GB hidden growth (measured=12GB);
  // later unattributed budgeted B (--need 10GB) MUST keep full 10GB pending and block C!
  const r55Gate = evaluateGate({
    config: cfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 12, processes: [{ pid: 501, name: 'python', vramBytes: 1 * GiB }] }),
    leases: [
      { id: 'a', pid: 501, gpuIndex: 0, pool: 'dedicated', needBytes: null, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 },
      { id: 'b', pid: 502, gpuIndex: 0, pool: 'dedicated', needBytes: 10 * GiB, baselineUnmanagedBytes: 2 * GiB, mode: 'threshold', warmupUntil: 0 },
    ],
    request: { needBytes: 10 * GiB },
    now: 1e6,
  });
  assert.equal(r55Gate.effective.pendingReservedBytes, 10 * GiB);
  assert.equal(r55Gate.canAcquire, false);

  // R5-9: Cross-pool mix (dedicated lease with 1GB VRAM baseline vs --pool unified request at 40GB RAM used)
  // MUST preserve dedicated lease's full 20GB pending instead of subtracting 40GB RAM against 1GB VRAM baseline!
  const r59Gate = evaluateGate({
    config: applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 8 * GiB }),
    snapshot: makeSnapshot({ pool: 'unified', totalGiB: 64, usedGiB: 40, ramTotalGiB: 64, ramFreeGiB: 24 }),
    leases: [{ id: 'd1', pid: 601, gpuIndex: 0, pool: 'dedicated', needBytes: 20 * GiB, baselineUnmanagedBytes: 1 * GiB, mode: 'threshold', warmupUntil: 0 }],
    request: { pool: 'unified', needBytes: 20 * GiB },
    now: 1e6,
  });
  assert.equal(r59Gate.effective.pendingReservedBytes, 20 * GiB);
  assert.equal(r59Gate.canAcquire, false);
});

test('R5-4 mutation killers: exclusive gates, warmup-gate, baseline formula, and --when-used-ge projections', async () => {
  // 1. Both exclusive gates: (a) exclusive mode blocked by non-exclusive lease, (b) threshold mode blocked by active exclusive lease
  const nonExLease = { id: 't1', name: 'thr', pid: 10, gpuIndex: 0, mode: 'threshold', exclusive: false, warmupUntil: 0 };
  const exBlocked = evaluateGate({ config: DEFAULT_CONFIG, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1 }), leases: [nonExLease] });
  assert.equal(exBlocked.canAcquire, false);
  assert.equal(exBlocked.reasons[0].kind, 'lease');

  const exLease = { id: 'e1', name: 'ex', pid: 11, gpuIndex: 0, mode: 'exclusive', exclusive: true, warmupUntil: 0 };
  const thrCfg = applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 4 * GiB });
  const thrBlocked = evaluateGate({ config: thrCfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1 }), leases: [exLease] });
  assert.equal(thrBlocked.canAcquire, false);
  assert.equal(thrBlocked.reasons[0].kind, 'exclusive-lease');

  // 2. Warmup gate: active unbudgeted lease within warmup blocks even with ample free VRAM, clears once expired
  const warmLease = { id: 'w1', name: 'warm', pid: 12, gpuIndex: 0, needBytes: null, mode: 'threshold', exclusive: false, warmupUntil: 10_000 };
  const duringWarmup = evaluateGate({ config: thrCfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1 }), leases: [warmLease], now: 5_000 });
  assert.equal(duringWarmup.canAcquire, false);
  assert.equal(duringWarmup.reasons[0].kind, 'warmup-gate');
  const afterWarmup = evaluateGate({ config: thrCfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1 }), leases: [warmLease], now: 10_001 });
  assert.equal(afterWarmup.canAcquire, true);

  // 3. Baseline formula (effectiveUsed - sumActiveNeed vs measured - sumActiveNeed) + acquireLease persists baseline & pool
  const coldA = { id: 'ca', pid: 13, gpuIndex: 0, pool: 'dedicated', needBytes: 10 * GiB, baselineUnmanagedBytes: 3 * GiB, mode: 'threshold', warmupUntil: 0 };
  const baseGate = evaluateGate({ config: thrCfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 3 }), leases: [coldA], request: { needBytes: 6 * GiB }, now: 1e6 });
  assert.equal(baseGate.canAcquire, true);
  assert.equal(baseGate.baselineForNewLease, 3 * GiB, 'baseline must use effectiveUsed - sumActiveNeed (3G), never measured - sumActiveNeed (0G)');

  // 4. Both --when-used-ge projection gates: threshold (`projected-used-threshold`) & budget (`budget-used-cap`)
  const loadedLease = { id: 'ld', pid: 14, gpuIndex: 0, pool: 'dedicated', needBytes: 4 * GiB, baselineUnmanagedBytes: 8 * GiB, mode: 'threshold', warmupUntil: 0 };
  const usedThrCfg = applyConfigPatch(DEFAULT_CONFIG, { engageUsedAtBytes: 20 * GiB });
  const projThr = evaluateGate({ config: usedThrCfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 12 }), leases: [loadedLease], request: { needBytes: 10 * GiB }, now: 1e6 });
  assert.equal(projThr.canAcquire, false);
  assert.ok(projThr.reasons.some((r) => r.kind === 'projected-used-threshold'));

  const usedBudCfg = applyConfigPatch(DEFAULT_CONFIG, { mode: 'budget', engageUsedAtBytes: 20 * GiB, minFreeBytes: 4 * GiB });
  const projBud = evaluateGate({ config: usedBudCfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 12 }), leases: [loadedLease], request: { needBytes: 10 * GiB }, now: 1e6 });
  assert.equal(projBud.canAcquire, false);
  assert.ok(projBud.reasons.some((r) => r.kind === 'budget-used-cap'));

  // 4b. R6-3 killers: ram-floor gate, Tier-1 clamp (PDH over-report > adapter used), Tier-1 shared-PID no-double-count
  const ramBlocked = evaluateGate({ config: thrCfg, snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 1, ramTotalGiB: 32, ramFreeGiB: 2 }) });
  assert.equal(ramBlocked.canAcquire, false);
  assert.ok(ramBlocked.reasons.some((r) => r.kind === 'ram-floor'));

  const clampGate = evaluateGate({
    config: thrCfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 8, processes: [{ pid: 901, name: 'python', vramBytes: 12 * GiB }] }),
    leases: [{ id: 'cl', pid: 901, gpuIndex: 0, pool: 'dedicated', needBytes: 14 * GiB, baselineUnmanagedBytes: 0, mode: 'threshold', warmupUntil: 0 }],
    now: 1e6,
  });
  assert.equal(clampGate.effective.pendingReservedBytes, 6 * GiB, 'Tier-1 actual must clamp to measuredUsedBytes (8G -> 6G pending)');

  const sharedTree = new Map([[911, 910]]);
  const noDoubleGate = evaluateGate({
    config: thrCfg,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 6, processes: [{ pid: 911, name: 'python', vramBytes: 6 * GiB }] }),
    leases: [
      { id: 's1', pid: 910, gpuIndex: 0, pool: 'dedicated', needBytes: 8 * GiB, baselineUnmanagedBytes: 0, mode: 'threshold', warmupUntil: 0 },
      { id: 's2', pid: 911, gpuIndex: 0, pool: 'dedicated', needBytes: 8 * GiB, baselineUnmanagedBytes: 0, mode: 'threshold', warmupUntil: 0 },
    ],
    parentByPid: sharedTree,
    now: 1e6,
  });
  assert.equal(noDoubleGate.effective.pendingReservedBytes, 10 * GiB, 'Shared PID 6G must be attributed once (2G + 8G = 10G, never 4G)');

  // 5. acquireLease persists baselineUnmanagedBytes & pool AND R5-3 nested re-entry scopes by GPU index!
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-base-reentry-'));
  try {
    const store = new StateStore(dir);
    const cfg0 = applyConfigPatch(DEFAULT_CONFIG, { gpuIndex: 0, minFreeBytes: 4 * GiB, pollMs: 200, comfyuiEnabled: 'off', ollamaEnabled: 'off' });
    const makeDeps = (gpuIndex, usedGiB) => ({
      store,
      probeSystem: async () => makeSnapshot({ gpuIndex, totalGiB: 32, usedGiB }),
      probeAdapters: async () => ({ comfyui: [], ollama: null }),
    });
    const outer = await acquireLease({ config: cfg0, name: 'outer0', pid: process.pid, request: { needBytes: 8 * GiB }, deps: makeDeps(0, 5) });
    assert.equal(outer.lease.baselineUnmanagedBytes, 5 * GiB);
    assert.equal(outer.lease.pool, 'dedicated');

    const childEnv = { ...process.env, GPU_GUARD_ANCESTOR_LEASES: outer.lease.id };
    // Same GPU 0 -> re-enters ancestor lease
    const sameGpu = await acquireLease({ config: cfg0, name: 'inner0', pid: process.pid, env: childEnv, deps: makeDeps(0, 5) });
    assert.equal(sameGpu.reentrant, true);
    assert.equal(sameGpu.lease.id, outer.lease.id);

    // Out-of-range --gpu 9 that resolves back to GPU 0 after probing -> MUST re-enter GPU 0 ancestor lease!
    const cfgOob = applyConfigPatch(cfg0, { gpuIndex: 9 });
    const oobReentry = await acquireLease({ config: cfgOob, name: 'innerOob', pid: process.pid, env: childEnv, deps: makeDeps(0, 5) });
    assert.equal(oobReentry.reentrant, true);
    assert.equal(oobReentry.lease.id, outer.lease.id);

    // Same-GPU re-entry with larger inner --need logs explicit advisory notice
    const statusMsgs = [];
    const advRes = await runGuarded({
      config: cfg0,
      name: 'innerAdv',
      command: [process.execPath, '-e', '0'],
      request: { needBytes: 16 * GiB },
      onStatus: (m) => statusMsgs.push(m),
      env: childEnv,
      deps: makeDeps(0, 5),
    });
    assert.equal(advRes.reentrant, true);
    assert.ok(statusMsgs.some((m) => /advisory while reusing ancestor lease/.test(m)), `Missing advisory notice: ${statusMsgs.join('; ')}`);

    // Different GPU 1 -> MUST NOT silently reuse GPU 0 lease; acquires an independent GPU 1 lease!
    const cfg1 = applyConfigPatch(cfg0, { gpuIndex: 1 });
    const diffGpu = await acquireLease({ config: cfg1, name: 'inner1', pid: process.pid, request: { needBytes: 12 * GiB }, env: childEnv, deps: makeDeps(1, 2) });
    assert.equal(diffGpu.reentrant, false);
    assert.equal(diffGpu.lease.gpuIndex, 1);
    assert.equal(diffGpu.lease.needBytes, 12 * GiB);
    assert.equal(diffGpu.lease.baselineUnmanagedBytes, 2 * GiB);

    store.releaseLeaseById(diffGpu.lease.id);
    store.releaseLeaseById(outer.lease.id);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('exclusive mode ignores own attached childPid and grandchild descendants in unmanaged-vram check', () => {
  const snap = makeSnapshot({
    totalGiB: 16,
    usedGiB: 6,
    processes: [{ pid: 9999, ppid: 8888, name: 'python.exe', cmd: 'python train.py', vramBytes: 5 * GiB }],
  });
  const lease = { id: 'l1', name: 'train', pid: 8000, childPid: 8888, gpuIndex: 0, exclusive: true, mode: 'exclusive' };
  const gate = evaluateGate({ config: DEFAULT_CONFIG, snapshot: snap, leases: [lease], ancestorLeaseIds: new Set(['l1']) });
  assert.equal(gate.canAcquire, true);
  assert.equal(gate.reentrant, true);

  // Even for a non-reentrant status check on a threshold->exclusive transition, descendant of active lease is not flagged as unmanaged
  const other = evaluateGate({ config: DEFAULT_CONFIG, snapshot: snap, leases: [lease], request: { mode: 'exclusive' } });
  assert.ok(!other.reasons.some((r) => r.kind === 'unmanaged-vram'));
});

test('matchesHookCommand accurately parses quotes, Windows paths, heredocs, comments, wrappers, subshells, and search tools', () => {
  const heredoc80 = Array.from({ length: 80 }, (_, i) => `line ${i} torchrun`).join('\n');
  const padding2500 = Array.from({ length: 2500 }, () => 'echo ok').join('; ');
  const shouldAllow = [
    'gpu-guard run --name llm -- ollama run qwen2.5:14b',
    'gpu-guard run -- bash -c "cd proj && torchrun train.py"',
    'node /abs/path/bin/gpu-guard.mjs run -- ollama run qwen',
    '"C:\\Program Files\\nodejs\\node.exe" "A:\\dir\\gpu-guard.mjs" run -- torchrun train.py',
    'npx -y @malsa-dev/gpu-guard run -- ollama run qwen',
    'CUDA_VISIBLE_DEVICES=1 gpu-guard run --name job -- torchrun train.py',
    'grep -rn "ollama run" docs/',
    'rg "torchrun" .',
    'findstr /s "torchrun" *',
    'Select-String "ollama run" README.md',
    '(grep -rn "ollama run" docs/)',
    'git clone https://github.com/comfyanonymous/ComfyUI',
    'gh pr create --title "fix torchrun hanging"',
    'pip install faster-whisper',
    'uv pip install torch',
    'python -m pip install deepspeed',
    'python3.12 -m pip install torch',
    'py -m pip install deepspeed',
    'pipx install whisper-cli',
    'make whisper-cli',
    'curl -LO https://example.com/whisper-cli.zip',
    'tar xf whisper-cli.tar.gz',
    'code docs/torchrun.md',
    'vim docs/torchrun.md',
    'test -f whisper-cli',
    'Write-Output "ollama run qwen"',
    'python -c "print(\'ollama run qwen\')"',
    'for f in *.txt; do echo whisper-cli "$f"; done',
    'pkill torchrun',
    'kill $(pgrep -f torchrun)',
    'cmake --build build --target whisper-cli',
    'git status 2>&1',
    'echo "a\\" && ollama run qwen"',
    "echo '$(ollama run qwen)'",
    'bash -c "git status && rg torchrun ."',
    'echo ok && gpu-guard run -- torchrun train.py',
    'command -v ollama',
    'taskset -p 1234',
    'chrt -p 1234',
    'strace -p 1234',
    'screen -ls',
    'docker ps',
    'tmux ls',
    'parallel echo ::: "ollama run llama3"',
    'echo "say \\" && ollama run qwen2.5"',
    'find . -name "*torchrun*"',
    '# ollama run qwen2.5 (comment only)',
    `cat <<'EOF'\n${heredoc80}\nEOF\necho done`,
  ];
  for (const cmd of shouldAllow) {
    assert.equal(matchesHookCommand(cmd, DEFAULT_CONFIG), false, `Expected ALLOW for: ${cmd.slice(0, 80)}`);
  }

  const shouldMatch = [
    'cd /repo/gpu-guard && ollama run qwen2.5:14b',
    'echo x & ollama run qwen',
    'echo "$(ollama run qwen)"',
    'echo `ollama run qwen`',
    'gpu-guard run -- echo "$(ollama run qwen)"',
    '"C:\\Program Files\\Ollama\\ollama.exe" run qwen',
    '& "C:\\Program Files\\Ollama\\ollama.exe" run qwen',
    'bash -c "cd proj && torchrun train.py"',
    'cmd.exe /d /c "ollama run qwen"',
    'CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=2 train.py',
    'uv run torchrun train.py',
    '(ollama run qwen)',
    'gpu-guard run -- torchrun train.py && ollama run qwen',
    'node -e "gpu-guard run" && ollama run qwen',
    'cd "C:\\models\\"; ollama run qwen2.5',
    'cd "C:\\"; ollama run qwen2.5',
    'dir "D:\\a\\b\\" & ollama run qwen2.5',
    'mkdir "..\\out\\" && ollama run qwen2.5',
    'echo "C:\\tmp\\" ; ollama run qwen2.5',
    'cd "models\\" && ollama run qwen2.5',
    'cd "C:\\models\\" && echo "ok" && ollama run qwen2.5',
    `cat <<'EOF'\n${heredoc80}\nEOF\ntorchrun train.py`,
    'command ollama run qwen2.5',
    'find . -exec ollama run {} \\;',
    'echo \\" && ollama run qwen2.5',
    // R4 P3 bypasses: line continuations, arithmetic bitshift, Start-Process, >2048 padded commands
    'ollama \\\nrun qwen2.5',
    'ollama \\\r\nrun qwen2.5',
    'ollama `\nrun qwen2.5',
    '(( x = 1 << 3 ))\nollama run qwen2.5',
    'Start-Process ollama -ArgumentList "run","qwen2.5"',
    "Start-Process -FilePath ollama -ArgumentList @('run', 'qwen2.5')",
    `${padding2500}; ollama run qwen2.5`,
    // R5-8 bypasses: heredoc into shells/ssh, pipe to shell, relative trailing backslash, npm exec
    "bash <<'EOF'\nollama run qwen2.5\nEOF",
    "sh -s <<EOF\ntorchrun train.py\nEOF",
    "<<EOF bash\nollama run qwen2.5\nEOF",
    "ssh gpu-host <<'EOF'\nollama run qwen2.5\nEOF",
    'echo "ollama run qwen2.5" | bash',
    'bash -c \'echo "ollama run qwen2.5" | sh\'',
    'cd "models\\"; ollama run qwen2.5',
    'npm exec -- whisper-cli -f audio.wav',
    // R6-4 & R7-3/R7-4 shell keywords & transparent wrappers
    'for f in *.wav; do whisper-cli -f "$f"; done',
    'if true; then ollama run qwen2.5; fi',
    'if ollama run qwen2.5 "hi"; then echo ok; fi',
    'if false; then echo ok; else ollama run qwen2.5; fi',
    'if false; then echo ok; elif ollama run qwen2.5; then echo ok; fi',
    'while ollama run qwen2.5 "hi"; do sleep 1; done',
    'until whisper-cli -f a.wav; do sleep 1; done',
    'coproc ollama run qwen2.5',
    'builtin exec -a foo ollama run qwen2.5',
    '! ollama run qwen2.5',
    'exec torchrun train.py',
    'eval "ollama run qwen2.5"',
    'ls *.wav | xargs -n 1 whisper-cli -f',
    'time -p ollama run qwen2.5',
    'stdbuf -oL torchrun train.py',
    'ionice -c 3 torchrun train.py',
    'chrt -f 10 torchrun train.py',
    'setsid ollama run qwen2.5',
    'taskset -c 0-3 torchrun train.py',
    'taskset 0x3 torchrun train.py',
    'numactl --cpunodebind=0 torchrun train.py',
    'watch -n 5 ollama run qwen2.5',
    'doas ollama run qwen2.5',
    'start /b "" ollama run qwen2.5',
    'wsl -d Ubuntu -- torchrun train.py',
    'wsl.exe -e bash -lc "ollama run qwen2.5"',
    'script -c "ollama run qwen2.5" /dev/null',
    'parallel ollama run ::: llama3 phi',
    'docker exec -it box ollama run qwen2.5',
    'unbuffer ollama run qwen2.5',
    'strace -f ollama run qwen2.5',
    'caffeinate -i torchrun train.py',
    'systemd-run --user ollama run qwen2.5',
    'tmux new -d "ollama run qwen2.5"',
    'screen -dm ollama run qwen2.5',
    'screen -dmS train ollama run qwen2.5',
  ];
  for (const cmd of shouldMatch) {
    assert.equal(matchesHookCommand(cmd, DEFAULT_CONFIG), true, `Expected MATCH/DENY for: ${cmd.slice(0, 80)}`);
  }

  // Subshell expansion cap keeps repeated subshell bombs bounded
  const subshellBomb = Array.from({ length: 1200 }, () => 'bash -c "echo hi"').join('; ');
  assert.equal(matchesHookCommand(subshellBomb, DEFAULT_CONFIG), false);

  const busy = { busy: true, reasons: [{ kind: 'min-free', message: 'Free 6 GB < 12 GB' }] };
  for (const raw of [
    'cd /repo/gpu-guard && ollama run qwen2.5',
    'cd /x && "C:\\Program Files\\Ollama\\ollama.exe" run "my model"',
    'echo "$(ollama run qwen)"',
    'echo `ollama run qwen`',
    '(ollama run qwen)',
    'CUDA_VISIBLE_DEVICES=1 torchrun train.py',
  ]) {
    const denied = evaluateAgentHook({ tool_input: { command: raw } }, busy, DEFAULT_CONFIG);
    assert.equal(denied.decision, 'deny', `Expected deny for: ${raw}`);
    const suggestedCmd = denied.reason.match(/with: (.+)$/)?.[1]?.replace('<job>', 'job');
    assert.ok(suggestedCmd, `Missing suggestion in: ${denied.reason}`);
    if (raw.includes('my model')) {
      assert.ok(suggestedCmd.includes('"C:\\Program Files\\Ollama\\ollama.exe" run "my model"'), `Lost path/quotes: ${suggestedCmd}`);
    }
    assert.equal(
      evaluateAgentHook({ tool_input: { command: suggestedCmd } }, busy, DEFAULT_CONFIG).decision,
      'allow',
      `Suggested command was still denied: ${suggestedCmd}`,
    );
    if (raw.startsWith('CUDA_VISIBLE_DEVICES=1 ')) {
      assert.ok(suggestedCmd.startsWith('CUDA_VISIBLE_DEVICES=1 gpu-guard run '), `Env prefix must precede gpu-guard run: ${suggestedCmd}`);
    }
  }
  // R5-8 + P4-2 ReDoS & O(n^2) tokenizer regression: thousands of backslashes / escaped quotes finish in linear time
  const evilBackslashes = `FOO="${'\\'.repeat(500)}x" torchrun train.py`;
  const t0 = Date.now();
  const redosRes = evaluateAgentHook({ tool_input: { command: evilBackslashes } }, busy, DEFAULT_CONFIG);
  assert.equal(redosRes.decision, 'deny');
  assert.ok(Date.now() - t0 < 200, `Env parser exhibited exponential backtracking (${Date.now() - t0}ms)`);

  const escapedQuoteBomb = `echo "${'\\"'.repeat(100_000)}"`;
  const t1 = Date.now();
  assert.equal(matchesHookCommand(escapedQuoteBomb, DEFAULT_CONFIG), false);
  assert.ok(Date.now() - t1 < 500, `Tokenizer exhibited quadratic escaped-quote slowdown (${Date.now() - t1}ms)`);

  // R7-5 + R8-3 perf regression: repeated `eval`, `start`, and multi-heredoc wrapper inputs stay linear
  const t2 = Date.now();
  assert.equal(matchesHookCommand(`${'eval '.repeat(20_000)}ls`, DEFAULT_CONFIG), false);
  assert.equal(matchesHookCommand(`${'start '.repeat(20_000)}ls`, DEFAULT_CONFIG), false);
  assert.equal(matchesHookCommand(`${'eval '.repeat(2_000)}ollama run llama3`, DEFAULT_CONFIG), true);
  assert.equal(matchesHookCommand(`${'start '.repeat(2_000)}ollama run llama3`, DEFAULT_CONFIG), true);
  assert.equal(matchesHookCommand(`${'nohup '.repeat(4_000)}cat ${'<<E '.repeat(4_000)}\n${'E\n'.repeat(4_000)}`, DEFAULT_CONFIG), false);
  assert.ok(Date.now() - t2 < 800, `Repeated wrapper/heredoc inputs slowed down (${Date.now() - t2}ms)`);

  // R8-4: detaching wrappers suggest wrapping the inner GPU command segment rather than the detaching launcher
  for (const detached of [
    'tmux new -d "torchrun train.py"',
    'screen -dmS train torchrun train.py',
    'systemd-run --user torchrun train.py',
    'docker exec -d box torchrun train.py',
    'Start-Process ollama -ArgumentList run,llama3',
  ]) {
    const d = evaluateAgentHook({ tool_input: { command: detached } }, busy, DEFAULT_CONFIG);
    assert.equal(d.decision, 'deny');
    assert.doesNotMatch(d.reason, /gpu-guard run --name <job> -- (?:tmux|screen|systemd-run|docker|Start-Process)\b/);
  }

  // R8-1 & R8-2: triggerless threshold mode still enforces physical --need capacity, and pending-budget-gate explains active unbudgeted hold
  const triggerlessThr = applyConfigPatch(DEFAULT_CONFIG, { mode: 'threshold', minFreeBytes: null, engageUsedAtBytes: null });
  const r82 = evaluateGate({
    config: triggerlessThr,
    snapshot: makeSnapshot({ totalGiB: 32, usedGiB: 2 }),
    leases: [{ id: 'j1', pid: 1, gpuIndex: 0, needBytes: 20 * GiB, baselineUnmanagedBytes: 2 * GiB, mode: 'threshold', warmupUntil: 0 }],
    request: { needBytes: 20 * GiB },
    now: 1e6,
  });
  assert.equal(r82.canAcquire, false);
  assert.ok(r82.reasons.some((r) => r.kind === 'insufficient-free'));

  const r81 = evaluateGate({
    config: applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 4 * GiB }),
    snapshot: makeSnapshot({ totalGiB: 128, usedGiB: 38 }),
    leases: [
      { id: 'b', pid: 1, gpuIndex: 0, needBytes: 24 * GiB, baselineUnmanagedBytes: 10 * GiB, mode: 'threshold', warmupUntil: 0 },
      { id: 'u', pid: 2, gpuIndex: 0, needBytes: null, baselineUnmanagedBytes: 10 * GiB, mode: 'threshold', warmupUntil: 0 },
    ],
    request: {},
    now: 1e6,
  });
  assert.equal(r81.canAcquire, false);
  assert.match(r81.reasons[0].message, /active unbudgeted lease\(s\).*--need/i);

  assert.equal(evaluateAgentHook({ tool_input: { command: 'gpu-guard run -- bash -c "cd proj && torchrun train.py"' } }, busy, DEFAULT_CONFIG).decision, 'allow');
});
