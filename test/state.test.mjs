import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { StateStore, verifyStateDir } from '../src/index.mjs';

const STATE_MOD = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'src', 'state.mjs');

test('StateStore coordinator lock maintains zero mutual-exclusion violations and zero EPERM errors under 8-process stress', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-stress-'));
  const counterFile = path.join(dir, 'counter.txt');
  const activeFile = path.join(dir, 'active.txt');
  fs.writeFileSync(counterFile, '0', 'utf8');
  fs.writeFileSync(activeFile, '0', 'utf8');

  const workerScript = `
    import fs from 'node:fs';
    import { StateStore } from ${JSON.stringify(new URL(`file:///${STATE_MOD.replace(/\\/g, '/')}`).href)};
    const [dir, counterFile, activeFile, itersRaw] = process.argv.slice(2);
    const iters = Number(itersRaw);
    const store = new StateStore(dir);
    let violations = 0;
    for (let i = 0; i < iters; i++) {
      store.withCoordinatorLock(() => {
        const before = Number(fs.readFileSync(activeFile, 'utf8'));
        if (before !== 0) violations++;
        fs.writeFileSync(activeFile, '1', 'utf8');
        const cur = Number(fs.readFileSync(counterFile, 'utf8'));
        fs.writeFileSync(counterFile, String(cur + 1), 'utf8');
        fs.writeFileSync(activeFile, '0', 'utf8');
      }, 15000);
    }
    if (violations > 0) {
      console.error('VIOLATIONS=' + violations);
      process.exit(9);
    }
  `;
  const workerPath = path.join(dir, 'worker.mjs');
  fs.writeFileSync(workerPath, workerScript, 'utf8');

  try {
    const procs = 8;
    const iters = 60; // 480 lock acquisitions across 8 concurrent OS processes
    const runs = Array.from({ length: procs }, () => new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [workerPath, path.join(dir, 'state'), counterFile, activeFile, String(iters)], {
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let stderr = '';
      child.stderr.on('data', (d) => { stderr += d; });
      child.on('error', reject);
      child.on('exit', (code) => resolve({ code, stderr }));
    }));

    const results = await Promise.all(runs);
    for (const r of results) assert.equal(r.code, 0, r.stderr);
    assert.equal(Number(fs.readFileSync(counterFile, 'utf8')), procs * iters);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('StateStore never deletes foreign JSON files and readonly mode never creates state directories', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-foreign-'));
  try {
    const missingRoot = path.join(dir, 'does-not-exist');
    const roStore = new StateStore(missingRoot);
    assert.deepEqual(roStore.listLeases({ readonly: true }), []);
    assert.deepEqual(roStore.listQueue({ readonly: true }), []);
    assert.equal(fs.existsSync(missingRoot), false);

    const stateRoot = path.join(dir, 'project-like');
    fs.mkdirSync(path.join(stateRoot, 'leases'), { recursive: true });
    fs.mkdirSync(path.join(stateRoot, 'queue'), { recursive: true });
    const foreignLease = path.join(stateRoot, 'leases', 'tenant-42.json');
    const foreignQueue = path.join(stateRoot, 'queue', 'job-fixture.json');
    fs.writeFileSync(foreignLease, JSON.stringify({ tenant: 42, pid: 999999 }), 'utf8');
    fs.writeFileSync(foreignQueue, JSON.stringify({ fixture: true }), 'utf8');

    const store = new StateStore(stateRoot);
    assert.deepEqual(store.listLeases({ readonly: true }), []);
    assert.deepEqual(store.listLeases(), []);
    assert.deepEqual(store.listQueue(), []);
    assert.equal(fs.existsSync(foreignLease), true);
    assert.equal(fs.existsSync(foreignQueue), true);

    // R5-4 mutation killer: readonly listLeases MUST NOT delete dead lease files; non-readonly MUST reap them
    const deadStore = new StateStore(stateRoot, { isAlive: () => false });
    const deadLease = deadStore.createLease({ name: 'dead-job', pid: 999998, mode: 'exclusive' });
    const deadFile = path.join(stateRoot, 'leases', `${deadLease.id}.json`);
    assert.equal(fs.existsSync(deadFile), true);
    assert.deepEqual(deadStore.listLeases({ readonly: true }), []);
    assert.equal(fs.existsSync(deadFile), true, 'readonly listLeases must never unlink dead lease files');
    assert.deepEqual(deadStore.listLeases(), []);
    assert.equal(fs.existsSync(deadFile), false, 'writable listLeases must reap dead lease files');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('R5-4 mutation killer: time-based stale coordinator lock reclaims expired live-PID lock but blocks fresh live-PID lock', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-time-stale-'));
  try {
    let now = 100_000;
    const store = new StateStore(dir, { isAlive: () => true, now: () => now });
    store.ensureDirs();

    // Fresh lock held by live PID (5s old < 15s threshold) MUST NOT be reclaimed
    fs.writeFileSync(store.lockFile, JSON.stringify({ pid: process.pid, token: 'fresh-live', createdAt: now - 5_000 }), 'utf8');
    let t = now;
    const tightStore = new StateStore(dir, { isAlive: () => true, now: () => { t += 40; return t; } });
    assert.throws(() => tightStore.withCoordinatorLock(() => 'bad', 100), /Timed out acquiring gpu-guard coordinator lock/);
    assert.equal(fs.existsSync(store.lockFile), true);

    // Expired lock held by live PID (20s old > 15s threshold) MUST be reclaimed
    fs.writeFileSync(store.lockFile, JSON.stringify({ pid: process.pid, token: 'old-live', createdAt: now - 20_000 }), 'utf8');
    assert.equal(store.withCoordinatorLock(() => 'reclaimed-by-age', 1000), 'reclaimed-by-age');
    assert.equal(fs.existsSync(store.lockFile), false);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('StateStore keeps lease alive while attached childPid is alive even if wrapper pid died', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-child-alive-'));
  try {
    const alive = new Set([7001, 7002]);
    const store = new StateStore(dir, { isAlive: (pid) => alive.has(pid) });
    const lease = store.createLease({ name: 'train', pid: 7001, mode: 'threshold' });
    assert.equal(store.attachChildPid(lease.id, 7002), true);
    assert.ok(typeof store.listLeases()[0].childAttachedAt === 'number' && store.listLeases()[0].childAttachedAt > 0);

    // Wrapper dies (SIGKILL), child GPU process still running -> lease MUST stay alive
    alive.delete(7001);
    assert.equal(store.listLeases().length, 1);
    assert.equal(store.listLeases()[0].childPid, 7002);

    // Child exits too -> lease is reclaimed
    alive.delete(7002);
    assert.equal(store.listLeases().length, 0);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('verifyStateDir rejects non-directory file targets', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-unsafe-'));
  const filePath = path.join(dir, 'not-a-dir');
  fs.writeFileSync(filePath, 'x');
  try {
    assert.throws(() => verifyStateDir(filePath), /Unsafe gpu-guard state directory/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('StateStore auto-recovers corrupt coordinator.lock variants (0-byte, {}, missing token, truncated JSON) and sweeps dead lock tmps', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-corrupt-'));
  try {
    const store = new StateStore(dir, { isAlive: (pid) => pid === process.pid });
    store.ensureDirs();

    const deadTmp = path.join(dir, 'coordinator.lock.999999.deadbeef.tmp');
    const foreignTmp = path.join(dir, 'user-data.tmp');
    fs.writeFileSync(deadTmp, 'junk', 'utf8');
    fs.writeFileSync(foreignTmp, 'keep', 'utf8');

    for (const payload of ['', '{}', JSON.stringify({ pid: process.pid }), '{"pid":123,"token":']) {
      fs.writeFileSync(store.lockFile, payload, 'utf8');
      const result = store.withCoordinatorLock(() => 'recovered', 2000);
      assert.equal(result, 'recovered');
      assert.equal(fs.existsSync(store.lockFile), false);
    }

    // Corrupt reclaim.lock combined with stale coordinator.lock MUST also recover cleanly
    for (const payload of ['', '{}', JSON.stringify({ pid: 999999 }), '{"pid":999,"token":']) {
      fs.writeFileSync(store.lockFile, JSON.stringify({ pid: 999999, token: 'stale1', createdAt: 0 }), 'utf8');
      fs.writeFileSync(store.reclaimFile, payload, 'utf8');
      const result = store.withCoordinatorLock(() => 'recovered-reclaim', 2000);
      assert.equal(result, 'recovered-reclaim');
      assert.equal(fs.existsSync(store.lockFile), false);
      assert.equal(fs.existsSync(store.reclaimFile), false);
    }

    assert.equal(fs.existsSync(deadTmp), false, 'Dead coordinator lock tmp should be swept');
    assert.equal(fs.existsSync(foreignTmp), true, 'Foreign tmp file must never be deleted');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('StateStore withCoordinatorLock respects timeoutMs even when stale reclaim keeps failing or returns true past deadline', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-timeout-'));
  try {
    let now = 10_000;
    const store = new StateStore(dir, { isAlive: () => false, now: () => { now += 25; return now; } });
    store.ensureDirs();
    fs.writeFileSync(store.lockFile, JSON.stringify({ pid: 999999, token: 'stuck', createdAt: 0 }), 'utf8');
    // Stub reclaim to simulate an un-deletable stale lock file held open by another process
    store._tryReclaimStaleLock = () => false;
    assert.throws(() => store.withCoordinatorLock(() => 'never', 120), /Timed out acquiring gpu-guard coordinator lock/);

    // Even if reclaim claims success without freeing lockFile (racing contender), deadline MUST still terminate the loop!
    let now2 = 20_000;
    const store2 = new StateStore(dir, { isAlive: () => false, now: () => { now2 += 80; return now2; } });
    store2._tryReclaimStaleLock = () => true;
    assert.throws(() => store2.withCoordinatorLock(() => 'never', 100), /Timed out acquiring gpu-guard coordinator lock/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('StateStore _tryReclaimStaleLock re-verifies reclaim.lock token before unlinking so a fresh contender is never deleted', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-reclaim-recheck-'));
  try {
    const store = new StateStore(dir, { isAlive: (pid) => pid === process.pid });
    store.ensureDirs();
    fs.writeFileSync(store.reclaimFile, JSON.stringify({ pid: process.pid, token: 'fresh-live', createdAt: Date.now() }), 'utf8');
    let calls = 0;
    store._inspectLockFile = () => {
      calls++;
      if (calls === 1) return { kind: 'stale', token: 'old-stale' };
      // On recheck, another contender already replaced reclaim.lock with a live token!
      return { kind: 'live', token: 'fresh-live' };
    };
    assert.equal(store._tryReclaimStaleLock('stale', 'any'), false);
    assert.equal(calls, 2, 'Must inspect reclaim.lock twice (initial + recheck)');
    assert.equal(fs.existsSync(store.reclaimFile), true, 'Fresh contender reclaim.lock must NOT be unlinked');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('StateStore attachChildPid survives tight concurrent reader contention without EPERM', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-attach-'));
  const stopFlag = path.join(dir, 'stop');
  try {
    const store = new StateStore(dir);
    const lease = store.createLease({ name: 'contended', pid: process.pid, mode: 'threshold' });
    const leaseFile = path.join(dir, 'leases', `${lease.id}.json`);

    // Spawn a tight OS reader hammering the exact lease file while we overwrite it via attachChildPid
    const reader = spawn(process.execPath, ['-e', `
      const fs = require('node:fs');
      const [file, stop] = process.argv.slice(1);
      while (!fs.existsSync(stop)) { try { fs.readFileSync(file, 'utf8'); } catch {} }
    `, leaseFile, stopFlag], { stdio: 'ignore' });

    try {
      for (let i = 1; i <= 100; i++) {
        assert.equal(store.attachChildPid(lease.id, 10000 + i), true);
      }
      const saved = JSON.parse(fs.readFileSync(leaseFile, 'utf8'));
      assert.equal(saved.childPid, 10100);
    } finally {
      fs.writeFileSync(stopFlag, '1');
      await new Promise((r) => reader.once('exit', r));
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
