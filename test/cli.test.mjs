import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { GiB } from '../src/index.mjs';

const BIN = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'bin', 'gpu-guard.mjs');

function mockEnv(dir, snapshot, extra = {}) {
  return {
    ...process.env,
    GPU_GUARD_CONFIG: path.join(dir, 'config.json'),
    GPU_GUARD_STATE_DIR: path.join(dir, 'state'),
    GPU_GUARD_MOCK_SNAPSHOT: JSON.stringify(snapshot),
    ...extra,
  };
}

function runSync(args, env, opts = {}) {
  return spawnSync(process.execPath, [BIN, ...args], {
    env,
    input: opts.input,
    cwd: opts.cwd,
    encoding: 'utf8',
    timeout: 15_000,
  });
}

function spawnManaged(args, env) {
  const child = spawn(process.execPath, [BIN, ...args], { env, stdio: ['ignore', 'pipe', 'pipe'] });
  let stdout = '';
  let stderr = '';
  child.stdout.on('data', (d) => { stdout += d; });
  child.stderr.on('data', (d) => { stderr += d; });
  const done = new Promise((resolve, reject) => {
    child.on('error', reject);
    child.on('exit', (code) => resolve({ status: code, stdout, stderr }));
  });
  return { child, done };
}

function spawnAsync(args, env) {
  return spawnManaged(args, env).done;
}

test('CLI config set ignores transient env vars, rejects bogus flags/harness, and doctor refuses ram-fallback --apply', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-cli-'));
  try {
    const sparkSnap = {
      backend: 'nvidia-smi-unified',
      pool: 'unified',
      gpuName: 'NVIDIA GB10',
      memory: { totalBytes: 128 * GiB, usedBytes: 80 * GiB, freeBytes: 48 * GiB },
      ram: { totalBytes: 128 * GiB, usedBytes: 80 * GiB, freeBytes: 48 * GiB },
      processes: [],
    };
    const env = mockEnv(dir, sparkSnap);

    // Transient env var GPU_GUARD_MODE=budget MUST NOT leak into config.json on `config set --poll 1s`
    const setPoll = runSync(['config', 'set', '--poll', '1s', '--json'], { ...env, GPU_GUARD_MODE: 'budget' });
    assert.equal(setPoll.status, 0, setPoll.stderr);
    assert.equal(JSON.parse(setPoll.stdout).config.mode, 'exclusive');

    // --json=false works as false
    const humanShow = runSync(['config', 'show', '--json=false'], env);
    assert.equal(humanShow.status, 0);
    assert.match(humanShow.stdout, /^Config:/);

    // Invalid harness, unknown flag, misspelled --mode/--pool, config-only flags on `run` (even with VALID values!), and `--need` on `config set` fail fast
    assert.equal(runSync(['init', '--harness', 'bogus'], env).status, 2);
    assert.equal(runSync(['config', 'set', '--when-free-less', '12GB'], env).status, 2);
    assert.equal(runSync(['config', 'set', '--when-used-ge', '0'], env).status, 2);
    const badNeedCfg = runSync(['config', 'set', '--need', '12GB'], env);
    assert.equal(badNeedCfg.status, 2);
    assert.match(badNeedCfg.stderr, /--default-need/);
    assert.equal(runSync(['run', '--mode', 'exclusiv', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['run', '--comfyui', 'bogus', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['run', '--comfyui', 'off', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['run', '--unmanaged-vram', 'banana', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['run', '--unmanaged-vram', '4GB', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['run', '--default-need', '8GB', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['status', '--pool', 'bogu'], env).status, 2);
    assert.equal(runSync(['status', '--apply'], env).status, 2);
    assert.equal(runSync(['status', '--warmup', '5s'], env).status, 2);
    assert.equal(runSync(['status', '--poll', '1s'], env).status, 2);
    assert.equal(runSync(['status', '--harness', 'claude'], env).status, 2);
    assert.equal(runSync(['status', '--unload'], env).status, 2);
    assert.equal(runSync(['status', '--pid', '1'], env).status, 2);
    assert.equal(runSync(['status', '--name', 'x'], env).status, 2);
    assert.equal(runSync(['status', '--timeout', '1s'], env).status, 2);
    assert.equal(runSync(['status', '-json'], env).status, 2);
    assert.equal(runSync(['status', 'extra'], env).status, 2);
    assert.equal(runSync(['init', '--json'], env).status, 2);
    assert.equal(runSync(['doctor', 'apply'], env).status, 2);
    assert.equal(runSync(['wait', '-timeout', '1s'], env).status, 2);
    const singleDashRun = runSync(['run', '-need', '20GB', process.execPath, '-e', '0'], env);
    assert.equal(singleDashRun.status, 2);
    assert.match(singleDashRun.stderr, /Use double-dash flags/);
    assert.equal(runSync(['run', '-need', '20GB', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['run', '--json', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['run', 'extra', '--', process.execPath, '-e', '0'], env).status, 2);
    assert.equal(runSync(['config', 'show', 'extra'], env).status, 2);
    assert.equal(runSync(['wait', '--when-free-lt', '256GB', '--timeout', '5s'], env).status, 2);

    // R5-4 security mutation killer: status --json MUST strip external process `cmd` (no secret arg leakage)
    const secretEnv = mockEnv(dir, {
      ...sparkSnap,
      processes: [{ pid: 9001, name: 'python3', cmd: 'python3 train.py --api-key TOP_SECRET_KEY', vramBytes: 2 * GiB }],
    });
    const stSec = runSync(['status', '--json'], secretEnv);
    assert.equal(stSec.status, 0, stSec.stderr);
    assert.equal(stSec.stdout.includes('TOP_SECRET_KEY'), false, 'status --json leaked external process cmd');
    assert.equal(JSON.parse(stSec.stdout).snapshot.processes[0].cmd, undefined);

    // Broken config file still allows `config path` and `config reset`
    fs.writeFileSync(env.GPU_GUARD_CONFIG, '{corrupt', 'utf8');
    const brokenPath = runSync(['config', 'path'], env);
    assert.equal(brokenPath.status, 0);
    assert.equal(brokenPath.stdout.trim(), env.GPU_GUARD_CONFIG);
    assert.equal(runSync(['config', 'reset'], env).status, 0);
    assert.equal(runSync(['config', 'show'], env).status, 0);

    // doctor --apply succeeds on real backend, refuses on ram-fallback
    assert.equal(runSync(['doctor', '--apply', '--json'], env).status, 0);
    const fbEnv = mockEnv(dir, { ...sparkSnap, backend: 'ram-fallback', errors: ['No GPU probe succeeded'] });
    const fbDoc = runSync(['doctor', '--apply'], fbEnv);
    assert.equal(fbDoc.status, 2);
    assert.match(fbDoc.stderr, /Refusing to apply/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('R3-2 & R3-3 Windows security: run blocks CWD cmd.exe hijack (Node 20+) WITHOUT breaking child local.bat / call', { skip: process.platform !== 'win32' }, () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-cwd-'));
  try {
    // Plant node.exe disguised as cmd.exe in CWD AND create local.bat calling helper.bat in CWD
    fs.copyFileSync(process.execPath, path.join(dir, 'cmd.exe'));
    fs.writeFileSync(path.join(dir, 'helper.bat'), '@echo HELPER_OK\r\n', 'utf8');
    fs.writeFileSync(path.join(dir, 'local.bat'), '@echo LOCAL_OK\r\n@call helper.bat\r\n', 'utf8');
    const snap = { pool: 'dedicated', memory: { totalBytes: 32 * GiB, usedBytes: 1 * GiB, freeBytes: 31 * GiB }, ram: { totalBytes: 64 * GiB, usedBytes: 16 * GiB, freeBytes: 48 * GiB } };
    const env = mockEnv(dir, snap);
    delete env.NoDefaultCurrentDirectoryInExePath;

    // 1. Bare `cmd.exe` MUST resolve to System32\cmd.exe (NOT CWD node.exe) AND execute CWD local.bat + call helper.bat!
    const realCmd = runSync(['run', '--name', 'safe-cmd', '--', 'cmd.exe', '/d', '/c', 'local.bat'], env, { cwd: dir });
    assert.equal(realCmd.status, 0, `cmd.exe hijacked or child local.bat broke! stderr=${realCmd.stderr} stdout=${realCmd.stdout}`);
    assert.match(realCmd.stdout, /LOCAL_OK/);
    assert.match(realCmd.stdout, /HELPER_OK/);

    // 2. Bare trailing-space .cmd is blocked with exit 2
    const spaceCmd = runSync(['run', '--name', 'space-cmd', '--', 'local.bat '], env, { cwd: dir });
    assert.equal(spaceCmd.status, 2);
    assert.match(spaceCmd.stderr, /Direct \.cmd\/\.bat execution is disabled/);

    // 3. Read-only status with no state dir does not create it
    const roState = path.join(dir, 'ro-state');
    const stRes = runSync(['status', '--json'], { ...env, GPU_GUARD_STATE_DIR: roState }, { cwd: dir });
    assert.ok(stRes.status === 0 || stRes.status === 10, stRes.stderr);
    assert.equal(fs.existsSync(roState), false);

    // 4. Windows App Execution Alias (e.g. winget.exe in WindowsApps) works when wrapped (no EACCES false not-found)
    const wingetAlias = path.join(process.env.LOCALAPPDATA || '', 'Microsoft', 'WindowsApps', 'winget.exe');
    let hasWingetAlias = false;
    try { fs.lstatSync(wingetAlias); hasWingetAlias = true; } catch {}
    if (hasWingetAlias) {
      const wg = runSync(['run', '--name', 'alias-check', '--', 'winget', '--version'], env, { cwd: dir });
      assert.equal(wg.status, 0, `Windows App Execution Alias failed: stderr=${wg.stderr} stdout=${wg.stdout}`);
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('B1, R4-1, R4-2 & R7-1 E2E: fail-safe reservation enforcement blocks all mixed unbudgeted/budgeted overcommits', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-b1-e2e-'));
  const snapFile = path.join(dir, 'snap.json');
  const aReady = path.join(dir, 'a.ready');
  const bReady = path.join(dir, 'b.ready');
  const stopA = path.join(dir, 'stop.a');
  const stopB = path.join(dir, 'stop.b');
  const managed = [];
  const writeSnap = (usedGiB, processes = []) => fs.writeFileSync(snapFile, JSON.stringify({
    pool: 'dedicated',
    gpuName: 'Test 32GB GPU',
    memory: { totalBytes: 32 * GiB, usedBytes: usedGiB * GiB, freeBytes: (32 - usedGiB) * GiB },
    ram: { totalBytes: 64 * GiB, usedBytes: 16 * GiB, freeBytes: 48 * GiB },
    processes,
  }));
  const waitForFile = async (f, ms = 5000) => {
    const end = Date.now() + ms;
    while (!fs.existsSync(f)) {
      if (Date.now() > end) throw new Error(`Timed out waiting for ${f}`);
      await new Promise((r) => setTimeout(r, 40));
    }
  };
  const holderScript = `
    const fs = require('node:fs');
    const [ready, stop] = process.argv.slice(1);
    fs.writeFileSync(ready, String(process.pid));
    const t = setInterval(() => { if (fs.existsSync(stop)) { clearInterval(t); process.exit(0); } }, 40);
  `;
  const grandchildHolderScript = `
    const { spawn } = require('node:child_process');
    const fs = require('node:fs');
    const [ready, stop] = process.argv.slice(1);
    const gc = spawn(process.execPath, ['-e', 'const fs=require("fs"); setInterval(()=>{ if (fs.existsSync(process.argv[1])) process.exit(0); }, 40);', stop], { stdio: 'ignore' });
    fs.writeFileSync(ready, String(gc.pid));
    gc.on('exit', () => process.exit(0));
  `;

  try {
    writeSnap(1);
    const env = {
      ...process.env,
      GPU_GUARD_CONFIG: path.join(dir, 'config.json'),
      GPU_GUARD_STATE_DIR: path.join(dir, 'state'),
      GPU_GUARD_MOCK_SNAPSHOT: `@${snapFile}`,
    };
    runSync(['config', 'set', '--when-free-lt', '4GB', '--warmup', '200ms', '--poll', '200ms', '--comfyui', 'off', '--ollama', 'off'], env);

    // 1. Start unbudgeted job A at 1GB baseline, then A grows to 3GB (2GB loaded)
    const pA = spawnManaged(['run', '--name', 'A', '--', process.execPath, '-e', holderScript, aReady, stopA], env);
    managed.push(pA);
    await waitForFile(aReady);
    await new Promise((r) => setTimeout(r, 260));
    writeSnap(3);

    // 2. Start budgeted job B (--need 10GB) with a real OS grandchild worker at 3GB, THEN A grows to 16GB (R4-1!)
    const pB = spawnManaged(['run', '--name', 'B', '--need', '10GB', '--', process.execPath, '-e', grandchildHolderScript, bReady, stopB], env);
    managed.push(pB);
    await waitForFile(bReady);
    const bGrandchildPid = Number(fs.readFileSync(bReady, 'utf8'));
    writeSnap(16);

    // 3. R4-1 check: A's growth MUST NOT erase B's 10GB pending reservation!
    const stBare = runSync(['status', '--json'], env);
    assert.equal(stBare.status, 10, stBare.stderr);
    const parsed = JSON.parse(stBare.stdout);
    assert.equal(parsed.effective.effectiveUsedBytes, 26 * GiB);
    assert.equal(parsed.effective.pendingReservedBytes, 10 * GiB);
    assert.equal(runSync(['status', '--need', '1GB', '--json'], env).status, 0);
    const cBlocked = runSync(['run', '--name', 'C', '--need', '10GB', '--timeout', '600ms', '--', process.execPath, '-e', 'console.log("C-RAN")'], env);
    assert.equal(cBlocked.status, 11, `Job C overcommitted! stdout=${cBlocked.stdout} stderr=${cBlocked.stderr}`);
    assert.equal(cBlocked.stdout.includes('C-RAN'), false);

    // 4. R3-1 check: unbudgeted job cannot sneak in while B's 10GB reservation is still pending
    const unbudBlocked = runSync(['run', '--name', 'U', '--timeout', '500ms', '--', process.execPath, '-e', 'console.log("U-RAN")'], env);
    assert.equal(unbudBlocked.status, 11);

    // 5. --unload skips while other leases remain active
    const dReady = path.join(dir, 'd.ready');
    const rD = await spawnAsync(['run', '--name', 'D', '--need', '1GB', '--unload', '--', process.execPath, '-e', 'const fs=require("fs");fs.writeFileSync(process.argv[1],"1");', dReady], env);
    assert.equal(rD.status, 0, rD.stderr);
    assert.match(rD.stderr, /skipping --unload: 2 other active lease\(s\) still running/);

    // 6. R4-3 real OS grandchild attribution after A exits: snapshot gives ONLY live grandchild pid (NO ppid field!)
    //    gpu-guard MUST probe the real OS process tree, attribute 10GB to B (pending=0), and admit C!
    fs.writeFileSync(stopA, '1');
    const rA = await pA.done;
    assert.equal(rA.status, 0, rA.stderr);
    writeSnap(11, [{ pid: bGrandchildPid, name: 'python', vramBytes: 10 * GiB }]);

    const stAfterA = JSON.parse(runSync(['status', '--json'], env).stdout);
    assert.equal(stAfterA.effective.pendingReservedBytes, 0);
    assert.equal(stAfterA.effective.effectiveFreeBytes, 21 * GiB);

    const cAdmitted = runSync(['run', '--name', 'C', '--need', '10GB', '--timeout', '2s', '--', process.execPath, '-e', 'console.log("C-ADMITTED")'], env);
    assert.equal(cAdmitted.status, 0, cAdmitted.stderr);
    assert.match(cAdmitted.stdout, /C-ADMITTED/);

    fs.writeFileSync(stopB, '1');
    const rB = await pB.done;
    assert.equal(rB.status, 0, rB.stderr);

    // 7. R7-1 E2E (aggregate-only): B2 (--need 12GB) fully loads (2G -> 14G), unbudgeted U2 enters and grows +8G (22G),
    //    then B2 unloads between stages (10G) -> full 12GB reservation MUST be preserved so C2 (--need 8GB) is BLOCKED (2+8+12+8=30G, 2G free < 4G)!
    //    Once U2 exits and B2 reloads (14G), pending returns to 0!
    const b2Ready = path.join(dir, 'b2.ready');
    const a2Ready = path.join(dir, 'a2.ready');
    const stopB2 = path.join(dir, 'stop.b2');
    const stopA2 = path.join(dir, 'stop.a2');
    writeSnap(2);
    const pB2 = spawnManaged(['run', '--name', 'B2', '--need', '12GB', '--', process.execPath, '-e', holderScript, b2Ready, stopB2], env);
    managed.push(pB2);
    await waitForFile(b2Ready);
    writeSnap(14); // B2 finished loading 12GB

    const pA2 = spawnManaged(['run', '--name', 'A2', '--', process.execPath, '-e', holderScript, a2Ready, stopA2], env);
    managed.push(pA2);
    await waitForFile(a2Ready);
    await new Promise((r) => setTimeout(r, 260)); // warmup passes
    writeSnap(22); // A2 loaded 8GB
    writeSnap(10); // B2 unloaded 12GB between stages while A2 still holds 8GB

    const stR71 = JSON.parse(runSync(['status', '--json'], env).stdout);
    assert.equal(stR71.effective.pendingReservedBytes, 12 * GiB);
    assert.equal(stR71.effective.effectiveUsedBytes, 22 * GiB);
    const c2Blocked = runSync(['run', '--name', 'C2', '--need', '8GB', '--timeout', '500ms', '--', process.execPath, '-e', 'console.log("C2-RAN")'], env);
    assert.equal(c2Blocked.status, 11, `R7-1 overcommitted! stdout=${c2Blocked.stdout} stderr=${c2Blocked.stderr}`);
    assert.equal(c2Blocked.stdout.includes('C2-RAN'), false);

    // Once unbudgeted A2 exits and B2 holds its 12GB (14G measured), pure --need aggregate pending returns to 0
    fs.writeFileSync(stopA2, '1');
    assert.equal((await pA2.done).status, 0);
    writeSnap(14);
    const stAfterU2 = runSync(['status', '--json'], env);
    assert.equal(stAfterU2.status, 0, stAfterU2.stderr);
    assert.equal(JSON.parse(stAfterU2.stdout).effective.pendingReservedBytes, 0);

    fs.writeFileSync(stopB2, '1');
    assert.equal((await pB2.done).status, 0);

    // 8. Real R4-2 E2E: unbudgeted A3 alive while external app adds +5G -> B3 (--need 6GB) enters at 21G -> A3 exits leaving 6G ->
    //    baseline MUST NOT drop to 1G, keeping 6G pending and BLOCKING C3 (--need 21GB) against 33GB/32GB overcommit!
    const a3Ready = path.join(dir, 'a3.ready');
    const b3Ready = path.join(dir, 'b3.ready');
    const stopA3 = path.join(dir, 'stop.a3');
    const stopB3 = path.join(dir, 'stop.b3');
    writeSnap(1);
    const pA3 = spawnManaged(['run', '--name', 'A3', '--', process.execPath, '-e', holderScript, a3Ready, stopA3], env);
    managed.push(pA3);
    await waitForFile(a3Ready);
    await new Promise((r) => setTimeout(r, 260));
    writeSnap(21); // A3 (15G) + external (+5G) + desktop (1G)
    const pB3 = spawnManaged(['run', '--name', 'B3', '--need', '6GB', '--', process.execPath, '-e', holderScript, b3Ready, stopB3], env);
    managed.push(pB3);
    await waitForFile(b3Ready);
    fs.writeFileSync(stopA3, '1');
    assert.equal((await pA3.done).status, 0);
    writeSnap(6); // A3 exited (-15G), external (+5G) + desktop (1G) remain; B3 still at 0B!
    const stR42 = JSON.parse(runSync(['status', '--json'], env).stdout);
    assert.equal(stR42.effective.pendingReservedBytes, 6 * GiB);
    const c3Blocked = runSync(['run', '--name', 'C3', '--need', '21GB', '--timeout', '500ms', '--', process.execPath, '-e', 'console.log("C3-RAN")'], env);
    assert.equal(c3Blocked.status, 11, `R4-2 overcommitted! stdout=${c3Blocked.stdout} stderr=${c3Blocked.stderr}`);
    assert.equal(c3Blocked.stdout.includes('C3-RAN'), false);
    fs.writeFileSync(stopB3, '1');
    assert.equal((await pB3.done).status, 0);
  } finally {
    try { fs.writeFileSync(stopA, '1'); } catch {}
    try { fs.writeFileSync(stopB, '1'); } catch {}
    try { fs.writeFileSync(path.join(dir, 'stop.a2'), '1'); } catch {}
    try { fs.writeFileSync(path.join(dir, 'stop.b2'), '1'); } catch {}
    try { fs.writeFileSync(path.join(dir, 'stop.a3'), '1'); } catch {}
    try { fs.writeFileSync(path.join(dir, 'stop.b3'), '1'); } catch {}
    for (const m of managed) { try { m.child.kill(); } catch {} }
    await Promise.allSettled(managed.map((m) => m.done));
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('release --unload skips adapter unload while another active lease remains and unloads when last lease exits', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-rel-unload-'));
  let freeHits = 0;
  const srv = await new Promise((resolve) => {
    const s = http.createServer((req, res) => {
      res.setHeader('Content-Type', 'application/json');
      if (req.url === '/queue') res.end(JSON.stringify({ queue_running: [], queue_pending: [] }));
      else if (req.url === '/free' && req.method === 'POST') { freeHits++; res.end(JSON.stringify({ ok: true })); }
      else { res.statusCode = 404; res.end(); }
    });
    s.listen(0, '127.0.0.1', () => resolve({ s, url: `http://127.0.0.1:${s.address().port}` }));
  });
  const holder1 = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' });
  const holder2 = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' });
  try {
    const snap = { pool: 'dedicated', memory: { totalBytes: 32 * GiB, usedBytes: 1 * GiB, freeBytes: 31 * GiB }, ram: { totalBytes: 64 * GiB, usedBytes: 16 * GiB, freeBytes: 48 * GiB } };
    const env = mockEnv(dir, snap);
    assert.equal((await spawnAsync(['config', 'set', '--when-free-lt', '4GB', '--comfyui', 'on', '--comfyui-url', srv.url, '--ollama', 'off'], env)).status, 0);
    assert.equal((await spawnAsync(['acquire', '--name', 'h1', '--pid', String(holder1.pid), '--need', '4GB'], env)).status, 0);
    assert.equal((await spawnAsync(['acquire', '--name', 'h2', '--pid', String(holder2.pid), '--need', '4GB'], env)).status, 0);

    const rel1 = await spawnAsync(['release', '--pid', String(holder1.pid), '--unload'], env);
    assert.equal(rel1.status, 0, rel1.stderr);
    const out1 = JSON.parse(rel1.stdout);
    assert.equal(out1.remainingLeases, 1);
    assert.ok(out1.unloadSkipped);
    assert.equal(freeHits, 0, 'Must NOT unload adapter while holder2 lease is still active');

    const rel2 = await spawnAsync(['release', '--pid', String(holder2.pid), '--unload'], env);
    assert.equal(rel2.status, 0, rel2.stderr);
    assert.equal(freeHits, 1, 'Must unload adapter when last active lease is released');
  } finally {
    try { holder1.kill(); } catch {}
    try { holder2.kill(); } catch {}
    srv.s.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('P0-2 security: Windows rejects direct .cmd/.bat execution without shell injection', { skip: process.platform !== 'win32' }, () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-cmd-'));
  try {
    const bat = path.join(dir, 'test.cmd');
    fs.writeFileSync(bat, '@echo %*\r\n', 'utf8');
    const snap = { pool: 'dedicated', memory: { totalBytes: 32 * GiB, usedBytes: 1 * GiB, freeBytes: 31 * GiB }, ram: { totalBytes: 64 * GiB, usedBytes: 16 * GiB, freeBytes: 48 * GiB } };
    const res = runSync(['run', '--name', 'bad', '--', bat, 'x&ver'], mockEnv(dir, snap));
    assert.equal(res.status, 2);
    assert.match(res.stderr, /Direct \.cmd\/\.bat execution is disabled/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('P0-4 E2E: two 20GB jobs on a 32GB GPU NEVER overlap even after warmup expires', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-e2e-cold-'));
  const logFile = path.join(dir, 'events.jsonl');
  try {
    const snap = {
      pool: 'dedicated',
      gpuName: 'Test 32GB GPU',
      memory: { totalBytes: 32 * GiB, usedBytes: 1 * GiB, freeBytes: 31 * GiB },
      ram: { totalBytes: 64 * GiB, usedBytes: 16 * GiB, freeBytes: 48 * GiB },
      processes: [],
    };
    const env = mockEnv(dir, snap);
    // Very short warmup (200ms) while job runs for 900ms with mock VRAM still at 1GB:
    // Previously job 2 would sneak in after 200ms and overlap for 700ms!
    runSync(['config', 'set', '--when-free-lt', '10GB', '--warmup', '200ms', '--poll', '200ms', '--comfyui', 'off', '--ollama', 'off'], env);

    const workerCode = `
      const fs = require('node:fs');
      const [id, file] = process.argv.slice(1);
      const start = Date.now();
      setTimeout(() => { fs.appendFileSync(file, JSON.stringify({ id, start, end: Date.now() }) + '\\n'); }, 900);
    `;
    const [r1, r2] = await Promise.all([
      spawnAsync(['run', '--name', 'big1', '--need', '20GB', '--', process.execPath, '-e', workerCode, 'big1', logFile], env),
      spawnAsync(['run', '--name', 'big2', '--need', '20GB', '--', process.execPath, '-e', workerCode, 'big2', logFile], env),
    ]);
    assert.equal(r1.status, 0, r1.stderr);
    assert.equal(r2.status, 0, r2.stderr);

    const intervals = fs.readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).sort((a, b) => a.start - b.start);
    assert.equal(intervals.length, 2);
    assert.ok(intervals[1].start >= intervals[0].end - 30, `20GB jobs overlapped on 32GB GPU: ${JSON.stringify(intervals)}`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('P1-3 E2E: nested gpu-guard run in threshold mode does not deadlock even with a queued waiter', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-e2e-nested-thr-'));
  try {
    const snap = {
      pool: 'dedicated',
      memory: { totalBytes: 32 * GiB, usedBytes: 2 * GiB, freeBytes: 30 * GiB },
      ram: { totalBytes: 64 * GiB, usedBytes: 16 * GiB, freeBytes: 48 * GiB },
    };
    const env = mockEnv(dir, snap);
    runSync(['config', 'set', '--when-free-lt', '10GB', '--poll', '200ms', '--comfyui', 'off', '--ollama', 'off'], env);

    const outer = runSync([
      'run', '--name', 'outer', '--need', '18GB', '--timeout', '4s', '--',
      process.execPath, BIN, 'run', '--name', 'inner', '--need', '18GB', '--timeout', '3s', '--',
      process.execPath, '-e', 'console.log("threshold-nested-ok")',
    ], env);
    assert.equal(outer.status, 0, outer.stderr);
    assert.match(outer.stdout, /threshold-nested-ok/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('P1-4 & P1-2 E2E: acquire rejects dead PID and impossible --need fails fast without waiting', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-e2e-acq-'));
  try {
    const snap = {
      pool: 'dedicated',
      memory: { totalBytes: 16 * GiB, usedBytes: 1 * GiB, freeBytes: 15 * GiB },
      ram: { totalBytes: 32 * GiB, usedBytes: 8 * GiB, freeBytes: 24 * GiB },
    };
    const env = mockEnv(dir, snap);

    const deadChild = spawnSync(process.execPath, ['-e', 'process.exit(0)']);
    const badPid = runSync(['acquire', '--name', 'ghost', '--pid', String(deadChild.pid)], env);
    assert.equal(badPid.status, 2);
    assert.match(badPid.stderr, /not running/);

    const impossible = runSync(['run', '--name', 'huge', '--need', '32GB', '--timeout', '10s', '--', process.execPath, '-e', '0'], env);
    assert.equal(impossible.status, 2);
    assert.match(impossible.stderr, /exceeds total device memory/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('P1-5 E2E: hook fails open on broken config and skips probe on non-GPU commands', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-e2e-hook-'));
  try {
    const brokenCfg = path.join(dir, 'broken.json');
    fs.writeFileSync(brokenCfg, '{not-valid-json', 'utf8');
    const brokenEnv = { ...process.env, GPU_GUARD_CONFIG: brokenCfg, GPU_GUARD_MODE: 'bogus' };
    const lsPayload = JSON.stringify({ hook_event_name: 'PreToolUse', tool_name: 'Bash', tool_input: { command: 'git status' } });

    const start = Date.now();
    const res = runSync(['hook', '--harness', 'claude'], brokenEnv, { input: lsPayload });
    const elapsed = Date.now() - start;
    assert.equal(res.status, 0, res.stderr);
    assert.ok(elapsed < 1500, `Hook took too long on non-GPU command: ${elapsed}ms`);

    // R5-4 hot-path mutation killer: non-GPU command MUST return before probing (even with broken mock snapshot -> zero fail-open warning!)
    const hotPathEnv = { ...process.env, GPU_GUARD_CONFIG: path.join(dir, 'valid.json'), GPU_GUARD_STATE_DIR: path.join(dir, 'state'), GPU_GUARD_MOCK_SNAPSHOT: '{BROKEN_MOCK' };
    const hotRes = runSync(['hook', '--harness', 'claude'], hotPathEnv, { input: lsPayload });
    assert.equal(hotRes.status, 0);
    assert.equal(hotRes.stderr, '', `Hot path probed hardware on non-GPU command! stderr=${hotRes.stderr}`);

    // Valid guarded config denies bypass attempt `cd gpu-guard && ollama run ...`
    const snap = { pool: 'dedicated', memory: { totalBytes: 32 * GiB, usedBytes: 26 * GiB, freeBytes: 6 * GiB }, ram: { totalBytes: 64 * GiB, usedBytes: 16 * GiB, freeBytes: 48 * GiB } };
    const env = mockEnv(dir, snap);
    runSync(['config', 'set', '--when-free-lt', '12GB', '--comfyui', 'off', '--ollama', 'off'], env);
    const bypassPayload = JSON.stringify({ hook_event_name: 'PreToolUse', tool_name: 'Bash', tool_input: { command: 'cd /repo/gpu-guard && ollama run qwen2.5:32b' } });
    const claudeDeny = runSync(['hook', '--harness', 'claude'], env, { input: bypassPayload });
    assert.equal(claudeDeny.status, 0);
    assert.equal(JSON.parse(claudeDeny.stdout).hookSpecificOutput.permissionDecision, 'deny');
    assert.equal(runSync(['hook', '--harness', 'codex'], env, { input: bypassPayload }).status, 2);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('E2E multi-process threshold mode runs 2 budgeted jobs in parallel and queues the 3rd until space frees', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-e2e-par-'));
  const logFile = path.join(dir, 'events.jsonl');
  try {
    const snap = {
      pool: 'dedicated',
      gpuName: 'Test 32GB GPU',
      memory: { totalBytes: 32 * GiB, usedBytes: 2 * GiB, freeBytes: 30 * GiB },
      ram: { totalBytes: 64 * GiB, usedBytes: 16 * GiB, freeBytes: 48 * GiB },
      processes: [],
    };
    const env = mockEnv(dir, snap);
    runSync(['config', 'set', '--when-free-lt', '12GB', '--poll', '200ms', '--comfyui', 'off', '--ollama', 'off'], env);

    const workerCode = `
      const fs = require('node:fs');
      const [id, file] = process.argv.slice(1);
      const start = Date.now();
      setTimeout(() => { fs.appendFileSync(file, JSON.stringify({ id, start, end: Date.now() }) + '\\n'); }, 550);
    `;
    const results = await Promise.all([
      spawnAsync(['run', '--name', 'p1', '--need', '8GB', '--', process.execPath, '-e', workerCode, 'p1', logFile], env),
      spawnAsync(['run', '--name', 'p2', '--need', '8GB', '--', process.execPath, '-e', workerCode, 'p2', logFile], env),
      spawnAsync(['run', '--name', 'p3', '--need', '8GB', '--', process.execPath, '-e', workerCode, 'p3', logFile], env),
    ]);
    for (const r of results) assert.equal(r.status, 0, r.stderr);

    const intervals = fs.readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l)).sort((a, b) => a.start - b.start);
    assert.equal(intervals.length, 3);
    assert.ok(intervals[1].start < intervals[0].end, `Expected p1 & p2 concurrent: ${JSON.stringify(intervals)}`);
    assert.ok(intervals[2].start >= Math.min(intervals[0].end, intervals[1].end) - 30, `Expected 3rd job queued: ${JSON.stringify(intervals)}`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
