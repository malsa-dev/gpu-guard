import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const COORDINATOR_STALE_MS = 15_000;
const RETRY_CODES = new Set(['EEXIST', 'EPERM', 'EBUSY', 'EACCES']);
const unlinkQuiet = (p) => { try { fs.unlinkSync(p); } catch {} };
const sleepSync = (ms) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);

function readJsonResult(p) {
  try {
    return { ok: true, data: JSON.parse(fs.readFileSync(p, 'utf8')) };
  } catch (err) {
    return { ok: false, code: err.code || 'PARSE' };
  }
}

export function getPidStartToken(pid, platform = process.platform) {
  if (platform !== 'linux') return null;
  try {
    const stat = fs.readFileSync(`/proc/${pid}/stat`, 'utf8');
    const end = stat.lastIndexOf(')');
    return end === -1 ? null : (stat.slice(end + 2).split(' ')[19] || null);
  } catch {
    return null;
  }
}

export function isPidAlive(pid, expectedStart = null, platform = process.platform) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
  } catch (err) {
    if (err.code !== 'EPERM') return false;
  }
  if (expectedStart && platform === 'linux') {
    const actual = getPidStartToken(pid, platform);
    if (actual && actual !== expectedStart) return false;
  }
  return true;
}

export function writeJsonAtomic(filePath, data, { retryMs = 5000 } = {}) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true, mode: 0o700 });
  const tmp = `${filePath}.${process.pid}.${crypto.randomBytes(4).toString('hex')}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data), { encoding: 'utf8', mode: 0o600 });
  const deadline = Date.now() + retryMs;
  let attempts = 0;
  try {
    while (true) {
      try {
        fs.renameSync(tmp, filePath);
        return;
      } catch (err) {
        if (!RETRY_CODES.has(err.code) || Date.now() >= deadline) throw err;
        attempts++;
        // Spin briefly before sleeping so we catch the microsecond gap between tight Windows file reads
        if (attempts > 8) sleepSync(1 + (crypto.randomBytes(1)[0] % 5));
      }
    }
  } catch (err) {
    unlinkQuiet(tmp);
    throw err;
  }
}

function linkAtomicFile(targetPath, data) {
  const tmp = `${targetPath}.${process.pid}.${crypto.randomBytes(4).toString('hex')}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data), { encoding: 'utf8', mode: 0o600 });
  try {
    fs.linkSync(tmp, targetPath);
    return { ok: true };
  } catch (err) {
    return { ok: false, err };
  } finally {
    unlinkQuiet(tmp);
  }
}

export function verifyStateDir(dirPath, { create = true, platform = process.platform } = {}) {
  const root = path.resolve(dirPath);
  if (!fs.existsSync(root)) {
    if (!create) return false;
    fs.mkdirSync(root, { recursive: true, mode: 0o700 });
  }
  const st = fs.lstatSync(root);
  if (st.isSymbolicLink() || !st.isDirectory()) {
    throw new Error(`Unsafe gpu-guard state directory (symlink or non-directory): ${root}`);
  }
  if (platform !== 'win32' && typeof process.getuid === 'function') {
    const uid = process.getuid();
    if (st.uid !== uid) {
      throw new Error(`Unsafe gpu-guard state directory owned by uid ${st.uid}, expected ${uid}: ${root}`);
    }
    if ((st.mode & 0o022) !== 0) {
      try { fs.chmodSync(root, 0o700); } catch {}
    }
  }
  return true;
}

export class StateStore {
  constructor(stateDir, { platform = process.platform, isAlive = isPidAlive, now = () => Date.now() } = {}) {
    this.root = path.resolve(stateDir);
    this.leasesDir = path.join(this.root, 'leases');
    this.queueDir = path.join(this.root, 'queue');
    this.lockFile = path.join(this.root, 'coordinator.lock');
    this.reclaimFile = path.join(this.root, 'coordinator.reclaim.lock');
    this.platform = platform;
    this.isAlive = isAlive;
    this.now = now;
  }

  ensureDirs() {
    verifyStateDir(this.root, { create: true, platform: this.platform });
    fs.mkdirSync(this.leasesDir, { recursive: true, mode: 0o700 });
    fs.mkdirSync(this.queueDir, { recursive: true, mode: 0o700 });
  }

  _isLeaseRecordAlive(rec) {
    if (this.isAlive(rec.pid, rec.pidStart, this.platform)) return true;
    if (Number.isInteger(rec.childPid) && rec.childPid > 0 && this.isAlive(rec.childPid, rec.childPidStart, this.platform)) {
      return true;
    }
    return false;
  }

  _isLockStale(rec) {
    if (!rec || !Number.isInteger(rec.pid) || typeof rec.token !== 'string' || !rec.token) return true;
    if (!this.isAlive(rec.pid, rec.pidStart, this.platform)) return true;
    return this.now() - (rec.createdAt || 0) > COORDINATOR_STALE_MS;
  }

  _inspectLockFile(file) {
    const res = readJsonResult(file);
    if (res.ok) {
      const valid = Boolean(res.data && Number.isInteger(res.data.pid) && typeof res.data.token === 'string' && res.data.token);
      if (!valid) return { kind: 'corrupt', token: null };
      return this._isLockStale(res.data)
        ? { kind: 'stale', token: res.data.token }
        : { kind: 'live', token: res.data.token };
    }
    if (res.code === 'ENOENT') return { kind: 'missing', token: null };
    if (res.code === 'PARSE') return { kind: 'corrupt', token: null };
    return { kind: 'transient', token: null };
  }

  _sweepOrphanLockTmps() {
    let names;
    try { names = fs.readdirSync(this.root); } catch { return; }
    const now = this.now();
    for (const name of names) {
      const m = name.match(/^coordinator(?:\.reclaim)?\.lock\.(\d+)\.[0-9a-f]+\.tmp$/);
      if (!m) continue;
      const pid = Number(m[1]);
      const full = path.join(this.root, name);
      if (!this.isAlive(pid, null, this.platform)) {
        unlinkQuiet(full);
        continue;
      }
      try {
        if (now - fs.statSync(full).mtimeMs > 60_000) unlinkQuiet(full);
      } catch {}
    }
  }

  _tryReclaimStaleLock(expectedKind, staleToken) {
    const rec = { pid: process.pid, pidStart: getPidStartToken(process.pid, this.platform), token: crypto.randomBytes(6).toString('hex'), createdAt: this.now() };
    const claim = linkAtomicFile(this.reclaimFile, rec);
    if (!claim.ok) {
      const existing = this._inspectLockFile(this.reclaimFile);
      if (existing.kind === 'stale' || existing.kind === 'corrupt') {
        // Re-verify the exact stale token (or corrupt state) immediately before unlinking to narrow races
        const recheck = this._inspectLockFile(this.reclaimFile);
        if ((existing.kind === 'stale' && recheck.kind === 'stale' && recheck.token === existing.token)
          || (existing.kind === 'corrupt' && recheck.kind === 'corrupt')) {
          unlinkQuiet(this.reclaimFile);
        }
      }
      return false;
    }
    let reclaimed = false;
    try {
      const cur = this._inspectLockFile(this.lockFile);
      if (expectedKind === 'corrupt' && cur.kind === 'corrupt') {
        unlinkQuiet(this.lockFile);
        reclaimed = !fs.existsSync(this.lockFile);
      } else if (expectedKind === 'stale' && cur.kind === 'stale' && cur.token === staleToken) {
        unlinkQuiet(this.lockFile);
        reclaimed = !fs.existsSync(this.lockFile);
      }
      this._sweepOrphanLockTmps();
    } finally {
      if (readJsonResult(this.reclaimFile).data?.token === rec.token) unlinkQuiet(this.reclaimFile);
    }
    return reclaimed;
  }

  withCoordinatorLock(fn, timeoutMs = 8000) {
    this.ensureDirs();
    const deadline = this.now() + timeoutMs;
    const token = crypto.randomBytes(6).toString('hex');
    const rec = { pid: process.pid, pidStart: getPidStartToken(process.pid, this.platform), token, createdAt: this.now() };

    while (true) {
      const linked = linkAtomicFile(this.lockFile, rec);
      if (linked.ok) break;
      const code = linked.err?.code;
      if (!RETRY_CODES.has(code)) throw linked.err;

      if (code === 'EEXIST') {
        const cur = this._inspectLockFile(this.lockFile);
        if (cur.kind === 'stale' || cur.kind === 'corrupt') {
          if (this._tryReclaimStaleLock(cur.kind, cur.token)) {
            if (this.now() < deadline) continue;
          }
        }
      }
      if (this.now() >= deadline) throw new Error('Timed out acquiring gpu-guard coordinator lock');
      sleepSync(5 + (crypto.randomBytes(1)[0] % 16));
    }

    try {
      if ((crypto.randomBytes(1)[0] & 0x0f) === 0) this._sweepOrphanLockTmps();
      return fn();
    } finally {
      if (readJsonResult(this.lockFile).data?.token === token) unlinkQuiet(this.lockFile);
    }
  }

  _listLive(dir, expectedKind, { readonly = false } = {}) {
    if (readonly) {
      if (!verifyStateDir(this.root, { create: false, platform: this.platform }) || !fs.existsSync(dir)) return [];
    } else {
      this.ensureDirs();
    }
    const live = [];
    let names;
    try { names = fs.readdirSync(dir).sort(); } catch { return []; }
    for (const name of names) {
      if (!name.endsWith('.json')) continue;
      const file = path.join(dir, name);
      const res = readJsonResult(file);
      if (!res.ok) continue; // Transient read error or unreadable foreign file: never delete!
      const data = res.data;
      if (!data || data.kind !== expectedKind || `${data.id}.json` !== name || !Number.isInteger(data.pid)) {
        continue; // Foreign JSON file: never touch!
      }
      const alive = expectedKind === 'lease'
        ? this._isLeaseRecordAlive(data)
        : this.isAlive(data.pid, data.pidStart, this.platform);
      if (!alive) {
        if (!readonly) unlinkQuiet(file);
        continue;
      }
      live.push({ file, data });
    }
    return live;
  }

  listLeases(opts = {}) { return this._listLive(this.leasesDir, 'lease', opts).map((e) => e.data); }
  listQueue(opts = {}) { return this._listLive(this.queueDir, 'ticket', opts).map((e, i) => ({ position: i + 1, ...e.data })); }

  _makeId(now, pid) {
    return `${String(now).padStart(16, '0')}-${String(pid).padStart(8, '0')}-${crypto.randomBytes(4).toString('hex')}`;
  }

  createTicket({ name, waiterPid = process.pid, targetPid = process.pid, gpuIndex = 0, needBytes = null }) {
    this.ensureDirs();
    const now = this.now();
    const id = this._makeId(now, waiterPid);
    const ticket = {
      kind: 'ticket', id, name, pid: waiterPid, targetPid, gpuIndex,
      pidStart: getPidStartToken(waiterPid, this.platform),
      needBytes, enqueuedAt: now, since: new Date(now).toISOString(),
    };
    writeJsonAtomic(path.join(this.queueDir, `${id}.json`), ticket);
    return { id, ticket };
  }

  removeTicket(id) { unlinkQuiet(path.join(this.queueDir, `${id}.json`)); }

  updateTicketGpuIndex(id, gpuIndex) {
    const file = path.join(this.queueDir, `${id}.json`);
    const cur = readJsonResult(file);
    if (!cur.ok || cur.data?.kind !== 'ticket' || cur.data.gpuIndex === gpuIndex) return false;
    writeJsonAtomic(file, { ...cur.data, gpuIndex });
    return true;
  }

  queuePosition(ticketId, { gpuIndex = null } = {}) {
    const live = this._listLive(this.queueDir, 'ticket').filter((e) => gpuIndex === null || (e.data.gpuIndex ?? 0) === gpuIndex);
    const idx = live.findIndex((e) => e.data.id === ticketId);
    return idx === -1 ? -1 : idx + 1;
  }

  createLease({ name, pid = process.pid, gpuIndex = 0, pool = null, needBytes = null, baselineUnmanagedBytes = 0, mode = 'exclusive', exclusive = false, warmupMs = 0 }) {
    this.ensureDirs();
    const now = this.now();
    const id = this._makeId(now, pid);
    const lease = {
      kind: 'lease', id, name, pid, childPid: null, gpuIndex, pool,
      pidStart: getPidStartToken(pid, this.platform), childPidStart: null,
      needBytes, baselineUnmanagedBytes, mode, exclusive,
      createdAt: now, childAttachedAt: null,
      warmupUntil: now + Math.max(0, warmupMs), since: new Date(now).toISOString(),
    };
    writeJsonAtomic(path.join(this.leasesDir, `${id}.json`), lease);
    return lease;
  }

  attachChildPid(leaseId, childPid) {
    if (!Number.isInteger(childPid) || childPid <= 0) return false;
    const file = path.join(this.leasesDir, `${leaseId}.json`);
    const cur = readJsonResult(file);
    if (!cur.ok || cur.data?.kind !== 'lease') return false;
    writeJsonAtomic(file, { ...cur.data, childPid, childPidStart: getPidStartToken(childPid, this.platform), childAttachedAt: this.now() });
    return true;
  }

  releaseLeaseById(id) {
    const file = path.join(this.leasesDir, `${id}.json`);
    const existed = fs.existsSync(file);
    unlinkQuiet(file);
    return existed;
  }

  releaseLeasesByPid(pid) {
    let released = 0;
    for (const e of this._listLive(this.leasesDir, 'lease')) {
      if (e.data.pid === pid || e.data.childPid === pid) { unlinkQuiet(e.file); released++; }
    }
    return released;
  }
}

export const parseAncestorLeases = (env = process.env) =>
  new Set(String(env.GPU_GUARD_ANCESTOR_LEASES || '').split(',').map((s) => s.trim()).filter(Boolean));

export function appendAncestorLease(env, leaseId) {
  const s = parseAncestorLeases(env);
  s.add(leaseId);
  return [...s].join(',');
}
