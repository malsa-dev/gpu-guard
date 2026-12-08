import { execFile as execFileCb } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { promisify } from 'node:util';

export const execFileAsync = promisify(execFileCb);

function getEnvCI(env, key) {
  if (!env) return '';
  if (env[key] !== undefined) return String(env[key]);
  const lower = key.toLowerCase();
  for (const [k, v] of Object.entries(env)) {
    if (k.toLowerCase() === lower && v !== undefined) return String(v);
  }
  return '';
}

function isFile(p) {
  try {
    return fs.statSync(p).isFile();
  } catch (err) {
    // Windows App Execution Aliases (e.g. winget.exe, Store python.exe) are NTFS
    // IO_REPARSE_TAG_APPEXECLINK reparse points where statSync throws EACCES/EPERM
    // while lstatSync succeeds as a non-directory reparse point / symlink.
    if (err && (err.code === 'EACCES' || err.code === 'EPERM')) {
      try {
        const lst = fs.lstatSync(p);
        return !lst.isDirectory() && (lst.isFile() || lst.isSymbolicLink());
      } catch {
        return false;
      }
    }
    return false;
  }
}

export function resolveTrustedBinary(name, { platform = process.platform, env = process.env, exists = fs.existsSync } = {}) {
  if (platform === 'win32') {
    const sysRoot = getEnvCI(env, 'SystemRoot') || getEnvCI(env, 'WINDIR') || 'C:\\Windows';
    const sys32 = path.win32.join(sysRoot, 'System32');
    const progFiles = getEnvCI(env, 'ProgramFiles') || 'C:\\Program Files';
    const known = {
      'reg': [path.win32.join(sys32, 'reg.exe')],
      'typeperf': [path.win32.join(sys32, 'typeperf.exe')],
      'cmd.exe': [path.win32.join(sys32, 'cmd.exe')],
      'powershell.exe': [path.win32.join(sys32, 'WindowsPowerShell', 'v1.0', 'powershell.exe')],
      'nvidia-smi': [
        path.win32.join(sys32, 'nvidia-smi.exe'),
        path.win32.join(progFiles, 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe'),
      ],
    };
    const candidates = known[name.toLowerCase()];
    if (!candidates) return null;
    return candidates.find((p) => exists(p)) || null;
  }

  const posixKnown = {
    'nvidia-smi': ['/usr/bin/nvidia-smi', '/usr/local/bin/nvidia-smi'],
    'rocm-smi': ['/opt/rocm/bin/rocm-smi', '/usr/bin/rocm-smi'],
    'sysctl': ['/usr/sbin/sysctl', '/sbin/sysctl'],
    'vm_stat': ['/usr/bin/vm_stat'],
    'ps': ['/bin/ps', '/usr/bin/ps'],
    '/bin/sh': ['/bin/sh'],
  };
  const candidates = posixKnown[name];
  if (candidates) {
    const hit = candidates.find((p) => exists(p));
    if (hit) return hit;
  }
  return name;
}

// Resolve a wrapped command on Windows without relying on libuv/SearchPath CWD lookup
// (works identically across Node 20/22/24/26 without mutating child process env).
export function resolveWindowsRunTarget(exe, { env = process.env, checkFile = isFile } = {}) {
  const raw = String(exe || '');
  const cleanTail = raw.trim().replace(/[. ]+$/, '');
  if (!cleanTail) return { kind: 'not-found', exe: raw };
  if (/\.(?:cmd|bat)$/i.test(cleanTail)) return { kind: 'blocked-batch', exe: raw, path: cleanTail };

  const pathExts = (getEnvCI(env, 'PATHEXT') || '.COM;.EXE;.BAT;.CMD').split(';').map((e) => e.trim().toLowerCase()).filter(Boolean);
  const hasKnownExt = pathExts.some((ext) => cleanTail.toLowerCase().endsWith(ext.toLowerCase()));

  // Explicit relative or absolute path: honor user intent directly (never search PATH)
  if (/[\\/]/.test(raw) || /^[A-Za-z]:/.test(raw)) {
    if (checkFile(raw)) return { kind: 'ok', path: raw };
    if (checkFile(cleanTail)) return { kind: 'ok', path: cleanTail };
    if (!hasKnownExt) {
      for (const ext of pathExts) {
        const cand = `${cleanTail}${ext}`;
        if (!checkFile(cand)) continue;
        if (/^\.(?:cmd|bat)$/i.test(ext)) return { kind: 'blocked-batch', exe: raw, path: cand };
        return { kind: 'ok', path: cand };
      }
    }
    return { kind: 'not-found', exe: raw };
  }

  // Bare command name: search strictly absolute directories in PATH (never CWD)
  const pathDirs = getEnvCI(env, 'PATH')
    .split(';')
    .map((d) => d.trim().replace(/^"+|"+$/g, ''))
    .filter((d) => d && path.win32.isAbsolute(d));
  const exts = hasKnownExt ? [''] : [...pathExts, ''];

  for (const dir of pathDirs) {
    for (const ext of exts) {
      const cand = path.win32.join(dir, `${cleanTail}${ext}`);
      if (!checkFile(cand)) continue;
      if (/\.(?:cmd|bat)$/i.test(cand)) return { kind: 'blocked-batch', exe: raw, path: cand };
      return { kind: 'ok', path: cand };
    }
  }
  return { kind: 'not-found', exe: raw };
}

export async function execTrusted(name, args, timeout = 8000, opts = {}) {
  const bin = resolveTrustedBinary(name, opts);
  if (!bin) return null;
  try {
    const { stdout } = await execFileAsync(bin, args, {
      timeout,
      windowsHide: true,
      maxBuffer: 8 * 1024 * 1024,
      env: opts.env || process.env,
    });
    return stdout;
  } catch {
    return null;
  }
}
