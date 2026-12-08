import { execFileAsync, resolveTrustedBinary } from './exec.mjs';

async function fetchJson(url, opts = {}, timeoutMs = 800, fetchImpl = fetch) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetchImpl(url, { ...opts, signal: ctrl.signal });
    if (!res.ok) return { ok: false, status: res.status };
    const text = await res.text();
    return { ok: true, status: res.status, data: text ? JSON.parse(text) : null };
  } catch (err) {
    return { ok: false, error: err.message };
  } finally {
    clearTimeout(timer);
  }
}

const postJson = (url, body, timeoutMs, fetchImpl) =>
  fetchJson(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }, timeoutMs, fetchImpl);

export async function probeAdapters(config, deps = {}) {
  const fetchImpl = deps.fetch || fetch;
  const timeoutMs = deps.timeoutMs || 800;
  const result = { comfyui: [], ollama: null };

  const comfy = config.adapters?.comfyui;
  if (comfy && comfy.enabled !== 'off') {
    const checks = (comfy.urls || []).map(async (rawUrl) => {
      const base = rawUrl.replace(/\/+$/, '');
      const res = await fetchJson(`${base}/queue`, {}, timeoutMs, fetchImpl);
      if (!res.ok || !res.data) return comfy.enabled === 'on' ? { url: base, reachable: false, running: 0, pending: 0 } : null;
      return {
        url: base,
        reachable: true,
        running: Array.isArray(res.data.queue_running) ? res.data.queue_running.length : 0,
        pending: Array.isArray(res.data.queue_pending) ? res.data.queue_pending.length : 0,
      };
    });
    result.comfyui = (await Promise.all(checks)).filter(Boolean);
  }

  const ollama = config.adapters?.ollama;
  if (ollama && ollama.enabled !== 'off' && ollama.url) {
    const base = ollama.url.replace(/\/+$/, '');
    const res = await fetchJson(`${base}/api/ps`, {}, timeoutMs, fetchImpl);
    if (res.ok && res.data) {
      const models = (Array.isArray(res.data.models) ? res.data.models : []).map((m) => ({
        name: m.name || m.model || 'unknown',
        vramBytes: Number(m.size_vram) || 0,
      }));
      result.ollama = { url: base, reachable: true, models, totalVramBytes: models.reduce((s, m) => s + m.vramBytes, 0) };
    } else if (ollama.enabled === 'on') {
      result.ollama = { url: base, reachable: false, models: [], totalVramBytes: 0 };
    }
  }
  return result;
}

export async function unloadAdapters(config, { force = false, deps = {} } = {}) {
  const fetchImpl = deps.fetch || fetch;
  const timeoutMs = deps.timeoutMs || 4000;
  const actions = [];

  const comfy = config.adapters?.comfyui;
  if (comfy && comfy.enabled !== 'off' && (force || comfy.unloadOnRelease)) {
    for (const rawUrl of comfy.urls || []) {
      const base = rawUrl.replace(/\/+$/, '');
      const res = await postJson(`${base}/free`, { unload_models: true, free_memory: true }, timeoutMs, fetchImpl);
      if (res.ok || comfy.enabled === 'on') actions.push({ adapter: 'comfyui', url: base, unloaded: res.ok });
    }
  }

  const ollama = config.adapters?.ollama;
  if (ollama && ollama.enabled !== 'off' && ollama.url && (force || ollama.unloadOnRelease)) {
    const base = ollama.url.replace(/\/+$/, '');
    const ps = await fetchJson(`${base}/api/ps`, {}, Math.min(timeoutMs, 1200), fetchImpl);
    if (ps.ok && Array.isArray(ps.data?.models)) {
      for (const m of ps.data.models) {
        const model = m.name || m.model;
        if (!model) continue;
        let res = await postJson(`${base}/api/generate`, { model, keep_alive: 0 }, timeoutMs, fetchImpl);
        if (!res.ok && res.status === 400) {
          res = await postJson(`${base}/api/embed`, { model, input: '', keep_alive: 0 }, timeoutMs, fetchImpl);
        }
        actions.push({ adapter: 'ollama', url: base, model, unloaded: res.ok });
      }
    } else if (ollama.enabled === 'on') {
      actions.push({ adapter: 'ollama', url: base, unloaded: false });
    }
  }

  if (config.onRelease) {
    const runShell = deps.runShell || (async (cmd) => {
      if (process.platform === 'win32') {
        const comspec = resolveTrustedBinary('cmd.exe') || 'C:\\Windows\\System32\\cmd.exe';
        await execFileAsync(comspec, ['/d', '/s', '/c', `"${cmd}"`], {
          timeout: 15_000,
          windowsHide: true,
          windowsVerbatimArguments: true,
        });
      } else {
        await execFileAsync('/bin/sh', ['-c', cmd], { timeout: 15_000 });
      }
    });
    try {
      await runShell(config.onRelease);
      actions.push({ adapter: 'onRelease', command: config.onRelease, unloaded: true });
    } catch (err) {
      actions.push({ adapter: 'onRelease', command: config.onRelease, unloaded: false, error: err.message });
    }
  }
  return actions;
}
