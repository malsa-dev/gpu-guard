import assert from 'node:assert/strict';
import http from 'node:http';
import test from 'node:test';
import { DEFAULT_CONFIG, GiB, probeAdapters, unloadAdapters } from '../src/index.mjs';

function startServer(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolve({ server, url: `http://127.0.0.1:${port}` });
    });
  });
}

test('ComfyUI and Ollama adapters probe live HTTP state and unload models (including embed fallback)', async () => {
  const received = [];
  const comfy = await startServer((req, res) => {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      received.push({ srv: 'comfyui', method: req.method, url: req.url, body });
      res.setHeader('Content-Type', 'application/json');
      if (req.url === '/queue') res.end(JSON.stringify({ queue_running: [['job1']], queue_pending: [['job2'], ['job3']] }));
      else if (req.url === '/free' && req.method === 'POST') res.end(JSON.stringify({ ok: true }));
      else { res.statusCode = 404; res.end(); }
    });
  });
  const ollama = await startServer((req, res) => {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      received.push({ srv: 'ollama', method: req.method, url: req.url, body });
      res.setHeader('Content-Type', 'application/json');
      if (req.url === '/api/ps') {
        res.end(JSON.stringify({
          models: [
            { name: 'qwen2.5:14b', size_vram: 9 * GiB },
            { name: 'nomic-embed-text', size_vram: 512 * 1024 ** 2 },
          ],
        }));
      } else if (req.url === '/api/generate' && req.method === 'POST') {
        if (JSON.parse(body).model === 'nomic-embed-text') { res.statusCode = 400; res.end('{}'); }
        else res.end(JSON.stringify({ done: true }));
      } else if (req.url === '/api/embed' && req.method === 'POST') {
        res.end(JSON.stringify({ embeddings: [] }));
      } else { res.statusCode = 404; res.end(); }
    });
  });

  try {
    const config = {
      ...structuredClone(DEFAULT_CONFIG),
      adapters: {
        comfyui: { enabled: 'auto', urls: [comfy.url], unloadOnRelease: true, blockOnQueue: true },
        ollama: { enabled: 'auto', url: ollama.url, unloadOnRelease: true },
      },
    };
    const status = await probeAdapters(config);
    assert.equal(status.comfyui[0].running, 1);
    assert.equal(status.comfyui[0].pending, 2);
    assert.equal(status.ollama.models.length, 2);

    const actions = await unloadAdapters(config);
    assert.equal(actions.length, 3);
    assert.ok(actions.every((a) => a.unloaded === true));
    assert.ok(received.some((r) => r.srv === 'ollama' && r.url === '/api/embed' && JSON.parse(r.body).model === 'nomic-embed-text'));
  } finally {
    comfy.server.close();
    ollama.server.close();
  }
});

test('onRelease preserves quotes and accurately surfaces non-zero exit codes', async () => {
  const cfg = {
    ...structuredClone(DEFAULT_CONFIG),
    adapters: { comfyui: { enabled: 'off', urls: [] }, ollama: { enabled: 'off', url: '' } },
    onRelease: `"${process.execPath}" -e "process.exit(7)"`,
  };
  const actions = await unloadAdapters(cfg);
  assert.equal(actions.length, 1);
  assert.equal(actions[0].unloaded, false);
});
