import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  DEFAULT_CONFIG,
  GiB,
  MiB,
  applyConfigPatch,
  formatBytes,
  formatDuration,
  loadConfig,
  parseBytes,
  parseDurationMs,
  recommendPreset,
  saveConfig,
} from '../src/index.mjs';

test('parseBytes and formatBytes handle binary GPU units and off values', () => {
  assert.equal(parseBytes('16GB'), 16 * GiB);
  assert.equal(parseBytes('16 GiB'), 16 * GiB);
  assert.equal(parseBytes('512mb'), 512 * MiB);
  assert.equal(parseBytes('1.5g'), Math.round(1.5 * GiB));
  assert.equal(parseBytes('0'), 0);
  assert.equal(parseBytes('off', { allowNull: true }), null);
  assert.throws(() => parseBytes('12xyz'));
  assert.throws(() => parseBytes(-5));
  assert.equal(formatBytes(16 * GiB), '16.0 GB');
  assert.equal(formatBytes(512 * MiB), '512 MB');
});

test('parseDurationMs and formatDuration handle ms/s/m/h units', () => {
  assert.equal(parseDurationMs('500ms'), 500);
  assert.equal(parseDurationMs('10s'), 10_000);
  assert.equal(parseDurationMs('15'), 15_000);
  assert.equal(parseDurationMs('2m'), 120_000);
  assert.equal(parseDurationMs('1.5h'), 5_400_000);
  assert.throws(() => parseDurationMs('abc'));
  assert.equal(formatDuration(125_000), '2m 5s');
  assert.equal(formatDuration(500), '500ms');
});

test('applyConfigPatch auto-switches between exclusive and threshold, and rejects engageUsedAtBytes=0', () => {
  const next = applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 12 * GiB });
  assert.equal(next.mode, 'threshold');

  // Clearing all thresholds auto-returns threshold -> exclusive (never leaves triggerless threshold)
  const cleared = applyConfigPatch(next, { minFreeBytes: null });
  assert.equal(cleared.mode, 'exclusive');

  assert.throws(() => applyConfigPatch(DEFAULT_CONFIG, { engageUsedAtBytes: 0 }), /must be > 0/);
});

test('saveConfig and loadConfig round-trip with optional env overrides', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-guard-cfg-'));
  const cfgPath = path.join(dir, 'config.json');
  try {
    const saved = saveConfig(
      applyConfigPatch(DEFAULT_CONFIG, { minFreeBytes: 10 * GiB, engageUsedAtBytes: 20 * GiB, pool: 'unified' }),
      { configPath: cfgPath },
    );
    assert.equal(saved.config.mode, 'threshold');

    const env = { GPU_GUARD_MIN_FREE: '24GB', GPU_GUARD_MODE: 'budget' };
    const withEnv = loadConfig({ configPath: cfgPath, env, applyEnv: true });
    assert.equal(withEnv.config.mode, 'budget');
    assert.equal(withEnv.config.minFreeBytes, 24 * GiB);

    const diskOnly = loadConfig({ configPath: cfgPath, env, applyEnv: false });
    assert.equal(diskOnly.config.mode, 'threshold');
    assert.equal(diskOnly.config.minFreeBytes, 10 * GiB);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('recommendPreset adapts to 128GB UMA, RTX 4090 (24564MiB), 16GB GPU, and rejects ram-fallback', () => {
  const spark = recommendPreset({ backend: 'nvidia-smi-unified', pool: 'unified', memory: { totalBytes: 128 * GiB } });
  assert.equal(spark.profile, 'high-capacity-unified');
  assert.equal(spark.applicable, true);
  assert.equal(spark.settings.pool, 'auto');

  const rtx4090 = recommendPreset({ backend: 'nvidia-smi', pool: 'dedicated', memory: { totalBytes: 24564 * MiB } });
  assert.equal(rtx4090.profile, 'high-vram-dedicated');
  assert.equal(rtx4090.settings.mode, 'threshold');

  const rx9070 = recommendPreset({ backend: 'windows-pdh', pool: 'dedicated', memory: { totalBytes: 16 * GiB }, ram: { totalBytes: 32 * GiB } });
  assert.equal(rx9070.profile, 'standard-dedicated');
  assert.equal(rx9070.settings.mode, 'exclusive');

  const fallback = recommendPreset({ backend: 'ram-fallback', pool: 'unified', memory: { totalBytes: 32 * GiB } });
  assert.equal(fallback.applicable, false);
  assert.equal(fallback.settings, null);
});
