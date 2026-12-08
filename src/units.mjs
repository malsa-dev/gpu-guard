export const MiB = 1024 ** 2;
export const GiB = 1024 ** 3;

const BYTE_UNITS = { '': 1, b: 1, k: 1024, kb: 1024, kib: 1024, m: MiB, mb: MiB, mib: MiB, g: GiB, gb: GiB, gib: GiB, t: 1024 ** 4, tb: 1024 ** 4, tib: 1024 ** 4 };
const TIME_UNITS = { ms: 1, s: 1000, sec: 1000, m: 60_000, min: 60_000, h: 3_600_000, hr: 3_600_000 };
const OFF = new Set(['', 'off', 'none', 'null', 'disabled', 'false']);

function parseScaled(value, units, kind, { allowNull = false, defaultUnit = '' } = {}) {
  if (value == null) {
    if (allowNull) return null;
    throw new Error(`${kind} is required`);
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || value < 0) throw new Error(`Invalid ${kind}: ${value}`);
    return Math.round(value);
  }
  const raw = String(value).trim().toLowerCase();
  if (allowNull && OFF.has(raw)) return null;
  const m = raw.match(/^(\d+(?:\.\d+)?)\s*([a-z]*)$/);
  const unit = m ? (m[2] || defaultUnit) : '';
  if (!m || !(unit in units)) throw new Error(`Invalid ${kind} "${value}"`);
  return Math.round(Number(m[1]) * units[unit]);
}

export const parseBytes = (v, opts) => parseScaled(v, BYTE_UNITS, 'byte size', opts);
export const parseDurationMs = (v, opts = {}) => parseScaled(v, TIME_UNITS, 'duration', { defaultUnit: 's', ...opts });

export function formatBytes(bytes) {
  if (bytes == null || !Number.isFinite(bytes)) return 'n/a';
  const sign = bytes < 0 ? '-' : '';
  const abs = Math.abs(bytes);
  if (abs >= 1024 ** 4) return `${sign}${(abs / 1024 ** 4).toFixed(2)} TB`;
  if (abs >= GiB) return `${sign}${(abs / GiB).toFixed(abs >= 10 * GiB ? 1 : 2)} GB`;
  if (abs >= MiB) return `${sign}${Math.round(abs / MiB)} MB`;
  if (abs >= 1024) return `${sign}${Math.round(abs / 1024)} KB`;
  return `${sign}${Math.round(abs)} B`;
}

export function formatDuration(ms) {
  if (ms == null || !Number.isFinite(ms)) return 'none';
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const sec = Math.round(ms / 1000);
  const [h, m, s] = [Math.floor(sec / 3600), Math.floor((sec % 3600) / 60), sec % 60];
  return [h && `${h}h`, m && `${m}m`, (s || (!h && !m)) && `${s}s`].filter(Boolean).join(' ');
}
