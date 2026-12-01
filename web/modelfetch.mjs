// Pure helpers for model downloads: no DOM, no ORT — unit-tested in web/test/modelfetch.test.mjs.
// Bump whenever a model file changes under the same URL: lookups are cache-first with no revalidation, so a stale
// copy would otherwise be served forever (v1 -> v2: decoder re-exported with the int32/fp32 input contract).
export const CACHE_NAME = 'unlsvg-models-v2';

export function fmtBytes(b) {
  if (b >= 2 ** 30) return `${(b / 2 ** 30).toFixed(2)} GiB`;
  if (b >= 2 ** 20) return `${(b / 2 ** 20).toFixed(0)} MiB`;
  return `${Math.max(0, Math.round(b / 1024))} KiB`;
}
export const fmtRate = (bps) => (bps > 0 ? `${(bps / 2 ** 20).toFixed(1)} MiB/s` : '');

export function fmtEta(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60), r = s % 60;
  return r ? `${m} min ${r} s` : `${m} min`;
}

// "loading encoder · 1.10 GiB / 1.50 GiB · 6.4 MiB/s · 1 min 3 s left" — rate/eta only once measurable.
export function formatProgress(label, bytes, total, rateBps, { cached = false } = {}) {
  const parts = [`${label}${cached ? ' (from cache)' : ''}`, `${fmtBytes(bytes)} / ${fmtBytes(total)}`];
  if (rateBps > 0) parts.push(fmtRate(rateBps));
  if (rateBps > 0 && total > bytes) parts.push(`${fmtEta((total - bytes) / rateBps)} left`);
  return parts.join(' · ');
}

// 0 = network error (fetch threw); HF answers 429 (Retry-After) when an anonymous IP pulls too much.
export const shouldRetry = (status) => status === 0 || status === 429 || status === 500 || status === 502 || status === 503 || status === 504;

export function retryDelayMs(attempt, retryAfter) {
  if (retryAfter) {
    const numeric = /^\d+$/.test(retryAfter.trim());
    const s = numeric ? Number(retryAfter.trim()) : (Date.parse(retryAfter) - Date.now()) / 1000;
    if (Number.isFinite(s) && s > 0) return Math.min(s * 1000, 120_000); // honour the server, but never wait more than 2 min
  }
  return Math.min(1000 * 2 ** attempt, 15_000);
}

// Run `fn` over `items` with at most `limit` in flight; preserves order.
export async function mapLimit(items, limit, fn) {
  const out = new Array(items.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) { const k = next++; out[k] = await fn(items[k], k); }
  }));
  return out;
}
