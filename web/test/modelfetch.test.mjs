import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatProgress, fmtEta, fmtBytes, fmtRate, shouldRetry, retryDelayMs, mapLimit } from '../modelfetch.mjs';

const GB = 2 ** 30, MB = 2 ** 20;

test('formatProgress: bytes only until a rate exists', () => {
  assert.equal(formatProgress('loading encoder', 0, 1.6 * GB, 0), 'loading encoder · 0 KiB / 1.60 GiB');
  assert.equal(formatProgress('loading encoder', 1.1 * GB, 1.6 * GB, 0), 'loading encoder · 1.10 GiB / 1.60 GiB');
});
test('formatProgress: rate + eta once measurable, none when done', () => {
  assert.equal(formatProgress('loading decoder', 2 * GB, 6 * GB, 8 * MB), 'loading decoder · 2.00 GiB / 6.00 GiB · 8.0 MiB/s · 8 min 32 s left'); // 4 GiB left at 8 MiB/s
  assert.equal(formatProgress('loading decoder', 6 * GB, 6 * GB, 8 * MB), 'loading decoder · 6.00 GiB / 6.00 GiB · 8.0 MiB/s');
});
test('formatProgress: cached flag, MiB units below 1 GiB, GiB from 1 GiB up', () => {
  assert.equal(formatProgress('loading encoder', 300 * MB, 900 * MB, 0, { cached: true }), 'loading encoder (from cache) · 300 MiB / 900 MiB');
  assert.equal(fmtBytes(1600 * MB), '1.56 GiB');
});
test('fmtEta rounds and formats minutes', () => {
  assert.equal(fmtEta(-5), '0 s'); assert.equal(fmtEta(59.4), '59 s'); assert.equal(fmtEta(60), '1 min'); assert.equal(fmtEta(125), '2 min 5 s');
});
test('fmtBytes/fmtRate units', () => {
  assert.equal(fmtBytes(512), '1 KiB'); assert.equal(fmtBytes(1.5 * MB), '2 MiB'); assert.equal(fmtBytes(0.5 * GB), '512 MiB'); assert.equal(fmtBytes(GB), '1.00 GiB');
  assert.equal(fmtRate(0), ''); assert.equal(fmtRate(2.5 * MB), '2.5 MiB/s');
});
test('shouldRetry: network errors, 429 and transient 5xx only', () => {
  for (const s of [0, 429, 500, 502, 503, 504]) assert.equal(shouldRetry(s), true, String(s));
  for (const s of [200, 403, 404, 410]) assert.equal(shouldRetry(s), false, String(s));
});
test('retryDelayMs honours Retry-After (seconds and HTTP date), else exponential with a cap', () => {
  assert.equal(retryDelayMs(0, '7'), 7000);
  const httpDate = retryDelayMs(0, new Date(Date.now() + 10_000).toUTCString()); // whole-second granularity
  assert.ok(httpDate > 9000 && httpDate <= 10_000, String(httpDate));
  assert.equal(retryDelayMs(0, '999999'), 120_000);          // server asks for a week: capped at 2 min
  assert.equal(retryDelayMs(0, 'garbage'), 1000);              // unparseable: backoff
  assert.equal(retryDelayMs(0), 1000); assert.equal(retryDelayMs(2), 4000); assert.equal(retryDelayMs(10), 15_000);
});
test('mapLimit keeps order and never exceeds the limit', async () => {
  let live = 0, peak = 0;
  const out = await mapLimit([30, 10, 20, 0, 5], 2, async (ms, k) => { live++; peak = Math.max(peak, live); await new Promise((r) => setTimeout(r, ms)); live--; return k * 2; });
  assert.deepEqual(out, [0, 2, 4, 6, 8]); assert.equal(peak, 2);
  assert.deepEqual(await mapLimit([], 3, async (x) => x), []);
});
