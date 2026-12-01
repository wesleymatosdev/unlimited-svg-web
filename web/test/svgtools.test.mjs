import { test } from 'node:test';
import assert from 'node:assert/strict';
import { extractSvg, openElements, prefixOf, repairPartial, sanitizeXml } from '../svgtools.mjs';

test('openElements: tracks the <defs> stack the model writes before any shape', () => {
  const t = '<svg viewBox="0 0 1024 1024"><defs><linearGradient id="g0"><stop offset="0"/>';
  assert.deepEqual(openElements(t), ['svg', 'defs', 'linearGradient']); // self-closing <stop/> is not pushed
  assert.deepEqual(openElements(t + '</linearGradient></defs><path d="M0 0"/>'), ['svg']);
  assert.deepEqual(openElements('<svg><g></g>'), ['svg']); // closing tag pops to its match
});

test('repairPartial: null before <svg>; closes every open element innermost-first; complete output untouched', () => {
  assert.equal(repairPartial('nothing yet'), null);
  assert.equal(repairPartial('<svg><g><path d="M0 0"/>'), '<svg><g><path d="M0 0"/></g></svg>');
  assert.equal(repairPartial('<svg><defs><linearGradient id="a"><stop offset="0"/>'), '<svg><defs><linearGradient id="a"><stop offset="0"/></linearGradient></defs></svg>');
  assert.equal(repairPartial('<svg><path d="M0 0"/></svg>\n'), '<svg><path d="M0 0"/></svg>\n');
  assert.equal(repairPartial('<svg><path d="M0 0"/><path d="M1 1'), '<svg><path d="M0 0"/></svg>'); // trailing incomplete tag dropped
  // regression (deployed 2026-12-01 as 0a6342a6): the close loop assigned to a const and threw mid-run
  assert.doesNotThrow(() => repairPartial('<svg><defs><linearGradient>'));
});

test('prefixOf: drops a trailing incomplete tag, keeps everything after <svg', () => {
  assert.equal(prefixOf('before <svg><title>a</title><path d="M0'), '<svg><title>a</title>');
  assert.equal(prefixOf('no svg here'), null);
});

test('sanitizeXml: escapes bare & and < only — entities, tags, comments, closing tags untouched', () => {
  assert.equal(sanitizeXml('<text>Tom & Jerry</text>'), '<text>Tom &amp; Jerry</text>');
  assert.equal(sanitizeXml('<text>Rock &amp; roll &#169; &#xA9; &copy;</text>'), '<text>Rock &amp; roll &#169; &#xA9; &copy;</text>');
  assert.equal(sanitizeXml('<text>5 < 7</text>'), '<text>5 &lt; 7</text>');
  assert.equal(sanitizeXml('<svg xmlns="a"><path d="M0 0"/></svg><!-- c --><?x?>'), '<svg xmlns="a"><path d="M0 0"/></svg><!-- c --><?x?>');
  assert.equal(sanitizeXml('a &amp; b'), 'a &amp; b');
});

test('extractSvg: the complete block, or null', () => {
  assert.equal(extractSvg('junk <svg viewBox="0 0 1 1"><path/></svg> tail'), '<svg viewBox="0 0 1 1"><path/></svg>');
  assert.equal(extractSvg('<svg><path/>'), null);
});
