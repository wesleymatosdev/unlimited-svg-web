"""Generate web/vocab.json and web/test/fixtures/detok.json.

Run with the project venv python (needs transformers):
    /path/to/.venv/bin/python web/test/generate_fixtures.py

Outputs:
  - web/vocab.json: {"tokens": [str|null x 129280], "added": [int, ...]}
      "tokens" is an array indexed by token id. Each entry is the literal
      token string, or null for ids that carry no token in tokenizer.json
      (128827..129279 have gaps). "added" lists every id declared in
      tokenizer.json added_tokens; those ids decode as their literal content
      (byte-level inverse mapping is skipped for them), matching HuggingFace
      `tokenizer.decode` behaviour.
  - web/test/fixtures/detok.json: {"cases": [{"name", "ids", "expected"}, ...]}
      "expected" is exactly `AutoTokenizer.decode(ids)` from transformers.
"""
import json
import os
import random
import sys

from transformers import AutoTokenizer

ROOT = "/Users/wesleymatos/projects/oss/unlimited-svg-web"

tok = AutoTokenizer.from_pretrained(ROOT, trust_remote_code=True)

with open(f"{ROOT}/tokenizer.json", encoding="utf-8") as f:
    tj = json.load(f)

base_vocab = tj["model"]["vocab"]  # token string -> id (ids 0..127999)
added = tj["added_tokens"]  # list of dicts with id/content/special

VOCAB_SIZE = 129280  # ids 0..129279

# id -> token string; added_tokens win over base vocab (contents agree anyway).
id2token = {}
for token, tid in base_vocab.items():
    id2token[tid] = token
for entry in added:
    id2token[entry["id"]] = entry["content"]

tokens = [id2token.get(i) for i in range(VOCAB_SIZE)]
added_ids = sorted(e["id"] for e in added)

vocab_doc = {"tokens": tokens, "added": added_ids}
with open(f"{ROOT}/web/vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab_doc, f, ensure_ascii=False, separators=(",", ":"))

# ---------------------------------------------------------------------------
# Fixture cases. Each case: ids + expected = tok.decode(ids) byte-for-byte.
# Random sequences never contain eos id 1, so decode() semantics align.
# ---------------------------------------------------------------------------

texts = [
    # English sentences
    "The quick brown fox jumps over the lazy dog.",
    "Unlimited SVG turns raster images into scalable vector graphics.",
    "Hello, world!",
    "Tokenizer round trip: numbers like 12.345 and 0.9876 must survive.",
    "Path data: M 100 200 L 300 400 C 150 250 350 450 550 650 Z",
    "A rectangle at (10,20) with width 320 and height 240 fills the canvas.",
    "Multiple   spaces\tand\ttabs and a newline\nmust round-trip exactly.",
    "Quoted 'single' and \"double\" quotes, plus [brackets] {braces}.",
    # SVG / XML snippets with path data numbers
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">',
    '<path d="M256 512 L512 256 L768 512 L512 768 Z" fill="#ff0000"/>',
    '<g stroke="black" stroke-width="2.5" transform="translate(48,-12)">',
    '<circle cx="512.5" cy="384.25" r="128.125" opacity="0.75"/>',
    "</svg>",
    '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE svg>',
    '<rect x="0" y="0" width="1023" height="767" rx="16.5" ry="16.5"/>',
    "M0,0 C100,0 100,100 200,100 S300,200 400,200 Q500,300 600,300",
    # Punctuation and symbols
    "!@#$%^&*()_+-=[]{}|;':\",./<>?`~",
    "Em—dash, en–dash, ellipsis… and «guillemets».",
    "Math: 3 + 4 × 5 = 23; ≈ 0.5 ≤ 1 ≥ 0, π ≈ 3.14159, ∑ x²",
    # Unicode: accented Latin
    "Voilà! Café crème, déjà vu, naïve façade, señor güero.",
    "Árvíztűrő tükörfúrógép — the classic Hungarian pangram.",
    "Ångström ø Unit: ąćęłńóśźż Polish letters.",
    # CJK
    "你好，世界！这是一个测试。",
    "日本語のテキストも正しくデコードされる必要があります。",
    "한국어 텍스트와 한자 漢字 혼합.",
    "SVG 图像生成：路径数据 M 10 20 L 30 40。",
    # Emoji and mixed scripts
    "Emoji: 😀 🎨 🖌️ 🌈 👍🏽 — including skin tone modifiers.",
    "Mixed: hello 世界 🌍 café ☕ naïve 🎉 123",
    "Family emoji: 👨‍👩‍👧‍👦 and flag 🇧🇷 and keycap 1️⃣.",
    # Long combined text
    "Combined: <path d='M12 34 L56 78'/> with 你好 and émojis 🚀 done.",
]


def case(name, ids):
    return {"name": name, "ids": list(ids), "expected": tok.decode(ids)}


cases = []
for i, text in enumerate(texts):
    ids = tok.encode(text, add_special_tokens=False)
    assert 1 not in ids, f"eos id unexpectedly in encoding of case {i}"
    cases.append(case(f"text_{i:02d}", ids))

# Multi-byte characters split across token boundaries: feed one single-byte
# GPT-2 token id per UTF-8 byte of the text, like the encoder can produce for
# rare characters.
def single_byte_ids(text):
    """Map each UTF-8 byte of `text` to the id of its 1-char GPT-2 token."""
    bs = []
    for b in range(0x21, 0x7F):
        bs.append(b)
    for b in range(0xA1, 0xAD):
        bs.append(b)
    for b in range(0xAE, 0x100):
        bs.append(b)
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    char_to_byte = {chr(c): b for b, c in zip(bs, cs)}  # noqa: F841 (docs aid)
    base = tj["model"]["vocab"]
    ids = []
    for byte in text.encode("utf-8"):
        ch = chr(cs[bs.index(byte)])
        ids.append(base[ch])
    return ids


for i, text in enumerate(["😀🎨🇧🇷", "café 好 naïve"]):
    cases.append(case(f"byte_split_multibyte_{i:02d}", single_byte_ids(text)))

# Random id sequences in [0, 128000), eos id 1 excluded so that expected
# (which uses plain tok.decode) matches decode() semantics.
rng = random.Random(42)
for i in range(10):
    n = rng.randint(5, 60)
    ids = [rng.choice([x for x in range(128000) if x != 1]) for _ in range(n)]
    cases.append(case(f"random_{i:02d}", ids))

# A couple of longer random sequences dominated by byte-level tokens.
for i in range(2):
    ids = [rng.choice([x for x in range(3, 20000) if x != 1]) for _ in range(120)]
    cases.append(case(f"random_long_{i:02d}", ids))

os.makedirs(f"{ROOT}/web/test/fixtures", exist_ok=True)
with open(f"{ROOT}/web/test/fixtures/detok.json", "w", encoding="utf-8") as f:
    json.dump({"cases": cases}, f, ensure_ascii=False)

print(f"vocab entries: {len(tokens)} (nulls: {sum(1 for t in tokens if t is None)})")
print(f"added ids: {len(added_ids)}")
print(f"fixture cases: {len(cases)}")
sys.exit(0)
