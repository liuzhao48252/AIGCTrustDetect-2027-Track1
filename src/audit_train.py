"""Audit official training triples only. Run with -B. No model or query files are read."""
import argparse
from array import array
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from data import dataset
from baseline import features
from paired import TOK
from token5 import basic, standardized
from typography import report, style

# Each row has three possible labels, always in H, G, R order within a source.
LABELS = ("human", "generated", "refined")
ROW_BITS = 17  # raw and clean row indices together fit below 2**17
TOKEN_BITS = 23


def summarize_occurrences(packed, n):
    """Count distinct types and types absent from all OTHER raw training groups."""
    # Pack a lossless type ID and a row number into 64 bits. One entry per
    # distinct type per document. Sort in place and never split a type across blocks.
    data = np.frombuffer(packed, dtype=np.uint64)
    data.sort()
    total = np.zeros(2 * n, dtype=np.int64)
    missing = total.copy()
    start = 0
    while start < len(data):
        stop = min(start + 400000, len(data))
        key_end = int(data[stop - 1]) | ((1 << ROW_BITS) - 1)
        stop = int(data.searchsorted(np.uint64(key_end), side="right"))
        block = data[start:stop]
        key = block >> ROW_BITS
        pos = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
        sizes = np.diff(np.r_[pos, len(block)])
        row = (block & ((1 << ROW_BITS) - 1)).astype(np.intp)
        group = (row % n) // 3
        # Only raw occurrences populate the reference. A type is unseen iff
        # no raw occurrence has a group smaller or larger than this row's group.
        first = np.minimum.reduceat(np.where(row < n, group, n), pos)
        last = np.maximum.reduceat(np.where(row < n, group, -1), pos)
        unseen = (first.repeat(sizes) >= group) & (last.repeat(sizes) <= group)
        total += np.bincount(row, minlength=2*n)
        missing += np.bincount(row[unseen], minlength=2*n)
        start = stop
    return np.stack((missing, total), axis=-1).reshape(2, n, 2)


def coverage(texts, clean):
    n = len(texts)
    assert n == len(clean) and n % 3 == 0 and 2*n <= 1 << ROW_BITS
    vocab, singles, pairs = {}, array("Q"), array("Q")
    assert singles.itemsize == 8
    same = np.zeros(n, dtype=bool)
    for i, (raw, cleaned) in enumerate(zip(texts, clean)):
        same[i] = raw == cleaned
        for row, text in ((i, raw), (i+n, cleaned)):
            if row >= n and same[i]:
                continue
            ids = [vocab.setdefault(t, len(vocab)) for t in TOK.findall(text.casefold())]
            assert len(vocab) <= 1 << TOKEN_BITS
            singles.extend((t << ROW_BITS) | row for t in set(ids))
            types = {(x << TOKEN_BITS) | y for x, y in zip(ids, ids[1:])}
            pairs.extend((t << ROW_BITS) | row for t in types)
    del vocab
    one = summarize_occurrences(singles, n)
    del singles
    two = summarize_occurrences(pairs, n)
    counts = np.stack((one, two), axis=2)
    counts[1, same] = counts[0, same]
    assert (counts[..., 0] <= counts[..., 1]).all()
    return counts


def self_test():
    # Includes sibling-only repeats, a cross-group match, clean-only types and no bigrams.
    texts = ["ax ax", "ax ax bx", "bx", "bx cx", "cx**dx", "kept",
             "cx\n cx", "kept", "中文 ax"]
    clean = list(map(basic, texts))
    got = coverage(texts, clean)
    for order in (1, 2):
        def grams(s):
            words = TOK.findall(s.casefold())
            return set(words) if order == 1 else set(zip(words, words[1:]))
        for i in range(len(texts)):
            others = set().union(*(grams(t) for j, t in enumerate(texts) if j//3 != i//3))
            for v, source in enumerate((texts, clean)):
                g = grams(source[i])
                assert tuple(got[v, i, order-1]) == (len(g - others), len(g))


def moments(x):
    return dict(mean=float(x.mean()), median=float(np.median(x)), p95=float(np.quantile(x, .95)))


def summarize(rows, selector, alpha):
    c = rows[selector]
    rates = c[..., 0] / np.maximum(1, c[..., 1])
    flag = alpha[selector]
    return dict(rows=len(c), gate_rows=int(flag.sum()), gate_share=float(flag.mean()),
                **{name: dict(moments(rates[:, j]), unseen_types=int(c[:, j, 0].sum()),
                              distinct_types=int(c[:, j, 1].sum()))
                   for j, name in enumerate(("w1", "w2"))})


def formatting(texts):
    flags = dict(star_pair=lambda s: "**" in s, nbsp=lambda s: "\xa0" in s,
                 newline=lambda s: "\n" in s, edge_space=lambda s: s != s.strip(),
                 double_space=lambda s: "  " in s, backtick=lambda s: chr(96) in s,
                 hidden=lambda s: re.search(r"[\u200b-\u200f\u202a-\u202e\ufeff]", s) is not None,
                 nfkc=lambda s: unicodedata.normalize("NFKC", s) != s)
    return {k: {label: sum(map(fn, texts[j::3])) for j, label in enumerate(LABELS)}
            for k, fn in flags.items()}


def style_tables(texts, clean, changed, out, use_cache):
    """Only the two raw style tables from the current training build are optional."""
    info = {}
    for name, fn, keys, dtype in [
        ("style", features, ["v2_style_" + str(i) for i in range(78)], np.float64),
        ("style_more", style, style(texts[0], keys=True), np.float32),
    ]:
        path = Path("run") / (name + ".npy")
        cached = use_cache and path.is_file()
        if cached:
            raw = np.load(path, allow_pickle=False, mmap_mode="r")
            assert raw.shape == (len(texts), len(keys)) and raw.dtype == dtype
            for i in np.linspace(0, len(texts)-1, 24, dtype=int):
                np.testing.assert_allclose(raw[i], np.asarray(fn(texts[i]), dtype=dtype),
                                           rtol=1e-6, atol=1e-8)
        else:
            raw = np.empty((len(texts), len(keys)), dtype=dtype)
            for i, s in enumerate(texts):
                raw[i] = fn(s)
        assert np.isfinite(raw).all()
        alt = raw.copy()
        for i in changed:
            alt[i] = fn(clean[i])
        assert np.isfinite(alt).all()
        info[name] = dict(columns=len(keys), cached=bool(cached),
                          changed_rows=int(np.any(raw != alt, axis=1).sum()))
        if out:
            report(raw, keys, out / (name + "_raw.csv"))
            report(alt, keys, out / (name + "_clean.csv"))
        del raw, alt
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for aggregate JSON and four feature CSVs")
    parser.add_argument("--no-cache", action="store_true", help="Recompute all style features in memory")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O to enable integrity checks")
    if args.out and args.out.exists():
        parser.error("--out must be a new directory")
    self_test()
    texts, y, groups = dataset()
    n = len(texts)
    assert n == 57600 and np.array_equal(y, np.arange(n) % 3)
    assert np.array_equal(groups, np.repeat(groups[::3], 3)) and len(set(groups)) == n//3
    clean = [basic(s) for s in texts]
    changed = [i for i, (s, c) in enumerate(zip(texts, clean)) if s != c]
    norm_change = 0
    for s, c in zip(texts, clean):
        normal = standardized(s)
        assert c and basic(c) == c and basic("**" + s + "**") == c
        assert basic(normal) == normal
        norm_change += int(normal != s)
    counts = coverage(texts, clean)
    # Production stores the two ratios as float32 before strict threshold comparisons.
    rates = (counts[..., 0] / np.maximum(counts[..., 1], 1)).astype(np.float32)
    gate = (rates[..., 0] > .13) & (rates[..., 1] > .68)
    result = dict(groups=n//3, rows=n, rows_per_class=n//3,
                  clean_changed=len(changed), standardized_changed=norm_change,
                  surface_checks_passed=n, clean_changed_by_class={
                      label: sum(i % 3 == j for i in changed) for j, label in enumerate(LABELS)},
                  reference="Raw training rows excluding the entire source triple; exact distinct token types.",
                  gate_rule="w1 > 0.13 AND w2 > 0.68 (float32)",
                  gate_entered_after_clean=int((~gate[0] & gate[1]).sum()),
                  gate_left_after_clean=int((gate[0] & ~gate[1]).sum()))
    selectors = {"all": slice(None), **{name: slice(j, None, 3) for j, name in enumerate(LABELS)}}
    for v, (name, source) in enumerate((("raw", texts), ("clean", clean))):
        result[name] = dict(coverage={k: summarize(counts[v], ix, gate[v]) for k, ix in selectors.items()},
                            groups_by_number_gated=np.bincount(gate[v].reshape(-1, 3).sum(1), minlength=4).tolist(),
                            format_rows_by_class=formatting(source))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    result["style"] = style_tables(texts, clean, changed, args.out, not args.no_cache)
    body = json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False)
    if args.out:
        (args.out / "summary.json").write_text(body + "\n", encoding="utf8")
    print(body)


if __name__ == "__main__":
    main()
