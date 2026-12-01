#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build co-occurrence matrices for the *Harry Potter and the Sorcerer's Stone* corpus and save them as npz.

Input is the corpus produced by prepare_harrypotter.py (one paragraph per line, space-separated):
    data/harrypotter_words.txt   word-level (default)
    data/harrypotter_chars.txt   char-level (--level char)

Outputs (default under data/):
    harrypotter_cooc_{level}_w{window}.npz        matrix (csr data/indices/indptr + vocab)
    harrypotter_cooc_{level}_w{window}_meta.json  params and stats (nnz, density, top pairs…)

Usage:
    python build_harrypotter_cooc.py                      # word + char, window=2,5,10
    python build_harrypotter_cooc.py --level word         # word-level only
    python build_harrypotter_cooc.py --window 5           # a single window
    python build_harrypotter_cooc.py --min-count 5        # drop rare words (much smaller matrix)
    python build_harrypotter_cooc.py --decay --symmetric  # 1/d weighting + symmetrize
    python build_harrypotter_cooc.py --top-pairs 30       # print more top pairs

Read back in a notebook:
    from build_harrypotter_cooc import load_cooc
    vocab, X = load_cooc("data/harrypotter_cooc_word_w10.npz")
    X[word2idx['哈利波特'], word2idx['哈格力']]      # co-occurrence count
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

LEVELS = {
    "word": ("harrypotter_words.txt", "word-level"),
    "char": ("harrypotter_chars.txt", "char-level"),
}


# ============================================================ Corpus reading
def load_lines(path: Path) -> list[list[str]]:
    """One line = one "sentence/paragraph" (tokens space-separated). Co-occurrence is counted only within a line."""
    if not path.exists():
        raise FileNotFoundError(
            f"not found: {path}\nrun first: python prepare_harrypotter.py"
            + ("" if path.name.endswith("words.txt") else " --char")
        )
    lines = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"{path} is empty")
    return lines


def build_ids(corpus: list[list[str]], min_count: int = 1):
    """Build vocab by descending frequency → (vocab, flat id array, per-line row ids, stats)."""
    counter = Counter(t for line in corpus for t in line)
    vocab = [w for w, c in counter.most_common() if c >= min_count]
    word2idx = {w: i for i, w in enumerate(vocab)}

    flat_parts, row_parts, dropped = [], [], 0
    for r, line in enumerate(corpus):
        ids = [word2idx[t] for t in line if t in word2idx]
        dropped += len(line) - len(ids)
        if ids:
            flat_parts.append(np.asarray(ids, dtype=np.int64))
            row_parts.append(np.full(len(ids), r, dtype=np.int64))
    if not flat_parts:
        raise RuntimeError("empty corpus (or min_count too large, nothing left)")
    flat = np.concatenate(flat_parts)
    row_id = np.concatenate(row_parts)
    return vocab, flat, row_id, dict(vocab_size=len(vocab), tokens=int(flat.size), dropped_lowfreq=dropped)


# ============================================================ Co-occurrence counting
def build_cooc(flat: np.ndarray, row_id: np.ndarray, vocab_size: int,
               window: int = 10, decay: bool = False, symmetric: bool = False) -> sp.csr_matrix:
    """Sliding-window co-occurrence counting (vectorized).

    For each offset d=1..window, encode word pairs (i, j) as integers i*V+j and count in one go with np.unique;
    then use the row-id array to drop pairs that cross line boundaries. Two orders of magnitude faster than a double loop.
    """
    V = np.int64(vocab_size)
    rows_l, cols_l, vals_l = [], [], []
    for d in range(1, window + 1):
        if flat.size <= d:
            break
        valid = row_id[:-d] == row_id[d:]              # only count within the same line
        code = flat[:-d][valid] * V + flat[d:][valid]
        uniq, cnt = np.unique(code, return_counts=True)
        rows_l.append(uniq // V)
        cols_l.append(uniq % V)
        vals_l.append(cnt.astype(np.float64) / d if decay else cnt.astype(np.float64))
    X = sp.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(vocab_size, vocab_size),
    ).tocsr()
    X.sum_duplicates()
    if symmetric:
        X = (X + X.T).tocsr()                          # merge forward/backward windows = bidirectional window
    return X


# ============================================================ Save/load
def save_cooc(path: Path, vocab: list[str], X: sp.csr_matrix) -> None:
    """Single self-contained file: csr arrays + vocab packed into one npz."""
    X = X.tocsr()
    X.sort_indices()
    np.savez_compressed(
        path,
        data=X.data.astype(np.float32),
        indices=X.indices.astype(np.int32),
        indptr=X.indptr.astype(np.int32),
        shape=np.asarray(X.shape, dtype=np.int64),
        vocab=np.asarray(vocab),
    )


def load_cooc(path: str | Path) -> tuple[list[str], sp.csr_matrix]:
    """Read back (vocab, csr matrix). vocab[i] is the word for row/column i."""
    z = np.load(Path(path), allow_pickle=False)
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(int(v) for v in z["shape"]))
    return [str(w) for w in z["vocab"]], X


def describe(X: sp.csr_matrix, vocab: list[str], top_pairs: int = 15) -> dict:
    """Stats description: nnz, density, quantiles, per-word co-occurrence, most frequent pairs."""
    coo = X.tocoo()
    v = coo.data
    per_word = np.asarray((X > 0).sum(1)).ravel()
    info = dict(
        nnz=int(X.nnz),
        density=round(X.nnz / X.shape[0] ** 2, 5),
        max_count=float(v.max()) if v.size else 0.0,
        mean_count=round(float(v.mean()), 3) if v.size else 0.0,
        quantiles={q: round(float(np.percentile(v, q)), 1) for q in (50, 90, 99, 99.9)} if v.size else {},
        mean_neighbors=round(float(per_word.mean()), 1),
        median_neighbors=int(np.median(per_word)),
    )
    if top_pairs:
        order = np.argsort(-v)[:top_pairs]
        info["top_pairs"] = [
            [vocab[int(coo.row[k])], vocab[int(coo.col[k])], float(v[k])] for k in order
        ]
    return info


# ============================================================ Main
def main() -> None:
    ap = argparse.ArgumentParser(description="Build co-occurrence matrices for *Harry Potter and the Sorcerer's Stone*")
    ap.add_argument("--level", choices=["word", "char", "both"], default="both")
    ap.add_argument("--input", type=Path, default=None, help="custom corpus file (one paragraph per line)")
    ap.add_argument("--window", default="2,5,10",
                    help="window sizes, comma-separated (default 2,5,10; a single number computes one)")
    ap.add_argument("--min-count", type=int, default=1,
                    help="frequency threshold; words below it are excluded (small corpora: try 2~5, much smaller matrix)")
    ap.add_argument("--decay", action="store_true", help="weight by 1/d (farther = smaller)")
    ap.add_argument("--symmetric", action="store_true", help="symmetrize X ← X + Xᵀ")
    ap.add_argument("--out-dir", type=Path, default=DATA)
    ap.add_argument("--top-pairs", type=int, default=15, help="how many top pairs to print/record")
    ap.add_argument("--no-save", action="store_true", help="compute statistics only, write nothing")
    args = ap.parse_args()

    windows = [int(w) for w in str(args.window).replace(" ", "").split(",") if w]
    levels = ["word", "char"] if args.level == "both" else [args.level]

    for level in levels:
        fname, zh = LEVELS[level]
        path = args.input or (args.out_dir / fname)
        corpus = load_lines(path)
        length_stats = Counter(len(l) for l in corpus)
        print(f"\n=========== {zh}: {path.name}")
        print(f"  {len(corpus):,} lines / {sum(len(l) for l in corpus):,} tokens"
              f" (longest {max(length_stats)}, median {int(np.median([len(l) for l in corpus]))})")

        vocab, flat, row_id, st = build_ids(corpus, args.min_count)
        print(f"  vocab {st['vocab_size']:,}"
              + (f" (min_count={args.min_count} dropped {st['dropped_lowfreq']:,} low-frequency tokens)"
                 if args.min_count > 1 else ""))

        for window in windows:
            t0 = time.perf_counter()
            X = build_cooc(flat, row_id, len(vocab), window=window,
                           decay=args.decay, symmetric=args.symmetric)
            dt = time.perf_counter() - t0
            info = describe(X, vocab, top_pairs=args.top_pairs)
            meta = dict(
                level=level, source_file=str(path.name), window=window,
                decay=args.decay, symmetric=args.symmetric, min_count=args.min_count,
                **st, **info, time_s=round(dt, 2),
            )

            tag = f"w{window}" + ("_decay" if args.decay else "") + ("_sym" if args.symmetric else "")
            out = args.out_dir / f"harrypotter_cooc_{level}_{tag}.npz"
            if not args.no_save:
                save_cooc(out, vocab, X)
                meta["file"] = out.name
                meta["size_mb"] = round(out.stat().st_size / 1e6, 1)
                (args.out_dir / f"harrypotter_cooc_{level}_{tag}_meta.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            print(f"\n  --- window={window}  ({dt:.1f}s)")
            print(f"      nnz {info['nnz']:,} (density {info['density']:.2%}), "
                  f"max count {info['max_count']:.0f}, median {info['quantiles'][50]:.0f}")
            print(f"      each word co-occurs with {info['mean_neighbors']:.0f} words on average "
                  f"(median {info['median_neighbors']})")
            if info.get("top_pairs"):
                top = "  ".join(f"{a}-{b}({int(c)})" for a, b, c in info["top_pairs"][:8])
                print(f"      top pairs: {top}")
            if not args.no_save:
                print(f"      → {out.relative_to(HERE)}  ({meta['size_mb']} MB)")

    print("\nRead back in a notebook:")
    print("    from build_harrypotter_cooc import load_cooc")
    print("    vocab, X = load_cooc('data/harrypotter_cooc_word_w10.npz')")


if __name__ == "__main__":
    main()
