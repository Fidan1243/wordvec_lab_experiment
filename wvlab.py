"""Small shared helpers for the notebooks: corpus reading / standard evaluation / visualization.

Datasets (all under data/, shipped with the lab):
* text8                  —— Mikolov's English Wikipedia corpus, lowercased, space-separated, 170M characters
* questions-words.txt    —— Google analogy set (Mikolov 2013, 19544 questions, 14 categories)
* wordsim353.txt         —— WordSim-353 human similarity scores (353 pairs)
"""
from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent          # wordvec_lab/
DATA = ROOT / "data"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)
TEXT8 = DATA / "text8"
ANALOGY_FILE = DATA / "questions-words.txt"
SIM_FILE = DATA / "wordsim353.txt"


# ---------------------------------------------------------------- corpus
def load_text8(n_tokens: int | None = None, sent_len: int = 1000) -> list[list[str]]:
    """Read text8 and cut into fixed-length "sentences".

    Note: word2vec resets its context window after each sentence, so we must cut into sentences;
    treating the whole text as one sentence clearly hurts embedding quality.
    """
    t0 = time.perf_counter()
    text = TEXT8.read_text(encoding="utf-8")[: (n_tokens * 6 if n_tokens else None)]
    tokens = text.split()[:n_tokens] if n_tokens else text.split()
    corpus = [tokens[i : i + sent_len] for i in range(0, len(tokens), sent_len)]
    print(
        f"corpus: {len(tokens):,} tokens | {len(set(tokens)):,} types | "
        f"{len(corpus):,} sentences | read in {time.perf_counter() - t0:.1f}s"
    )
    return corpus


@contextlib.contextmanager
def quiet(stderr: bool = True):
    """gensim 4.4 under numpy 2.x prints 'Exception ignored in: our_dot_float' to stderr
    (cython-layer noise, results unaffected); swallow it in notebooks."""
    if not stderr:
        yield
        return
    with contextlib.redirect_stderr(io.StringIO()):
        yield


# ---------------------------------------------------------------- evaluation set readers
def load_similarity(path: Path | None = None) -> list[tuple[str, str, float]]:
    """WordSim-353: each line `word1 word2 human_score(0-10)`. Returns [(w1, w2, score)]."""
    pairs = []
    for line in (path or SIM_FILE).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = line.replace("\t", " ").split()
        if len(parts) < 3:
            continue
        a, b, s = parts[0], parts[1], parts[2]
        try:
            pairs.append((a.lower(), b.lower(), float(s)))
        except ValueError:
            continue
    return pairs


def load_analogies(path: Path | None = None, max_per_cat: int | None = None) -> dict[str, list]:
    """Google analogy set: `: category` sections, each line `a b c d` (a is to b as c is to d, i.e. d ≈ b - a + c).

    Returns {category: [(a, b, c, d), ...]}; max_per_cat keeps the first N per category (faster).
    """
    cats: dict[str, list] = {}
    cur = None
    for line in (path or ANALOGY_FILE).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(":"):
            cur = line[1:].strip()
            cats[cur] = []
            continue
        parts = line.lower().split()
        if len(parts) != 4 or cur is None:
            continue
        if max_per_cat is not None and len(cats[cur]) >= max_per_cat:
            continue
        cats[cur].append(tuple(parts))
    return {k: v for k, v in cats.items() if v}


def flatten_analogies(cats: dict[str, list], max_per_cat: int | None = None):
    out = []
    for name, quads in cats.items():
        for q in quads[:max_per_cat] if max_per_cat else quads:
            out.append(q)
    return out


# ---------------------------------------------------------------- matrix helpers
def as_matrix(wv):
    """Convert a gensim KeyedVectors or a {word: vector} dict into (vocab, L2-normalized matrix)."""
    if hasattr(wv, "key_to_index"):                 # gensim KeyedVectors
        words = list(wv.index_to_key)
        M = np.asarray(wv.vectors, dtype=np.float32)
    else:                                            # plain dict
        words = list(wv.keys())
        M = np.stack([np.asarray(v, dtype=np.float32) for v in wv.values()])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return words, np.ascontiguousarray(M, dtype=np.float32)


def load_cooc(path):
    """Read back a co-occurrence matrix saved by build_harrypotter_cooc.py → (vocab, scipy.sparse.csr_matrix)."""
    import scipy.sparse as sp

    z = np.load(Path(path), allow_pickle=False)
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]),
                      shape=tuple(int(v) for v in z["shape"]))
    return [str(w) for w in z["vocab"]], X


def cos_sim_matrix(wv, words):
    """Pairwise cosine similarity matrix of a word group (for heatmaps)."""
    words = [w for w in words if w in wv]
    V = np.stack([np.asarray(wv[w], dtype=np.float32) for w in words])
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    return words, V @ V.T


# ---------------------------------------------------------------- evaluation
def eval_similarity(wv, pairs=None, verbose=True):
    """Similarity evaluation: Spearman correlation between model cosine and human scores. Returns (rho, coverage)."""
    from scipy.stats import spearmanr

    pairs = pairs if pairs is not None else load_similarity()
    human, model = [], []
    for a, b, s in pairs:
        if a in wv and b in wv:
            va, vb = np.asarray(wv[a], np.float32), np.asarray(wv[b], np.float32)
            human.append(s)
            model.append(float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)))
    cov = len(human) / len(pairs)
    if len(human) < 5:
        raise RuntimeError("too little vocab coverage to evaluate similarity")
    rho = float(spearmanr(human, model).statistic)
    if verbose:
        print(f"  similarity: Spearman={rho:.3f}  (coverage {len(human)}/{len(pairs)} = {cov:.0%})")
    return rho, cov


def _analogy_chunks(wv, quads, method, chunk=512):
    """Compute top-1 predictions in chunks; returns [(a,b,c,d,prediction)].

    Convention: `a` is to `b` as `c` is to `d`, i.e. `d ≈ b - a + c` (standard Google format).
    """
    words, M = as_matrix(wv)
    idx = {w: i for i, w in enumerate(words)}
    keep = [q for q in quads if all(w in idx for w in q)]
    if not keep:
        return [], 0.0
    A = np.array([idx[a] for a, b, c, d in keep])
    B = np.array([idx[b] for a, b, c, d in keep])
    C = np.array([idx[c] for a, b, c, d in keep])
    out = []
    eps = 1e-8
    # On macOS, Accelerate BLAS misreports FP status flags for float32 GEMM; results are correct, so silence it
    # errstate = np.errstate(divide="ignore", over="ignore", invalid="ignore")
    for s in range(0, len(keep), chunk):
        sl = slice(s, s + chunk)
        # with errstate:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):   # ← 每次新建
            if method == "3cosadd":
                Q = M[B[sl]] - M[A[sl]] + M[C[sl]]
                S = Q @ M.T
            elif method == "3cosmul":             # Levy & Goldberg 2014, 3CosMul
                S = (M[B[sl]] @ M.T) * (M[C[sl]] @ M.T) / ((M[A[sl]] @ M.T) + eps)
            else:
                raise ValueError(method)
        for r, (a, b, c, d) in enumerate(keep[sl]):
            S[r, A[s + r]] = S[r, B[s + r]] = S[r, C[s + r]] = -np.inf
            out.append((a, b, c, d, words[int(np.argmax(S[r]))]))
    return out, len(keep) / len(quads)


def eval_analogies(wv, cats=None, method="3cosadd", max_per_cat=None, verbose=True):
    """Google analogy evaluation. Returns (overall accuracy, per-category accuracy dict, coverage).

    method: '3cosadd' (classic a-b+c) or '3cosmul' (multiply vector components, usually more robust).
    """
    if cats is None:
        cats = load_analogies(max_per_cat=max_per_cat)
    results, per_cat, n_all, n_ok = [], {}, 0, 0
    for name, quads in cats.items():
        preds, cov = _analogy_chunks(wv, quads, method)
        if not preds:
            continue
        corr = sum(1 for a, b, c, d, pred in preds if pred == d)
        per_cat[name] = corr / len(preds)
        results += preds
        n_all += len(quads)
        n_ok += len(preds)
    acc = sum(1 for a, b, c, d, pred in results if pred == d) / max(len(results), 1)
    if verbose:
        print(f"  analogy({method}): acc={acc:.3f}  ({len(results)} questions, coverage {n_ok / max(n_all,1):.0%})")
        for name, v in sorted(per_cat.items(), key=lambda kv: -kv[1]):
            print(f"    {name:<28} {v:.3f}")
    return acc, per_cat, n_ok / max(n_all, 1)


def analogy_detail(wv, a, b, c, topn=5, method="3cosadd"):
    """Show the top-n answers to a specific analogy (a is to b as c is to ?), for teaching."""
    words, M = as_matrix(wv)
    idx = {w: i for i, w in enumerate(words)}
    if not all(w in idx for w in (a, b, c)):
        return []
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if method == "3cosadd":
            q = M[idx[b]] - M[idx[a]] + M[idx[c]]
            sims = M @ (q / (np.linalg.norm(q) + 1e-12))
        else:
            sims = (M @ M[idx[b]]) * (M @ M[idx[c]]) / ((M @ M[idx[a]]) + 1e-8)
    for w in (a, b, c):
        sims[idx[w]] = -np.inf
    top = np.argsort(-sims)[:topn]
    return [(words[i], float(sims[i])) for i in top]


# ---------------------------------------------------------------- plotting
def setup_matplotlib():
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.rcParams["figure.dpi"] = 110
    matplotlib.rcParams["font.size"] = 10
    # Prefer CJK-capable fonts on macOS/Windows so Chinese labels render
    for f in ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS", "STHeiti", "Microsoft YaHei", "SimHei"]:
        try:
            matplotlib.font_manager.findfont(f, fallback_to_default=False)
            matplotlib.rcParams["font.sans-serif"] = [f]
            break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    return plt


def tsne_scatter(ax, wv, words, title="", seed=0, perplexity=10, size=12):
    from sklearn.manifold import TSNE

    words = [w for w in words if w in wv]
    X = np.stack([np.asarray(wv[w], np.float32) for w in words])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    Y = TSNE(
        n_components=2,
        perplexity=min(perplexity, max(len(words) - 1, 2)),
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(X)
    ax.scatter(Y[:, 0], Y[:, 1], s=size, alpha=0.75, c="#4c72b0")
    for (x, y), w in zip(Y, words):
        ax.annotate(w, (x, y), fontsize=8, alpha=0.9)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    return Y
