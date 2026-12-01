# %% [markdown]
# # Lab 3: GloVe — global co-occurrence + weighted least squares
#
# word2vec does "prediction" over **local windows**; GloVe takes a different route: first build the full-corpus
# **co-occurrence count matrix** $X_{ij}$ (how many times word $j$ appears in the context of word $i$), then fit directly
# $$ J=\sum_{i,j=1}^{V} f(X_{ij})\,\big(w_i^\top \tilde w_j + b_i + \tilde b_j - \log X_{ij}\big)^2 ,
# \qquad f(x)=\begin{cases}(x/x_{\max})^{\alpha} & x < x_{\max}\\ 1 & \text{otherwise}\end{cases} $$
#
# Four key design choices (all worth changing by hand):
# * Fit **$\log X_{ij}$**, the log of co-occurrence, because *ratios* of co-occurrence better capture meaning
#   (classic example: a large $P(k\mid\text{ice})/P(k\mid\text{steam})$ means $k$ is about ice, not steam);
# * $f(x)$ **down-weights extremely frequent co-occurrences** (otherwise the-of pairs dominate the loss);
# * $b_i,\tilde b_j$ are biases absorbing "some words co-occur with everything";
# * Use **AdaGrad** (per-parameter adaptive LR) rather than SGD, since co-occurrence frequencies differ by orders of magnitude.
#
# Pipeline: **build co-occurrence → inspect the matrix → train GloVe by hand → evaluate & compare with word2vec**.

# %%
import sys, time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import scipy.sparse as sp

HERE = Path.cwd()
ROOT = HERE.parent if (HERE.parent / "wvlab.py").exists() else HERE
sys.path.insert(0, str(ROOT))
import wvlab as L

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("torch:", torch.__version__, "| device:", device)
np.random.seed(0); torch.manual_seed(0)

# %% [markdown]
# ## 1. Corpus and vocab
#
# Same settings as Lab 2 (5M tokens, `min_count=10`, `dim=100`) so cross-model comparisons are fair.
# To go harder, raise `N_TOKENS` (full 17M tokens gives ~3~4×10⁷ nonzeros in the co-occurrence matrix).

# %%
N_TOKENS = 5_000_000
WINDOW = 10
DIM = 100
MIN_COUNT = 10

corpus = L.load_text8(N_TOKENS)
counter = Counter(w for s in corpus for w in s)
vocab = [w for w, c in counter.most_common() if c >= MIN_COUNT]
word2idx = {w: i for i, w in enumerate(vocab)}
counts = np.array([counter[w] for w in vocab], dtype=np.float64)
print(f"vocab {len(vocab):,}")

ids, sent = [], []
for si, s in enumerate(corpus):
    arr = np.array([word2idx[w] for w in s if w in word2idx], dtype=np.int64)
    ids.append(arr); sent.append(np.full(arr.size, si, dtype=np.int32))
ids = np.concatenate(ids); sent = np.concatenate(sent)
print(f"id sequence length {len(ids):,}")

# %% [markdown]
# ## 2. Build the co-occurrence matrix
#
# For each offset $d=1..\text{window}$, encode word pairs as integers `i*V + j`, count once with `np.unique`
# (two orders of magnitude faster than a Python double loop), then assemble a `scipy.sparse` matrix.
#
# * `decay=False`: **raw co-occurrence counts** (GloVe paper default)
# * `decay=True`: weight by $1/d$ (farther = smaller weight; good as an exercise)
# * You may also **symmetrize** $X \leftarrow X + X^\top$ (paper's window is bidirectional, equivalent to symmetric counts)

# %%
def build_cooc(ids, sent, vocab_size, window=10, decay=False, symmetric=False):
    rows, cols, vals = [], [], []
    for d in range(1, window + 1):
        left, right = ids[:-d], ids[d:]
        valid = sent[:-d] == sent[d:]                        # no sentence crossing
        code = left[valid] * np.int64(vocab_size) + right[valid]
        uniq, cnt = np.unique(code, return_counts=True)
        rows.append(uniq // vocab_size)
        cols.append(uniq % vocab_size)
        vals.append(cnt.astype(np.float64) / d if decay else cnt.astype(np.float64))
    X = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(vocab_size, vocab_size),
    ).tocsr()
    if symmetric:
        X = (X + X.T).tocsr()
    return X

def cooc_stats(X, name=""):
    nnz = X.nnz
    per_word = np.asarray((X > 0).sum(1)).ravel()
    print(f"{name:>12}: nnz {nnz:,} (density {nnz/X.shape[0]**2:.2%})"
          f", max count {X.max():.0f}, mean {X.sum()/nnz:.2f},"
          f" each word co-occurs with {per_word.mean():.0f} words on average")
    return nnz

t0 = time.perf_counter()
X = build_cooc(ids, sent, len(vocab), window=WINDOW)
print(f"co-occurrence build time {time.perf_counter()-t0:.1f}s")
cooc_stats(X, f"window={WINDOW}")

# %%
# Window size controls matrix scale and the "semantic vs syntactic" bias
for w in [2, 5, 10]:
    cooc_stats(build_cooc(ids, sent, len(vocab), window=w), f"window={w}")

# %% [markdown]
# ### 2.1 Glance at the co-occurrence matrix
#
# Take a small set of words and plot their co-occurrence counts (log color scale). Clear block structure appears:
# numbers cluster with numbers, countries with countries.

# %%
words_show = ["king", "queen", "prince", "man", "woman",
              "france", "paris", "germany", "berlin",
              "one", "two", "three", "water", "river", "music", "song"]
words_show = [w for w in words_show if w in word2idx]
idx_show = [word2idx[w] for w in words_show]
sub = X[idx_show][:, idx_show].toarray()

import matplotlib.pyplot as plt
L.setup_matplotlib()
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(np.where(sub > 0, np.log10(sub + 1), np.nan), cmap="viridis")
ax.set_xticks(range(len(words_show))); ax.set_xticklabels(words_show, rotation=90, fontsize=8)
ax.set_yticks(range(len(words_show))); ax.set_yticklabels(words_show, fontsize=8)
ax.set_title("log10(co-occurrence + 1); blank = never co-occur")
fig.colorbar(im, shrink=0.8)
plt.tight_layout(); plt.show()

# %%
# Co-occurrence distribution + shape of the weighting function f(x)
v = X.tocoo().data
print("co-occurrence quantiles 50%/90%/99%/99.9%: "
      + " / ".join(f"{np.percentile(v, q):.1f}" for q in (50, 90, 99, 99.9)))

fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].hist(np.log10(v), bins=50); ax[0].set_xlabel("log10 co-occurrence"); ax[0].set_title("Heavy tail: a few pairs dominate")
xr = np.logspace(0, np.log10(v.max()), 200)
for xmax in [10, 100, 1000]:
    ax[1].plot(xr, np.minimum((xr / xmax) ** 0.75, 1), label=f"xmax={xmax}")
ax[1].set_xscale("log"); ax[1].set_title("weight f(x)=min(1,(x/xmax)^0.75)"); ax[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Train GloVe by hand
#
# Flatten nonzeros into three arrays `(i, j, logX)`, sample a random batch each step (the paper's "SGD over nonzeros"),
# and use the **AdaGrad** optimizer. `nn.Embedding`'s backward automatically accumulates multiple gradients on the same row,
# so the code stays short.
#
# > Tip: train longer / larger corpus and metrics clearly rise. Defaults run a full pass over 5M tokens in ~1~2 minutes.

# %%
class GloVeModel(nn.Module):
    def __init__(self, vocab_size, dim, x_max=100.0, alpha=0.75):
        super().__init__()
        self.w = nn.Embedding(vocab_size, dim)      # word vectors
        self.wt = nn.Embedding(vocab_size, dim)     # context vectors
        self.b = nn.Embedding(vocab_size, 1)
        self.bt = nn.Embedding(vocab_size, 1)
        for emb in (self.w, self.wt):
            nn.init.uniform_(emb.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.bt.weight)
        self.x_max, self.alpha = x_max, alpha

    def forward(self, i, j, logx):
        diff = ((self.w(i) * self.wt(j)).sum(-1)
                + self.b(i).squeeze(-1) + self.bt(j).squeeze(-1) - logx)
        weight = torch.clamp(logx.exp() / self.x_max, max=1.0) ** self.alpha   # f(X_ij)
        return (weight * diff ** 2).mean()

    @torch.no_grad()
    def vectors(self):
        """Paper recommendation: final vector = w + wt (w alone also possible, see exercises)."""
        return (self.w.weight + self.wt.weight).cpu().numpy()

# %%
coo = X.tocoo()
ii = coo.row.astype(np.int64)
jj = coo.col.astype(np.int64)
logx = np.log(coo.data.astype(np.float64)).astype(np.float32)
N = len(ii)
print(f"training terms {N:,}; log X ∈ [{logx.min():.2f}, {logx.max():.2f}], var {logx.var():.3f}"
      f" (smaller var = easier to fit; a reference)")

# %%
BATCH, EPOCHS, LR = 8192, 15, 0.05

glove = GloVeModel(len(vocab), DIM).to(device)
opt = torch.optim.Adagrad(glove.parameters(), lr=LR)
rng = np.random.default_rng(0)
steps_per_epoch = max(N // BATCH, 1)
history = []
t0 = time.perf_counter()

for ep in range(EPOCHS):
    perm = rng.permutation(N)
    running = 0.0
    for s in range(steps_per_epoch):
        sel = perm[s * BATCH : (s + 1) * BATCH]
        loss = glove(
            torch.from_numpy(ii[sel]).to(device),
            torch.from_numpy(jj[sel]).to(device),
            torch.from_numpy(logx[sel]).to(device),
        )
        opt.zero_grad(); loss.backward(); opt.step()
        running += loss.item()
        if s % 50 == 0:
            history.append((ep + s / steps_per_epoch, loss.item()))
    print(f"epoch {ep+1:>2}/{EPOCHS}  weighted MSE {running/steps_per_epoch:.4f}  elapsed {time.perf_counter()-t0:.0f}s")
print(f"total time {time.perf_counter()-t0:.0f}s")

# %%
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(*zip(*history), lw=1)
ax.set_xlabel("epoch"); ax.set_ylabel("weighted MSE"); ax.set_title("GloVe training loss")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Evaluation: GloVe vs word2vec
#
# Same corpus, same vocab, same dimension — compare on WordSim-353 and the Google analogy set.

# %%
G = glove.vectors()
glove_vecs = {w: G[i] for i, w in enumerate(vocab)}

sim_pairs = L.load_similarity()
cats = L.load_analogies(max_per_cat=100)

rows = []
def add_row(name, vecs):
    rho, _ = L.eval_similarity(vecs, sim_pairs, verbose=False)
    acc, _, _ = L.eval_analogies(vecs, cats, verbose=False)
    rows.append(dict(model=name, Spearman=round(rho, 3), analogy_acc=round(acc, 3)))
    print(f"  {name:<28} rho={rho:.3f}  acc={acc:.3f}")

add_row("GloVe (scratch, window=10)", glove_vecs)

from gensim.models import KeyedVectors
for kv_name, label in [("w2v_sg", "word2vec SG (lab 1)"), ("w2v_cbow", "word2vec CBOW (lab 1)")]:
    path = L.ART / f"{kv_name}.kv"
    if path.exists():
        add_row(label, KeyedVectors.load(str(path)))

pd.DataFrame(rows)

# %%
# Save for a unified comparison in Lab 4
kv_out = KeyedVectors(vector_size=DIM)
kv_out.add_vectors(list(glove_vecs), np.stack([glove_vecs[w] for w in glove_vecs]))
kv_out.save(str(L.ART / "glove.kv"))
print("saved", L.ART / "glove.kv")

# %%
words_all, M = L.as_matrix(glove_vecs)
row_of = {w: i for i, w in enumerate(words_all)}
for w in ["king", "france", "dog", "algebra", "physics", "music"]:
    if w not in row_of:
        continue
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sims = M @ M[row_of[w]]
    top = np.argsort(-sims)[:7]
    print(f"{w:>8} ->", [(words_all[i], round(float(sims[i]), 3)) for i in top if words_all[i] != w][:6])

print("\nanalogy (a→b :: c→?)")
for a, b, c in [("man", "king", "woman"), ("greece", "athens", "italy"), ("walk", "walked", "run")]:
    print(f"  {a}→{b} :: {c}→", [(w, round(s, 3)) for w, s in L.analogy_detail(glove_vecs, a, b, c, topn=4)])

# %% [markdown]
# ## 5. Cross-check: swap in `mittens`
#
# A ready-made implementation of the same objective (NumPy, `pip install mittens`). It consumes a **dense** co-occurrence
# matrix, so only small vocabularies fit ($V^2$ floats). Here we take the 2000 most frequent words to check that
# "our implementation" and "the reference implementation" agree.

# %%
try:
    from mittens import GloVe as MittensGloVe

    V_SMALL = 2000
    X_small = X[:V_SMALL, :V_SMALL].toarray().astype(np.float32)
    print(f"small dense matrix {X_small.shape}, {X_small.nbytes/1e6:.0f} MB, nonzero rate {(X_small>0).mean():.1%}")

    t0 = time.perf_counter()
    mg = MittensGloVe(n=DIM, xmax=100, alpha=0.75, learning_rate=0.05,
                      max_iter=100, tol=1e-6, display_progress=0)
    E_small = mg.fit(X_small)
    print(f"mittens trained in {time.perf_counter()-t0:.0f}s, output {E_small.shape}")

    mitt_vecs = {vocab[i]: E_small[i] for i in range(V_SMALL)}
    small_pairs = [(a, b, s) for a, b, s in sim_pairs if a in mitt_vecs and b in mitt_vecs]
    glove_subset = {w: glove_vecs[w] for w in mitt_vecs}
    print(f"Spearman on the same 2000-word subset ({len(small_pairs)} WordSim pairs):")
    print("  mittens      ", end=""); L.eval_similarity(mitt_vecs, small_pairs, verbose=True)
    print("  scratch GloVe", end=""); L.eval_similarity(glove_subset, small_pairs, verbose=True)
    print("  (same objective; differences come from optimization details; scratch uses asymmetric 5M-corpus counts)")

    words_all, M = L.as_matrix(mitt_vecs)
    row_of = {w: i for i, w in enumerate(words_all)}
    for w in ["king", "france", "algebra"]:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sims = M @ M[row_of[w]]
        top = np.argsort(-sims)[:6]
        print(f"  {w:>8} ->", [(words_all[i], round(float(sims[i]), 3)) for i in top if words_all[i] != w][:5])
except ImportError:
    print("mittens not installed (pip install mittens), skipping this section")

# %% [markdown]
# ## 6. Two paradigms side by side
#
# | | word2vec (SGNS) | GloVe |
# |---|---|---|
# | Information source | "prediction" in local windows | global co-occurrence matrix |
# | Objective | binary classification (real context vs noise) | weighted regression on $\log X_{ij}$ |
# | Training | SGD, per-pair updates | AdaGrad, sampling over nonzeros |
# | Pros | fast, memory-light, online/streaming | uses global statistics; rare words benefit |
# | Cons | local only, single pass | must store the matrix; memory grows with corpus |
#
# On the same corpus at similar dims the two are close (Levy & Goldberg 2014 show SGNS implicitly factorizes a
# shifted PMI matrix, so "algorithmic differences" are smaller than expected; **hyperparameters and data size** matter more).
# In this lab's small-corpus + few-epochs setting you will likely see GloVe lagging word2vec — not because the algorithm
# is worse, but because (a) no frequent-word subsampling, (b) few epochs, (c) stopwords dominate the count matrix.
#
# ### Exercise ideas
# 1. `x_max` 10 / 1000; `alpha` 0.5 / 1.0: how do metrics move?
# 2. `decay=True` ($1/d$ weighting) vs raw counts; also try `symmetric=True`.
# 3. **Subsample frequent words before counting co-occurrence** (reuse Lab 2's `subsample_ids`): how do metrics change as the matrix gets sparser?
# 4. Use only $w_i$ (not $w_i+\tilde w_i$) as the word vector and compare.
# 5. Change `WINDOW` from 2 to 10; watch "semantic" vs "syntactic" analogy accuracy trade off.
# 6. Build a PMI matrix with `scipy.sparse` (normalize $X$ then take $\log$) and train on it directly; compare with GloVe.
