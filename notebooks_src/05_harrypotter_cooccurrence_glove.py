# %% [markdown]
# # Lab 5: What the *Harry Potter and the Sorcerer's Stone* co-occurrence matrix looks like, and training GloVe on it
#
# The first four labs used the English text8. This one switches to Chinese, on a book of only **~56k tokens**:
# *Harry Potter and the Sorcerer's Stone* (17 chapters, ~139k Chinese characters).
#
# Goals:
# 1. **Understand the matrix first**: sparsity, heavy tail, which pairs count highest, and that the matrix is nearly low-rank;
# 2. Get embeddings with a **training-free baseline**: PPMI + truncated SVD (classic count-based method);
# 3. Train **GloVe** on the same matrix (sparse sampling + AdaGrad) and compare with the baseline;
# 4. See how a Chinese + translated-text phenomenon (abbreviations/aliases diluting counts) affects results.
#
# The data come from two scripts:
# ```bash
# python prepare_harrypotter.py --char        # → data/harrypotter_words.txt / harrypotter_chars.txt
# python build_harrypotter_cooc.py            # → data/harrypotter_cooc_{word,char}_w{2,5,10}.npz
# ```

# %%
import sys, time
from pathlib import Path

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

# %%
M_word = {w: L.load_cooc(ROOT / "data" / f"harrypotter_cooc_word_w{w}.npz") for w in (2, 5, 10)}
M_char = {w: L.load_cooc(ROOT / "data" / f"harrypotter_cooc_char_w{w}.npz") for w in (2, 5, 10)}

for name, d in [("word", M_word), ("char", M_char)]:
    for w, (vocab, X) in d.items():
        print(f"{name} window={w:<2} vocab {len(vocab):>6,}  matrix {X.shape[0]:>6,}²  nnz {X.nnz:>9,}  memory {X.data.nbytes/1e6:.1f} MB")

vocab_w, X_w5 = M_word[5]
w2i = {w: i for i, w in enumerate(vocab_w)}
vocab_c, X_c5 = M_char[5]
c2i = {c: i for i, c in enumerate(vocab_c)}

# %% [markdown]
# ## 1. What the matrix "looks like"
#
# ### 1.1 How sparsity changes with the window
#
# Larger window → each word gets more neighbors, nonzeros grow ~linearly; but relative to $V^2$ it stays extremely sparse
# (word-level 0.08% → 0.33%, char-level 1.3% → 4.5%). That's why **word-level must be stored sparse**, while char-level can be dense.

# %%
rows = []
for level, d in [("word", M_word), ("char", M_char)]:
    for w, (v, X) in d.items():
        per_word = np.asarray((X > 0).sum(1)).ravel()
        rows.append(dict(granularity=level, window=w, vocab=len(v), nnz=X.nnz,
                         density=round(X.nnz / X.shape[0] ** 2, 5),
                         max_count=int(X.max()),
                         mean_neighbors=round(float(per_word.mean()), 1),
                         median_neighbors=int(np.median(per_word)),
                         dense_MB=round(X.shape[0] ** 2 * 4 / 1e6, 1)))
pd.DataFrame(rows)

# %%
import matplotlib.pyplot as plt
L.setup_matplotlib()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for level, d, style in [("word", M_word, "o-"), ("char", M_char, "s--")]:
    ws = sorted(d)
    axes[0].plot(ws, [d[w][1].nnz / 1e4 for w in ws], style, label=level)
    axes[1].plot(ws, [np.asarray((d[w][1] > 0).sum(1)).ravel().mean() for w in ws], style, label=level)
axes[0].set_xlabel("window w"); axes[0].set_ylabel("nonzeros (x10k)"); axes[0].set_title("Matrix size vs window")
axes[1].set_xlabel("window w"); axes[1].set_ylabel("mean neighbors per word"); axes[1].set_title("Neighbors vs window")
for ax in axes: ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 1.2 Count distribution: a heavy tail
#
# More than half of all pairs co-occur only **once**, while `哈利-说` ("Harry said") has 131 (w5). That's two orders of magnitude.
# This directly motivates three GloVe design choices: **fit log**, **weight f(x) to suppress frequent pairs**, **bias terms absorbing frequency**.

# %%
vals = X_w5.data
order = np.argsort(-vals)
cum_energy = np.cumsum(vals[order]) / vals.sum()
print(f"word-level w5: {X_w5.nnz:,} nonzeros, {vals.sum():,.0f} co-occurrences total")
print(f"  median {np.median(vals):.0f}, 90th pct {np.percentile(vals, 90):.0f}, max {vals.max():.0f}")
for frac in (1e-4, 1e-3, 1e-2, 0.1):
    k = max(int(len(vals) * frac), 1)
    print(f"  top {frac:.2%} pairs ({k:,}) account for {cum_energy[k-1]:.1%} of all co-occurrences")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].hist(np.log10(vals), bins=60, color="#4c72b0")
axes[0].set_xlabel("log10(co-occurrence)"); axes[0].set_ylabel("#pairs"); axes[0].set_title("Word-level w5 co-occurrence distribution")
axes[1].plot(np.linspace(0, 1, len(cum_energy)), cum_energy, color="#c44e52")
axes[1].set_xlabel("pairs (fraction, sorted by count desc)"); axes[1].set_ylabel("cumulative co-occurrence share")
axes[1].set_title("A few pairs contribute most counts"); axes[1].grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 1.3 Heatmap: a handful of characters and magic items
#
# Left: raw counts (log color scale). Right: row-normalized $P(j\mid i)$, i.e. "among windows mentioning $i$, the fraction containing $j$".
# Row normalization reveals **structure** better: relations like `维能 → 姨丈/姨妈/达德里`, `哈利 → 罗恩/荷米恩/哈格力` pop out.

# %%
group = ["哈利", "罗恩", "荷米恩", "哈格力", "丹伯多", "史纳皮", "马尔夫", "达德里",
         "维能", "霍格瓦彻", "格林芬顿", "史林德林", "点金石", "魔杖", "扫帚", "快迪斯",
         "教授", "魔法", "猫头鹰", "独角兽"]
group = [w for w in group if w in w2i]
idx = [w2i[w] for w in group]
sub = X_w5[idx][:, idx].toarray()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
im0 = axes[0].imshow(np.where(sub > 0, np.log10(sub + 1), np.nan), cmap="viridis")
axes[0].set_title("log10(co-occurrence + 1)")
row_norm = sub / np.maximum(sub.sum(1, keepdims=True), 1e-9)
im1 = axes[1].imshow(row_norm, cmap="magma")
axes[1].set_title("Row-normalized P(j|i)")
for ax in axes:
    ax.set_xticks(range(len(group))); ax.set_xticklabels(group, rotation=90, fontsize=8)
    ax.set_yticks(range(len(group))); ax.set_yticklabels(group, fontsize=8)
fig.colorbar(im0, ax=axes[0], shrink=.8); fig.colorbar(im1, ax=axes[1], shrink=.8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 1.4 Who co-occurs most
#
# `哈利-说` ranks first ("Harry said" is a stock phrase), followed by `罗恩-说`, `麦康娜-教授`, `维能-姨丈`.
# **Note**: these top pairs are almost all "character + stock phrase/title"; they contribute most counts but carry almost no
# meaning. So using raw counts as similarity does not work.

# %%
coo = X_w5.tocoo()
top = np.argsort(-coo.data)[:25]
pairs = [(vocab_w[coo.row[k]], vocab_w[coo.col[k]], coo.data[k]) for k in top]
for a, b, c in pairs[:12]:
    print(f"  {a} — {b}: {int(c)}")

fig, ax = plt.subplots(figsize=(7, 4))
labels = [f"{a}-{b}" for a, b, _ in pairs[::-1]]
ax.barh(labels, [c for _, _, c in pairs[::-1]], color="#4c72b0")
ax.set_xlabel("co-occurrence count"); ax.set_title("Word-level w5: top-25 pairs by count")
ax.tick_params(labelsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 1.5 One row = a word's "context profile"
#
# Look at the top neighbors in one matrix row. At this stage it's still **counts**: `魔杖` (wand)'s neighbors are high-frequency
# function words like "说/地/把", because the text is full of them — **raw counts cannot capture "this is a casting tool"**.
# The next two steps (PPMI normalization / embedding training) are exactly what fix this.

# %%
def row_top(X, vocab, word, topn=8):
    i = {w: k for k, w in enumerate(vocab)}.get(word)
    if i is None:
        return f"{word}: not in vocab"
    row = X[i].toarray().ravel()
    order = np.argsort(-row)[: topn + 1]
    return [(vocab[k], int(row[k])) for k in order if vocab[k] != word and row[k] > 0][:topn]

for w in ["哈利", "罗恩", "荷米恩", "哈格力", "丹伯多", "史纳皮", "点金石", "霍格瓦彻"]:
    print(f"{w:>5} neighbors:", row_top(X_w5, vocab_w, w))

# %% [markdown]
# ### 1.6 Key observation: the matrix is nearly low-rank
#
# Run SVD and look at the singular-value decay. The first few dozen singular values capture most of the energy — meaning
# "co-occurrence relations among words have only a few degrees of freedom". **This is why 100-dim vectors can represent 10k words**,
# and a concrete version of "word2vec ≈ implicit matrix factorization" (Levy & Goldberg 2014).

# %%
from sklearn.utils.extmath import randomized_svd

t0 = time.perf_counter()
with np.errstate(divide="ignore", over="ignore", invalid="ignore"):   # silence Accelerate FP warnings
    U, S, Vt = randomized_svd(X_w5, n_components=100, random_state=0)
print(f"randomized SVD(100) took {time.perf_counter()-t0:.1f}s")

energy = np.cumsum(S ** 2) / np.sum(S ** 2)
for k in (10, 50, 100):
    print(f"  top {k:>3} singular values capture {energy[k-1]:.1%} of energy")
print(f"  singular value #1 / #100 = {S[0]/S[-1]:.0f}x")

fig, ax = plt.subplots(figsize=(5.5, 3))
ax.semilogy(S, "o-", ms=3)
ax.set_xlabel("singular value index"); ax.set_ylabel("singular value (log)"); ax.set_title("Singular-value spectrum: fast decay")
ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. Embeddings without training: PPMI + SVD
#
# The classic count-based method, two steps:
#
# 1. **PPMI** (positive pointwise mutual information): association strength of $w_i$ and $w_j$, subtracting "they meet because both are frequent":
#    $$\mathrm{PMI}(i,j)=\log\frac{P(i,j)}{P(i)P(j)},\qquad \mathrm{PPMI}=\max(\mathrm{PMI},0)$$
#    The denominator's $P(j)$ usually uses a smoothed version $P_\alpha(j)\propto c_j^{0.75}$ (Levy & Goldberg; equivalent to
#    handling frequent words), which down-weights words like "说/地/把".
# 2. Apply **truncated SVD** to the PPMI matrix to get $d$-dim dense vectors (a low-rank denoising step).
#
# No gradient descent needed; results in seconds — a convincing baseline.

# %%
def ppmi(X: sp.csr_matrix, alpha: float = 0.75) -> sp.csr_matrix:
    """PPMI with context distribution smoothing (alpha=0.75).

        PMI(i,j) = log[ P(i,j) / (P(i) * P_alpha(j)) ]
                 = log[ X_ij / (row_i * P_alpha(j)) ]        # total cancels out
        PPMI     = max(PMI, 0)
    P_alpha(j) ∝ col_j^alpha / Σ col^alpha —— raise to the 0.75 power to dampen frequent context words,
    equivalent to what f(x)/subsampling does in GloVe.
    """
    X = X.tocsr()
    row_sum = np.asarray(X.sum(1)).ravel()
    col_sum = np.asarray(X.sum(0)).ravel()
    p_col = np.maximum(col_sum, 0.0) ** alpha
    p_col = p_col / p_col.sum()
    coo = X.tocoo()
    denom = row_sum[coo.row] * p_col[coo.col]
    pmi = np.log(np.maximum(coo.data, 1e-12) / np.maximum(denom, 1e-12))
    pmi = np.maximum(pmi, 0.0).astype(np.float32)
    return sp.csr_matrix((pmi, (coo.row, coo.col)), shape=X.shape)

t0 = time.perf_counter()
P = ppmi(X_w5)
print(f"PPMI took {time.perf_counter()-t0:.1f}s | nnz {P.nnz:,} (raw {X_w5.nnz:,})")
# Note: the highest PPMI overall are often obscure pairs seen only once (PMI is very sensitive to low frequency).
# So look at the top only among pairs with co-occurrence >= 20:
Pc, Xc = P.tocoo(), X_w5.tocoo()
mask = Xc.data >= 20
order = np.argsort(-np.where(mask, Pc.data, -1))[:12]
print("top-12 PPMI (co-occurrence >= 20):")
for k in order:
    if mask[k]:
        print(f"  {vocab_w[Pc.row[k]]}—{vocab_w[Pc.col[k]]}: pmi={Pc.data[k]:.2f}, count {int(Xc.data[k])}")

# %%
from sklearn.decomposition import TruncatedSVD

t0 = time.perf_counter()
with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
    svd = TruncatedSVD(n_components=100, random_state=0)
    Z = svd.fit_transform(P)
print(f"TruncatedSVD took {time.perf_counter()-t0:.1f}s | explained variance {svd.explained_variance_ratio_.sum():.3f}")
ppmi_vecs = {w: Z[i] for i, w in enumerate(vocab_w)}

def make_lookup(vecs):
    """Return a "nearest-neighbor" function (matrix built once)."""
    words, M = L.as_matrix(vecs)
    row = {w: i for i, w in enumerate(words)}
    def lookup(w, topn=8):
        if w not in row:
            return []
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sims = M @ M[row[w]]
        order = np.argsort(-sims)[: topn + 1]
        return [(words[i], round(float(sims[i]), 3)) for i in order if words[i] != w][:topn]
    return lookup

look = make_lookup(ppmi_vecs)
for w in ["哈利", "罗恩", "哈格力", "点金石", "魔杖", "史纳皮"]:
    print(f"{w:>5} →", look(w, 6))

# %% [markdown]
# Compare with section 1.5: **same rows of data**, but after PPMI the neighbors of `魔杖` change from "说/地/把" to magic-item / casting words**.
# That is the "semanticization" brought by "normalization + low rank". Note the first dimension of PPMI+SVD often encodes "frequency",
# which can pollute similarity (exercise: drop the first dimension and compare).

# %% [markdown]
# ## 3. Train GloVe on the same matrix
#
# The objective is identical to `03_glove.ipynb`, only the data switches to Chinese:
# $$ J=\sum_{ij} f(X_{ij})\big(w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij}\big)^2 $$
#
# Two changes for small corpora:
# * `x_max=10` (the default 100 targets billions of tokens; here the max count is only 131, so 100 would crush almost all
#   pair weights to a tiny value and nothing would learn);
# * `epochs=30` (only 56k tokens, ~200k nonzeros (w5); go over it several times).

# %%
class GloVeModel(nn.Module):
    def __init__(self, vocab_size, dim, x_max=10.0, alpha=0.75):
        super().__init__()
        self.w = nn.Embedding(vocab_size, dim)
        self.wt = nn.Embedding(vocab_size, dim)
        self.b = nn.Embedding(vocab_size, 1)
        self.bt = nn.Embedding(vocab_size, 1)
        for emb in (self.w, self.wt):
            nn.init.uniform_(emb.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.bt.weight)
        self.x_max, self.alpha = x_max, alpha

    def forward(self, i, j, logx):
        diff = ((self.w(i) * self.wt(j)).sum(-1)
                + self.b(i).squeeze(-1) + self.bt(j).squeeze(-1) - logx)
        weight = torch.clamp(logx.exp() / self.x_max, max=1.0) ** self.alpha
        return (weight * diff ** 2).mean()

    @torch.no_grad()
    def vectors(self):
        return (self.w.weight + self.wt.weight).cpu().numpy()


def train_glove(X, dim=100, epochs=30, batch=8192, lr=0.05, x_max=10.0, alpha=0.75, seed=0):
    """Train GloVe on a sparse co-occurrence matrix; return (model, history)."""
    coo = X.tocoo()
    ii = coo.row.astype(np.int64)
    jj = coo.col.astype(np.int64)
    logx = np.log(coo.data.astype(np.float64)).astype(np.float32)
    N = len(ii)

    model = GloVeModel(X.shape[0], dim, x_max=x_max, alpha=alpha).to(device)
    opt = torch.optim.Adagrad(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    steps = max(N // batch, 1)
    history, t0 = [], time.perf_counter()
    for ep in range(epochs):
        perm = rng.permutation(N)
        run = 0.0
        for s in range(steps):
            sel = perm[s * batch : (s + 1) * batch]
            loss = model(torch.from_numpy(ii[sel]).to(device),
                         torch.from_numpy(jj[sel]).to(device),
                         torch.from_numpy(logx[sel]).to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            run += loss.item()
        history.append((ep + 1, run / steps))
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1:>2}/{epochs}  loss {run/steps:.4f}  ({time.perf_counter()-t0:.0f}s)")
    print(f"  done: {epochs} epochs, {N:,} terms, {time.perf_counter()-t0:.0f}s")
    return model, history

# %%
print("=== word-level GloVe (window=5, dim=100, x_max=10)")
t0 = time.perf_counter()
glove_w, hist_w = train_glove(X_w5, dim=100, epochs=30, x_max=10.0)
Gw = glove_w.vectors()
glove_w_vecs = {w: Gw[i] for i, w in enumerate(vocab_w)}

# %%
fig, ax = plt.subplots(figsize=(5.5, 3))
ax.plot(*zip(*hist_w), "o-", ms=3)
ax.set_xlabel("epoch"); ax.set_ylabel("weighted MSE"); ax.set_title("Word-level GloVe training loss")
ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

look_g = make_lookup(glove_w_vecs)
print("GloVe word-level neighbors:")
for w in ["哈利", "罗恩", "荷米恩", "哈格力", "丹伯多", "史纳皮", "点金石"]:
    print(f"  {w:>5} →", look_g(w, 6))

# %% [markdown]
# ### 3.1 Char-level GloVe (also checks the impact of "tokenization errors")
#
# Word-level models suffer most from tokenization errors (proper names get split, e.g. "哈格力" into "哈/格/力").
# Char-level has no segmentation error, but each "word" carries less information. Comparing both shows the effect of granularity.

# %%
print("=== char-level GloVe (window=5, dim=100, x_max=10)")
glove_c, hist_c = train_glove(X_c5, dim=100, epochs=30, x_max=10.0)
Gc = glove_c.vectors()
glove_c_vecs = {c: Gc[i] for i, c in enumerate(vocab_c)}
look_c = make_lookup(glove_c_vecs)

# Char-level has no "words"; look at neighbors of single characters
for c in list("哈罗荷格丹史点魔"):
    print(f"  「{c}」→", look_c(c, 8))

# %%
# Save for later notebooks / downstream tasks
from gensim.models import KeyedVectors

for name, vecs, dim in [("harrypotter_glove_w5", glove_w_vecs, 100), ("harrypotter_glove_char_w5", glove_c_vecs, 100)]:
    kv = KeyedVectors(vector_size=dim)
    kv.add_vectors(list(vecs), np.stack([vecs[w] for w in vecs]))
    kv.save(str(L.ART / f"{name}.kv"))
print("saved:", *(f.name for f in sorted(L.ART.glob("harrypotter_*.kv"))))

# %% [markdown]
# ## 4. Three vector spaces side by side
#
# ### 4.1 Neighbor-table comparison (qualitative)

# %%
targets = ["哈利", "罗恩", "荷米恩", "哈格力", "丹伯多", "点金石", "霍格瓦彻"]
lut = {"raw co-occurrence": None, "PPMI+SVD": look, "GloVe": look_g}
rows = []
for w in targets:
    for name, fn in lut.items():
        if fn is None:
            nb = [x[0] for x in row_top(X_w5, vocab_w, w, topn=5)]
        else:
            nb = [x[0] for x in fn(w, 5)]
        rows.append(dict(query=w, model=name, nearest=" / ".join(nb)))
pd.DataFrame(rows).pivot(index="query", columns="model", values="nearest")

# %% [markdown]
# ### 4.2 Quantitative evaluation: a hand-written *Harry Potter and the Sorcerer's Stone* similarity set
#
# Chinese has no ready-made WordSim-353, so we hand-write 24 human-scored pairs (0–10),
# same format as `data/wordsim353.txt`; the metric is still **Spearman**.
# Scores are subjective; focus on **whether models agree** and whether results match intuition, not absolute values.

# %%
HP_SIM = [
    ("哈利", "罗恩", 8.0), ("哈利", "荷米恩", 8.0), ("罗恩", "荷米恩", 8.5), ("哈利", "哈格力", 7.5),
    ("哈利", "马尔夫", 2.0), ("哈利", "达德里", 2.5), ("维能", "帕尤妮亚", 9.0), ("维能", "达德里", 8.5),
    ("帕尤妮亚", "达德里", 8.5), ("姨丈", "姨妈", 8.5), ("丹伯多", "麦康娜", 7.5), ("麦康娜", "史纳皮", 6.5),
    ("史纳皮", "屈拉", 5.5), ("丹伯多", "福尔得摩特", 1.5), ("福尔得摩特", "那个人", 9.5),
    ("霍格瓦彻", "格林芬顿", 7.0), ("格林芬顿", "史林德林", 3.5), ("点金石", "魔杖", 4.0),
    ("魔杖", "咒语", 7.5), ("扫帚", "快迪斯", 8.0), ("猫头鹰", "信", 6.5), ("独角兽", "龙", 6.0),
    ("教授", "老师", 9.0), ("说", "道", 9.5),
]
oov = sorted({w for a, b, _ in HP_SIM for w in (a, b) if w not in w2i})
print(f"{len(HP_SIM)} pairs; words not in vocab: {oov if oov else 'none'}")

rows = []
for name, vecs in [("PPMI+SVD (word w5)", ppmi_vecs), ("GloVe word (w5)", glove_w_vecs),
                   ("GloVe char (w5)", glove_c_vecs)]:
    try:
        rho, cov = L.eval_similarity(vecs, HP_SIM, verbose=False)
    except RuntimeError as e:          # char-level vocab only has single chars, so word pairs are mostly OOV
        print(f"  {name:<20} skipped: {e}")
        continue
    rows.append(dict(model=name, Spearman=round(rho, 3), coverage=f"{cov:.0%}", valid_pairs=int(cov * len(HP_SIM))))
    print(f"  {name:<20} Spearman={rho:.3f}  coverage {cov:.0%}")
pd.DataFrame(rows)

# %% [markdown]
# ### 4.3 t-SNE: do characters cluster together?
#
# Take a set of characters/houses/magic items and see which words each model groups together.
# (Word-level OOV words are skipped automatically.)

# %%
people = """哈利 罗恩 荷米恩 哈格力 丹伯多 麦康娜 史纳皮 屈拉 马尔夫 达德里 维能 帕尤妮亚 尼维尔 福尔得摩特 那个人
点金石 魔杖 扫帚 快迪斯 咒语 猫头鹰 独角兽 龙 魔法 教授
霍格瓦彻 格林芬顿 史林德林 姨丈 姨妈""".split()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
L.tsne_scatter(axes[0], ppmi_vecs, people, title="PPMI+SVD (word w5)", perplexity=10)
L.tsne_scatter(axes[1], glove_w_vecs, people, title="GloVe word (w5)", perplexity=10)
# Char-level model has only single chars; here check "character neighbors" (first 60 frequent chars)
L.tsne_scatter(axes[2], glove_c_vecs, list("哈罗荷格丹史点魔说法咒地"), title="GloVe char (w5)", perplexity=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Conclusions & exercises
#
# **Conclusions**
#
# 1. The co-occurrence matrix is extremely sparse and heavy-tailed: over half of pairs occur only once, while `哈利-说` has 131 (w5).
#    Raw counts as similarity are useless (`魔杖`'s neighbors are all function words like "说/地/把").
# 2. PPMI normalization + truncated SVD gives decent vectors **without training**, and the first dim is often "frequency".
# 3. GloVe on small corpora needs a smaller `x_max` (100 → 10) and more epochs, or it won't learn.
# 4. A Chinese + translated-text trap: **abbreviations/aliases dilute counts**. `哈利` appears 1381 times, while the full written form
#    `哈利波特` almost never appears; one character also has several names (`福尔得摩特` 35, `那个人` 28, `伏地魔` 0),
#    so `哈利-福尔得摩特` — a genuinely important co-occurrence — has almost no signal.
#
# **Hands-on experiments**
#
# 1. **Alias normalization**: rebuild the matrix from the normalized corpus and retrain; compare neighbors and Spearman
#    ```bash
#    python build_harrypotter_cooc.py --input data/harrypotter_words_alias.txt --min-count 5
#    ```
#    Then `L.load_cooc('data/harrypotter_cooc_word_w5.npz')` (it will be overwritten, so back up the original first).
# 2. **Effect of window**: train one model each for `X_w2 / X_w5 / X_w10`; watch "syntactic neighbors (who touches whom)" vs
#    "semantic neighbors (who belongs to the same class)" trade off. Char-level w2 should pull pairs like "哈/利" together.
# 3. **`x_max` sensitivity**: run 10 / 30 / 100 and plot the Spearman curve.
# 4. **Drop the first principal component** before computing similarity (All-but-the-Top); does the metric improve?
# 5. **Compare with word2vec**: `gensim.models.Word2Vec(corpus, ...)` can read `harrypotter_words.txt` directly; same corpus,
#    same dimension, compare its neighbors with GloVe's.
# 6. **Downstream task**: classify "which chapter belongs to which character" with mean vectors (chapter text → mean vector → cluster);
#    see whether the clusters over 17 chapters match character appearances.
