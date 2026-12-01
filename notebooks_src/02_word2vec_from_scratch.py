# %% [markdown]
# # Lab 2: word2vec from scratch (SGNS in PyTorch)
#
# In the previous lab `gensim` did everything in one line; here we take it apart:
#
# **Skip-gram objective**: given a center word $w_t$, make context words $w_{t+j}$ more probable:
# $$ \max \sum_{t}\sum_{-c\le j\le c, j\ne 0} \log p(w_{t+j}\mid w_t) $$
#
# A full softmax over the vocabulary (hundreds of thousands of classes) is too slow. **Negative sampling (SGNS)**
# turns it into binary classification: use logistic regression to separate "real context words" from $K$ words sampled
# from a noise distribution $P_n(w)\propto U(w)^{3/4}$:
# $$ \mathcal{L} = -\log\sigma(u_c^\top v_o) - \sum_{k=1}^{K}\log\sigma(-u_c^\top v_{n_k}) $$
#
# Four pieces we implement by hand:
# 1. **Vocab + frequent-word subsampling** (drop the/of with probability $\propto \sqrt{t/f}$)
# 2. **Training-pair sampling** (sliding window yields `(center, context)`)
# 3. **Negative distribution** $U^{3/4}$ + loss
# 4. **Training loop** (runs on MPS/GPU) and compare with gensim

# %%
import sys, time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path.cwd()
ROOT = HERE.parent if (HERE.parent / "wvlab.py").exists() else HERE
sys.path.insert(0, str(ROOT))
import wvlab as L

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("torch:", torch.__version__, "| device:", device)
torch.manual_seed(0); np.random.seed(0)

# %% [markdown]
# ## 1. Corpus → vocab → id sequence
#
# Keep only words with count ≥ `MIN_COUNT`; the rest map to `<unk>` (here simply dropped for simplicity).

# %%
corpus = L.load_text8(5_000_000)               # 5M tokens; much larger gets noticeably slower (~10s per epoch)
MIN_COUNT = 10

flat = [w for s in corpus for w in s]
counter = Counter(flat)
vocab = [w for w, c in counter.most_common() if c >= MIN_COUNT]
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = vocab
counts = np.array([counter[w] for w in vocab], dtype=np.float64)
print(f"total tokens {len(flat):,} → vocab {len(vocab):,} (min_count={MIN_COUNT})")
print("first 10:", vocab[:10], "... last 5:", vocab[-5:])

# %% [markdown]
# ## 2. Frequent-word subsampling
#
# Keep probability $P_\text{keep}(w)=\left(\sqrt{f(w)/t}+1\right)\cdot t/f(w)$, with $t$ commonly `1e-4`.
# The higher the frequency $f$, the more likely to be dropped; when $f<t$ it is almost always kept.

# %%
def subsample_ids(corpus, word2idx, counts, t=1e-4, seed=0):
    """Return (id array, sentence-id array). Randomly drop frequent words by P_keep."""
    rng = np.random.default_rng(seed)
    freqs = counts / counts.sum()
    keep_prob = (np.sqrt(freqs / t) + 1) * t / freqs
    keep_prob = np.clip(keep_prob, 0, 1)

    ids, sent = [], []
    for si, sentence in enumerate(corpus):
        arr = np.array([word2idx[w] for w in sentence if w in word2idx], dtype=np.int64)
        if arr.size == 0:
            continue
        mask = rng.random(arr.size) < keep_prob[arr]
        ids.append(arr[mask])
        sent.append(np.full(mask.sum(), si, dtype=np.int32))
    return np.concatenate(ids), np.concatenate(sent)

ids, sent_ids = subsample_ids(corpus, word2idx, counts)
print(f"tokens after subsampling: {len(ids):,} (kept {len(ids)/len(flat):.1%})")
top20 = np.argsort(-counts)[:20]
pd_keep = dict(zip([vocab[i] for i in top20],
                   np.round(np.clip((np.sqrt(counts/counts.sum()/1e-4)+1)*1e-4/(counts/counts.sum()),0,1)[top20], 3)))
print("keep probability of frequent words:", pd_keep)

# %% [markdown]
# ## 3. Negative-sampling distribution $U^{3/4}$
#
# The paper found that raising frequencies to the 0.75th power lets rare words be drawn more often, which works clearly
# better (mitigates frequent-word domination).

# %%
unigram = counts ** 0.75
neg_probs = unigram / unigram.sum()
cum_neg = np.cumsum(neg_probs)
cum_neg /= cum_neg[-1]

rank = np.argsort(-counts)
print("top-10 words (as negatives):", [(vocab[i], round(neg_probs[i], 5)) for i in rank[:10]])
print("negative prob of rarest word vs most frequent: {:.1e}x".format(neg_probs[rank[-1]] / neg_probs[rank[0]]))

# %%
import matplotlib.pyplot as plt
L.setup_matplotlib()
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].loglog(counts[rank], label="raw frequency U")
ax[0].loglog(unigram[rank] / unigram.sum(), label="U^0.75")
ax[0].legend(); ax[0].set_title("Negative-sampling distribution"); ax[0].set_xlabel("rank")
ax[1].hist(np.log10(counts), bins=40); ax[1].set_xlabel("log10 frequency"); ax[1].set_title("Frequency histogram")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Sampling training pairs
#
# To save memory we don't materialize all `(center, context)` pairs; instead, **draw a batch each step**:
# pick a random center position → random offset `j ∈ [1, window]` (either direction) → require no sentence crossing.
# This approximates "sampling windows uniformly by frequency" and is equivalent to scanning every window
# (each step is an unbiased estimate).

# %%
def sample_pairs(ids, sent_ids, batch_size, window, rng):
    """Return (center ids, context ids), both vocab indices."""
    N = len(ids)
    center = rng.integers(0, N, size=batch_size)              # positions
    offset = rng.integers(1, window + 1, size=batch_size) * rng.choice([-1, 1], size=batch_size)
    ctx = center + offset
    ok = (ctx >= 0) & (ctx < N) & (sent_ids[np.clip(ctx, 0, N - 1)] == sent_ids[center])
    return ids[center[ok]], ids[ctx[ok]]                      # position → word id

def sample_negatives(shape, cum_probs, rng):
    return np.searchsorted(cum_probs, rng.random(shape)).astype(np.int64)

rng = np.random.default_rng(0)
c, o = sample_pairs(ids, sent_ids, 8, 5, rng)
print("example pairs:", [(idx2word[i], idx2word[j]) for i, j in zip(c, o)])
n = sample_negatives((3, 5), cum_neg, rng)
print("example negatives (5 noise words for the 1st center):", [idx2word[i] for i in n[0]])

# %% [markdown]
# ## 5. Model and loss
#
# * $U\in\mathbb{R}^{V\times d}$: center-word vectors (what we use after training; like gensim's `wv`)
# * $V\in\mathbb{R}^{V\times d}$: context/output vectors (intermediate)
# * Negatives share the same $V$, so one batch can be done as a matrix multiply

# %%
class SGNS(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.u = nn.Embedding(vocab_size, dim)     # center
        self.v = nn.Embedding(vocab_size, dim)     # context (shared with negatives)
        bound = 0.5 / dim
        nn.init.uniform_(self.u.weight, -bound, bound)
        nn.init.zeros_(self.v.weight)

    def loss(self, center, ctx, neg):
        u = self.u(center)                          # (B, d)
        v_pos = self.v(ctx)                         # (B, d)
        v_neg = self.v(neg)                         # (B, K, d)
        pos = (u * v_pos).sum(-1)                   # (B,)
        negs = torch.bmm(v_neg, u.unsqueeze(-1)).squeeze(-1)   # (B, K)
        # -log σ(pos) - Σ log σ(-neg) = softplus(-pos) + Σ softplus(neg)
        return F.softplus(-pos).mean() + F.softplus(negs).sum(-1).mean()

DIM, WINDOW, K_NEG = 100, 5, 5
model = SGNS(len(vocab), DIM).to(device)
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
print(model)
print("trainable params:", sum(p.numel() for p in model.parameters()))

# %% [markdown]
# ## 6. Training loop
#
# One epoch ≈ `N / batch` steps; each step is a single forward+backward, and only the rows touched by the gradient update.

# %%
BATCH = 4096
EPOCHS = 5
steps_per_epoch = len(ids) // BATCH
rng = np.random.default_rng(0)
history = []
t0 = time.perf_counter()

for ep in range(EPOCHS):
    running, seen = 0.0, 0
    # resample once per epoch (equivalent to "scan the corpus again" in random order)
    for step in range(steps_per_epoch):
        ci, oi = sample_pairs(ids, sent_ids, BATCH, WINDOW, rng)
        if len(ci) == 0:
            continue
        ni = sample_negatives((len(ci), K_NEG), cum_neg, rng)
        loss = model.loss(
            torch.from_numpy(ci).to(device),
            torch.from_numpy(oi).to(device),
            torch.from_numpy(ni).to(device),
        )
        opt.zero_grad(); loss.backward(); opt.step()
        running += loss.item(); seen += 1
        if step % 100 == 0:
            history.append((ep + step / steps_per_epoch, loss.item()))
    print(f"epoch {ep+1}/{EPOCHS}  mean loss {running/seen:.4f}  "
          f"elapsed {time.perf_counter()-t0:.1f}s")

print(f"total time {time.perf_counter()-t0:.1f}s")

# %%
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(*zip(*history)); ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("SGNS training loss")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. What did we learn?
#
# Take the trained center-word vectors (L2-normalized for cosine), pack into a `{word: vector}` dict,
# and reuse the evaluation functions in `wvlab`.

# %%
with torch.no_grad():
    U = model.u.weight.detach().cpu().numpy()
vecs = {w: U[i] for i, w in enumerate(idx2word)}

words_all, M = L.as_matrix(vecs)          # normalized vocab matrix
row = {w: i for i, w in enumerate(words_all)}

def nearest(w, topn=6):
    if w not in row:
        return []
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sims = M @ M[row[w]]
    order = np.argsort(-sims)[: topn + 1]
    return [(words_all[i], round(float(sims[i]), 3)) for i in order if words_all[i] != w][:topn]

for w in ["king", "france", "dog", "algebra", "physics", "music"]:
    print(f"{w:>8} ->", nearest(w))

print("\nanalogy (a→b :: c→?)")
for a, b, c in [("man", "king", "woman"), ("greece", "athens", "italy"), ("walk", "walked", "run")]:
    print(f"  {a}→{b} :: {c}→", L.analogy_detail(vecs, a, b, c, topn=4))

# %% [markdown]
# ## 8. Compare with gensim (same corpus)
#
# Train gensim's word2vec on exactly the same corpus and compare the two implementations on the two standard metrics.

# %%
from gensim.models import Word2Vec

with L.quiet():
    gs = Word2Vec(corpus, vector_size=DIM, window=WINDOW, min_count=MIN_COUNT,
                  sg=1, negative=K_NEG, sample=1e-4, epochs=EPOCHS, workers=8, seed=0)

sim_pairs = L.load_similarity()
cats = L.load_analogies(max_per_cat=100)

rows = []
for name, model_vecs in [("scratch SGNS (PyTorch)", vecs), ("gensim Word2Vec", gs.wv)]:
    rho, cov_s = L.eval_similarity(model_vecs, sim_pairs, verbose=False)
    acc, _, cov_a = L.eval_analogies(model_vecs, cats, verbose=False)
    rows.append(dict(model=name, Spearman=round(rho, 3), analogy_acc=round(acc, 3),
                     coverage=f"{cov_s:.0%}/{cov_a:.0%}"))
    print(f"  {name:<20} rho={rho:.3f} acc={acc:.3f}")

# %%
import pandas as pd
pd.DataFrame(rows)

# %%
# Save as gensim KeyedVectors for a unified comparison in Lab 4
from gensim.models import KeyedVectors

kv_out = KeyedVectors(vector_size=DIM)
kv_out.add_vectors(list(vecs), np.stack([vecs[w] for w in vecs]))
kv_out.save(str(L.ART / "sgns_scratch.kv"))
print("saved", L.ART / "sgns_scratch.kv", "| vocab", len(kv_out))

# %% [markdown]
# The gap comes mainly from implementation details, not a "different algorithm":
#
# * gensim uses **SGD** (update per pair) instead of Adam's large batches; for sparse embedding updates,
#   per-pair updates often converge more stably and faster.
# * gensim also has dynamic windows, cross-sentence handling, different init, and mixes center/context vectors.
# * Our batch runs only 3 epochs, far fewer samples than gensim actually sees.
#
# To catch up: **increase epochs / corpus**, or switch to SGD with a linearly decaying learning rate.

# %% [markdown]
# ## 9. Exercise ideas
#
# 1. **Remove subsampling** (`t=1`): how do the metrics change? What do neighbors of frequent words look like?
# 2. **Change the negative distribution** to uniform: how do loss curve and metrics change?
# 3. **Add CBOW** (beyond subsampling): average context vectors and predict the center,
#    then use `F.cross_entropy` for a full-vocab softmax (feasible for a small vocab).
# 4. Average `model.u` and `model.v` as the final vectors (gensim's `wv` does not do this,
#    but many downstream tasks benefit from "adding both") — does analogy accuracy improve?
