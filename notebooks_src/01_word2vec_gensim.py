# %% [markdown]
# # Lab 1: Training word2vec with gensim (Skip-gram / CBOW)
#
# Goals:
# 1. Train word2vec on a real corpus (**text8**, lowercased English Wikipedia, ~17M tokens);
# 2. Check embedding quality with **standard benchmarks**: WordSim-353 similarity + Google analogies;
# 3. Sweep hyperparameters by hand (dim, window, negatives, subsampling) to see what each knob does;
# 4. Save models to `artifacts/` for the "from scratch" and GloVe labs to compare against.
#
# Terminology:
# * **Center / context word**: `(w_t, w_{t+j})`, `|j| <= window`
# * **Skip-gram (sg=1)**: predict context from center; **CBOW (sg=0)**: predict center from context
# * **Negative sampling (negative)**: replace "multi-class softmax" with "binary + a few random negatives"
# * **Subsampling (sample)**: drop frequent words (the/of/in…) with some probability to spend budget on content words
# * Analogy notation: `athens greece baghdad iraq` means **athens is to greece as baghdad is to iraq**,
#   i.e. `vec(iraq) ≈ vec(greece) - vec(athens) + vec(baghdad)`

# %%
import sys, time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

HERE = Path.cwd()
ROOT = HERE.parent if (HERE.parent / "wvlab.py").exists() else HERE
sys.path.insert(0, str(ROOT))
import wvlab as L

import gensim
from gensim.models import Word2Vec, KeyedVectors

print("python  :", sys.version.split()[0])
print("numpy   :", np.__version__)
print("gensim  :", gensim.__version__)
print("workdir :", ROOT)
print("corpus  :", L.TEXT8, f"{L.TEXT8.stat().st_size/1e6:.0f} MB")

# %% [markdown]
# ## 1. Corpus and word frequencies
#
# text8 is already preprocessed into **lowercase + no punctuation + space-separated tokens**, so we skip cleaning.
# We cut the token stream into 1000-token sentences — this matters: word2vec resets its context window at each
# sentence boundary, so treating the whole file as one sentence clearly hurts quality (try it: set `corpus` to `[all tokens]`).

# %%
N_TOKENS = 8_000_000          # set to None to run full data (~17M tokens, ~2x training time)
corpus = L.load_text8(N_TOKENS)

cnt = Counter(w for s in corpus for w in s)
freq = np.array(sorted(cnt.values(), reverse=True))
print(f"vocab size {len(freq):,}; top-10 words: {[w for w, _ in cnt.most_common(10)]}")
print(f"top-100 words cover {freq[:100].sum()/freq.sum():.1%} of tokens; hapax (count==1) is {np.mean(freq==1):.1%} of the vocab")

# %%
import matplotlib.pyplot as plt
L.setup_matplotlib()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
axes[0].loglog(np.arange(1, len(freq) + 1), freq)
axes[0].set_xlabel("rank (log)"); axes[0].set_ylabel("frequency (log)"); axes[0].set_title("Zipf's law")
axes[1].plot(np.log(np.arange(1, 2001)), np.log(freq[:2000]))
axes[1].set_xlabel("log rank"); axes[1].set_ylabel("log frequency"); axes[1].set_title("Top 2000 (straight line = power law)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. Train Skip-gram and CBOW
#
# gensim implements Mikolov 2013's **SGNS** (skip-gram with negative sampling) with a C kernel + multithreading.

# %%
def train(corpus, **kw):
    cfg = dict(vector_size=100, window=5, min_count=5, sg=1, negative=5,
               sample=1e-4, epochs=5, workers=8, seed=1)
    cfg.update(kw)
    t0 = time.perf_counter()
    with L.quiet():                       # suppress numpy2 + gensim cython noise
        m = Word2Vec(corpus, **cfg)
    return m, time.perf_counter() - t0

w2v_sg, t_sg = train(corpus, sg=1)
w2v_cbow, t_cbow = train(corpus, sg=0)
print(f"Skip-gram: vocab {len(w2v_sg.wv):,}  time {t_sg:.1f}s")
print(f"CBOW     : vocab {len(w2v_cbow.wv):,}  time {t_cbow:.1f}s")

# %% [markdown]
# ### 2.1 A quick look
#
# `most_similar` = cosine nearest neighbors; `most_similar(positive=[...], negative=[...])` is vector arithmetic.

# %%
for w in ["king", "france", "dog", "algebra", "physics"]:
    if w in w2v_sg.wv:
        print(f"{w:>9} ->", [(t, round(s, 3)) for t, s in w2v_sg.wv.most_similar(w, topn=6)])

print("\n--- analogy: a is to b as c is to ? ---")
for a, b, c in [("man", "king", "woman"), ("greece", "athens", "italy"),
                ("better", "good", "worse"), ("walk", "walked", "run")]:
    if all(w in w2v_sg.wv for w in (a, b, c)):
        print(f"{a}→{b} :: {c}→", [(t, round(s, 3)) for t, s in
              w2v_sg.wv.most_similar(positive=[b, c], negative=[a], topn=4)])

# %% [markdown]
# ## 3. Standard benchmarks
#
# * **WordSim-353** (`data/wordsim353.txt`): 353 human-scored word pairs; metric is the **Spearman rank correlation**
#   between model cosine and human scores (>0.6 is decent).
# * **Google analogies** (`data/questions-words.txt`): 19544 questions, 14 categories; metric is top-1 accuracy;
#   computed with 3CosAdd (`b - a + c`) or the more robust 3CosMul.

# %%
sim_pairs = L.load_similarity()
cats_full = L.load_analogies()
cats_small = L.load_analogies(max_per_cat=100)     # small slice for sweeps, faster
print(f"similarity pairs {len(sim_pairs)}; analogies {sum(len(v) for v in cats_full.values())} questions "
      f"({len(cats_full)} categories), small slice {sum(len(v) for v in cats_small.values())} questions")

rho_full, _ = L.eval_similarity(w2v_sg.wv, sim_pairs)
acc_full, per_cat, _ = L.eval_analogies(w2v_sg.wv, cats_full, method="3cosadd")

# %%
# Per category: word2vec is better at "semantic" relations, weaker on morphology/syntax (limited by vocab & corpus size)
pd.DataFrame(
    {"acc": pd.Series(per_cat)}
).sort_values("acc", ascending=False).T

# %% [markdown]
# ## 4. Hyperparameter sweep
#
# Train on only 4M tokens (fast) and see how each hyperparameter affects the two metrics.

# %%
small = L.load_text8(4_000_000)

grid = [
    ("baseline sg-100-w5-neg5", dict(sg=1, vector_size=100, window=5)),
    ("dim 50",                  dict(sg=1, vector_size=50,  window=5)),
    ("dim 300",                 dict(sg=1, vector_size=300, window=5)),
    ("window 2 (syntax)",       dict(sg=1, vector_size=100, window=2)),
    ("window 10 (semantic)",    dict(sg=1, vector_size=100, window=10)),
    ("neg 2",                   dict(sg=1, vector_size=100, window=5, negative=2)),
    ("neg 15",                  dict(sg=1, vector_size=100, window=5, negative=15)),
    ("no subsampling sample=0", dict(sg=1, vector_size=100, window=5, sample=0)),
    ("CBOW-100-w5",             dict(sg=0, vector_size=100, window=5)),
]

rows = []
for name, kw in grid:
    m, dt = train(small, epochs=5, **kw)
    rho, cov_s = L.eval_similarity(m.wv, sim_pairs, verbose=False)
    acc, _, cov_a = L.eval_analogies(m.wv, cats_small, verbose=False)
    rows.append(dict(config=name, train_s=round(dt, 1), Spearman=round(rho, 3),
                     analogy_acc=round(acc, 3), coverage=f"{cov_s:.0%}/{cov_a:.0%}"))
    print(f"  {name:<22} rho={rho:.3f}  acc={acc:.3f}  ({dt:.1f}s)")

pd.DataFrame(rows)

# %% [markdown]
# **How to read the table**
#
# * Larger dim usually helps; memory/time grow linearly. 100~300 is a common sweet spot.
# * Small window → more "substitutable/syntactic" relations; large window → more topic/semantic similarity.
# * More negatives → more stable but slower; too few `negative` pushes unrelated words too close.
# * **Subsampling pays off most**: after dropping frequent function words, content-word quality improves at the same budget.
# * CBOW is faster and friendlier to frequent words; Skip-gram is better for rare words and small corpora (here Skip-gram wins).

# %% [markdown]
# ## 5. Save and load
#
# Save training state (resumable) with `model.save()`; for similarity/analogy analysis only, save `KeyedVectors`
# (`wv.save()`): smaller, faster to load, just a "word → vector" lookup table.

# %%
w2v_sg.save(str(L.ART / "w2v_sg.model"))            # ~ full model (resumable)
for name, m in [("w2v_sg", w2v_sg), ("w2v_cbow", w2v_cbow)]:
    m.wv.save(str(L.ART / f"{name}.kv"))            # ~ vectors only

kv = KeyedVectors.load(str(L.ART / "w2v_sg.kv"))
print("reloaded:", kv, "| king neighbors:", [w for w, _ in kv.most_similar("king", topn=5)])
for f in sorted(L.ART.glob("*.kv")):
    print(f"  {f.name:>16}  {f.stat().st_size/1e6:.1f} MB")

# %% [markdown]
# ## 6. A look at the vector space with t-SNE
#
# Take several semantically clustered word groups (country/capital, kinship, numbers, animals, colors, subjects) and squash to 2D.
# Note: t-SNE preserves only **local** structure; distances between clusters are meaningless, and each run differs slightly.

# %%
words = """king queen prince princess man woman boy girl father mother son daughter brother sister
france paris germany berlin italy rome spain madrid japan tokyo china beijing russia moscow
one two three four five six seven eight nine ten
dog cat horse cow sheep bird fish
red green blue yellow black white
physics chemistry biology mathematics algebra geometry""".split()

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
L.tsne_scatter(axes[0], w2v_sg.wv, words, title="Skip-gram (sg=1)")
L.tsne_scatter(axes[1], w2v_cbow.wv, words, title="CBOW (sg=0)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. Summary and exercises
#
# * word2vec turns "semantically close" into "cosine-close"; relations like `king - man + woman ≈ queen`
#   **often** hold, but depend on corpus and hyperparameters — not a theorem.
# * This notebook stops at "how to use it". For the loss, negative sampling, and why structure emerges,
#   see the next one: `02_word2vec_from_scratch.ipynb` (SGNS written by hand in PyTorch).
#
# Things to try:
# 1. `min_count` 5 → 50: vocab shrinks, OOV rises — how does analogy accuracy change?
# 2. `sample` `1e-4` → `1e-2`: how do the neighbors of frequent words change?
# 3. Use your own corpus (drop text into `data/`, adapt the reading in `L.load_text8`) and repeat the pipeline.
