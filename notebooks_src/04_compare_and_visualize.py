# %% [markdown]
# # Lab 4: Side-by-side comparison and visualization
#
# Put all the models we trained earlier next to each other:
#
# | Model | Training data | Notes |
# |---|---|---|
# | `w2v_sg.kv` | text8 8M tokens | gensim Skip-gram |
# | `w2v_cbow.kv` | text8 8M tokens | gensim CBOW |
# | `sgns_scratch.kv` | text8 5M tokens | our scratch PyTorch SGNS |
# | `glove.kv` | text8 5M tokens | scratch GloVe |
# | `glove-wiki-gigaword-50` | 6B tokens | official pretrained (optional download, ~70MB) |
#
# Metrics: WordSim-353 Spearman + Google analogy accuracy (3CosAdd / 3CosMul, per category).
#
# > Run Labs 1~3 first so the first four models exist in `artifacts/`.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path.cwd()
ROOT = HERE.parent if (HERE.parent / "wvlab.py").exists() else HERE
sys.path.insert(0, str(ROOT))
import wvlab as L
import matplotlib.pyplot as plt
from gensim.models import KeyedVectors

L.setup_matplotlib()
DOWNLOAD_PRETRAINED = True          # first run downloads ~70MB; set False offline
MAX_PER_CAT = 100                   # first N per category for speed; None for full set

models = {}
for name, fname, label in [
    ("w2v_sg", "w2v_sg.kv", "word2vec SG (8M)"),
    ("w2v_cbow", "w2v_cbow.kv", "word2vec CBOW (8M)"),
    ("sgns", "sgns_scratch.kv", "scratch SGNS (5M)"),
    ("glove", "glove.kv", "GloVe (5M)"),
]:
    path = L.ART / fname
    if path.exists():
        models[label] = KeyedVectors.load(str(path))
        print(f"loaded {label:<20} vocab {len(models[label]):>7,} dim {models[label].vector_size}")
    else:
        print(f"skipped {label} (missing {path.name}; run the corresponding lab first)")

if DOWNLOAD_PRETRAINED:
    try:
        import gensim.downloader as api
        models["glove-wiki-50 (pretrained)"] = api.load("glove-wiki-gigaword-50")
        print(f"loaded pretrained glove-wiki-50 vocab {len(models['glove-wiki-50 (pretrained)']):,}")
    except Exception as e:
        print("failed to load pretrained model (maybe a network issue):", type(e).__name__)
print("\nmodels compared:", list(models))

# %% [markdown]
# ## 1. Unified evaluation

# %%
sim_pairs = L.load_similarity()
cats = L.load_analogies(max_per_cat=MAX_PER_CAT)
print(f"WordSim-353: {len(sim_pairs)} pairs; Google analogies: {sum(len(v) for v in cats.values())} questions")

rows, per_cat_table = [], {}
for name, kv in models.items():
    rho, cov_s = L.eval_similarity(kv, sim_pairs, verbose=False)
    acc_add, per_cat, cov_a = L.eval_analogies(kv, cats, method="3cosadd", verbose=False)
    acc_mul, _, _ = L.eval_analogies(kv, cats, method="3cosmul", verbose=False)
    rows.append(dict(model=name, vocab=f"{len(kv):,}", dim=kv.vector_size,
                     sim_coverage=f"{cov_s:.0%}", Spearman=round(rho, 3),
                     **{"analogy_3CosAdd": round(acc_add, 3), "analogy_3CosMul": round(acc_mul, 3)}))
    per_cat_table[name] = per_cat
    print(f"  {name:<24} rho={rho:.3f}  add={acc_add:.3f}  mul={acc_mul:.3f}  (coverage {cov_a:.0%})")

summary = pd.DataFrame(rows)
summary

# %% [markdown]
# ### 1.1 Per-category differences
#
# The Google set has 14 categories; two kinds are most telling:
# * **Semantic** (capitals, currency, family, nationality) → need a large corpus and wide window to learn;
# * **Syntactic/morphological** (comparative, superlative, plural, tense) → small corpora can learn some,
#   but heavily affected by vocab and `min_count` (many inflected forms become OOV).

# %%
df_cat = pd.DataFrame(per_cat_table).T
df_cat.index.name = "model"
df_cat.round(3)

# %%
ax = df_cat.plot(kind="bar", figsize=(12, 4), width=0.85)
ax.set_ylabel("analogy accuracy")
ax.set_title("Per-category analogy accuracy (3CosAdd)")
ax.legend(fontsize=7, ncol=2, loc="upper right")
ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right", fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. t-SNE: do different models give the same "semantic map"?
#
# Same word set, same t-SNE settings, only the vectors change. Overall topology is usually similar (they all capture the
# same language's co-occurrence structure), but local detail and cluster tightness differ a lot — the pretrained model
# is visibly "cleaner".

# %%
words = """king queen prince princess man woman boy girl father mother son daughter
france paris germany berlin italy rome spain madrid japan tokyo china beijing
one two three four five six seven eight nine ten
dog cat horse cow sheep bird fish
red green blue yellow black white
physics chemistry biology mathematics algebra geometry""".split()

n = len(models)
fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5), squeeze=False)
for ax, (name, kv) in zip(axes[0], models.items()):
    L.tsne_scatter(ax, kv, words, title=name, perplexity=12, size=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Similarity heatmap: internal structure of a word group
#
# Using the cosine similarity matrix: brighter = more similar. Note **similarity scales are not directly comparable
# across models** — each panel normalizes its own color scale.

# %%
group = ["king", "queen", "prince", "princess", "man", "woman", "boy", "girl",
         "father", "mother", "son", "daughter"]

fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.4), squeeze=False)
for ax, (name, kv) in zip(axes[0], models.items()):
    ws, S = L.cos_sim_matrix(kv, group)
    im = ax.imshow(S, cmap="magma")
    ax.set_xticks(range(len(ws))); ax.set_xticklabels(ws, rotation=90, fontsize=7)
    ax.set_yticks(range(len(ws))); ax.set_yticklabels(ws, fontsize=7)
    ax.set_title(name, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.75)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Vector arithmetic: same question, different models
#
# `a → b` is the same as `c → ?`, i.e. `argmax cos(w, v_b - v_a + v_c)`.
# The three demos are: gender, capital-country, verb tense.

# %%
queries = [("man", "king", "woman"), ("greece", "athens", "italy"), ("walk", "walked", "run")]
for a, b, c in queries:
    print(f"\n=== {a} → {b}, so {c} → ? ===")
    for name, kv in models.items():
        top = L.analogy_detail(kv, a, b, c, topn=3)
        ans = ", ".join(f"{w} ({s:.2f})" for w, s in top) if top else "(words missing from vocab)"
        print(f"  {name:<24} {ans}")

# %% [markdown]
# ## 5. Conclusions
#
# 1. **Scale sets the ceiling**: the pretrained glove-wiki-50 beats our 100-dim small models on both metrics with only
#    50 dims, because it has read 6B tokens. Data size matters far more than dimension.
# 2. **Similarity is easy, analogy is hard**: WordSim-353 only needs "topic relatedness", while analogies require the
#    space to be linear along many directions, which small corpora rarely satisfy.
# 3. **Same algorithm, different implementation still differs**: scratch SGNS is close to gensim on similarity but lower
#    on analogy accuracy; the gap comes from optimizer/sampling details, not "different math".
# 4. **GloVe and word2vec are close under equal conditions**; their differences are mostly engineering
#    (whether you need a count matrix, whether you can stream).
#
# ### Going further
# 1. **OOV problem**: `min_count=10` drops many rare inflections; try FastText (subword n-grams;
#    gensim has `FastText`), then run the same analogy evaluation.
# 2. **Downstream task**: use embeddings as features for text classification (mean vector / conv) and see whether
#    similarity metrics agree with downstream performance — the classic "intrinsic vs extrinsic evaluation" question.
# 3. **Post-processing the space**: All-but-the-Top (remove top PCs), unit-ball normalization, whitening; watch analogy accuracy.
# 4. **Bias analysis**: nearest neighbors along `he - she` often expose gender stereotypes — worth a small dedicated study.
