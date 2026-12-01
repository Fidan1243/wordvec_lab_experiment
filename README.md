# word2vec & GloVe lab (conda env `ml`)

Five Jupyter notebooks, going from "how to use it" to "build it yourself" to "side-by-side comparison". All code is a
**modifiable lab bench**, not a one-off script: each notebook ends with knobs you can turn yourself.

```
wordvec_lab/
├── run_jupyter.bat              # one-click launch (activate env + jupyter lab)
├── notebooks/                  # ★ run notebooks here
│   ├── 01_word2vec_gensim.ipynb
│   ├── 02_word2vec_from_scratch.ipynb
│   ├── 03_glove.ipynb
│   ├── 04_compare_and_visualize.ipynb
│   └── 05_harrypotter_cooccurrence_glove.ipynb
├── notebooks_src/              # .py sources of the notebooks (cells split by `# %%`)
├── build_notebooks.py          # notebooks_src/*.py → notebooks/*.ipynb
├── wvlab.py                    # shared helpers: corpus reading, standard evaluation, t-SNE plotting
├── prepare_harrypotter.py      # Chinese corpus script: clean *Harry Potter and the Sorcerer's Stone* → jieba → training corpus
├── build_harrypotter_cooc.py   # Chinese corpus script: build co-occurrence matrices → npz
├── data/
│   ├── text8                   # corpus: 100MB English Wikipedia (17M tokens, lowercase, space-separated)
│   ├── questions-words.txt     # Google analogy set (19544 questions / 14 categories)
│   ├── wordsim353.txt          # WordSim-353 human similarity scores (353 pairs)
│   ├── 哈利波特与魔法石.txt      # Chinese source text (UTF-8)
│   └── harrypotter_words.txt   # ★ word-level corpus: one paragraph per line, space-separated (from prepare_harrypotter.py)
└── artifacts/                  # trained models (.kv / .model); Lab 4 reads from here
```

## Launch

```bash
cd wordvec_lab
./run_jupyter.bat            # equivalent to: conda activate ml && jupyter lab
```

When creating/opening a notebook, choose the kernel for that conda env (e.g. **Python (ml)**;
register one with `python -m ipykernel install --user --name ml`).

Without the script:

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate ml
cd wordvec_lab && jupyter lab
```

On Windows (Git Bash), run it the same way (it auto-detects conda and uses the `ml` env):

```bash
./run_jupyter.bat
```

## Environment (pre-installed, no need to reinstall)

| Package | Version | Purpose |
|---|---|---|
| python | 3.11.13 | |
| torch | 2.9.1 | scratch SGNS / GloVe; `mps` available |
| gensim | 4.4.0 | word2vec reference impl, KeyedVectors, pretrained download |
| mittens | 0.2 | ready-made GloVe (cross-check) |
| jieba | 0.42 | Chinese tokenization (used by `05`) |
| numpy / scipy / pandas | 2.2.6 / 1.16.2 / 2.3.2 | |
| scikit-learn | 1.7.2 | t-SNE / truncated SVD |
| matplotlib | 3.10.6 | plotting |
| jupyterlab / notebook | 4.4.9 / 7.4.7 | |

## What the five notebooks do, and how long they take

| notebook | Content | Runtime (Apple Silicon, default settings) |
|---|---|---|
| `01_word2vec_gensim` | Train SG / CBOW with gensim; standard benchmarks; **9-config hyperparameter sweep**; save models; t-SNE | ~2 min |
| `02_word2vec_from_scratch` | Scratch SGNS in PyTorch: subsampling, window sampling, $U^{3/4}$ negatives, loss, training loop; compare with gensim | ~1 min (`Epochs=5`) |
| `03_glove` | Build co-occurrence matrix → inspect it → scratch GloVe (AdaGrad, $f(x)$ weighting) → evaluate; `mittens` cross-check | ~2 min (incl. 15 epochs) |
| `04_compare_and_visualize` | Unified evaluation of 4~5 models, per-category comparison, side-by-side t-SNE, similarity heatmaps, vector arithmetic | ~1 min (~1 min extra for pretrained download on first run) |
| `05_harrypotter_cooccurrence_glove` | **Chinese**: what the *Harry Potter* co-occurrence matrix looks like (sparsity/heavy tail/heatmap/singular-value spectrum) → PPMI+SVD mlline → word- and char-level GloVe | ~2 min |

> To "train hard": set `01`'s `N_TOKENS` to `None` (full 17M), `epochs` to 10~20;
> `02`'s `EPOCHS` to 10~20, `BATCH` to 8192; `03`'s `N_TOKENS` to `None`, `EPOCHS` to 30~50.
> On full text8, gensim's multi-threaded training is roughly 1 minute per epoch; the scratch version scales linearly with steps.

To regenerate notebooks after editing the `.py` sources:

```bash
python build_notebooks.py            # rebuild all
python build_notebooks.py 03         # rebuild only 03_glove.ipynb
```

## Chinese corpus: *Harry Potter and the Sorcerer's Stone* (`prepare_harrypotter.py`)

```bash
python prepare_harrypotter.py --inspect     # inspect the file only: encoding, sentence count, preview
python prepare_harrypotter.py --char        # build word- and char-level corpora
python prepare_harrypotter.py --alias       # also normalize aliases (哈利/波特 → 哈利波特)
python prepare_harrypotter.py --keep-stopwords   # control group: keep function words
```

It auto-detects the encoding (this txt is **UTF-8**), drops the title line and the "人物介绍" (character list) before the body,
strips `第X章 …` chapter-title lines (only the chapter count is kept), removes the interpunct in "哈利·波特" so it isn't split
into "哈利 / 波特", splits into sentences, runs jieba (auto-loading the 126 proper nouns in `data/harrypotter_dict.txt`),
then merges adjacent same-paragraph sentences up to ~40 tokens (`--chunk`; Chinese sentences are short, so windows rarely see collocations).

Outputs:

| File | Content | Scale |
|---|---|---|
| `data/harrypotter_words.txt` | word-level corpus, one paragraph per line, space-separated | 2,388 lines / 55,917 tokens / vocab 10,191 |
| `data/harrypotter_chars.txt` | char-level corpus (`--char`) | 128,211 chars / char vocab 2,574 |
| `data/harrypotter_words_alias.txt` | alias-normalized version (`--alias`) | same size; 哈利 + 波特 merged to ~1,451 |
| `data/harrypotter_dict.txt` | jieba user dictionary, **add your own words and rerun** | 126 words |
| `data/harrypotter_stats.json` | stats: frequencies, coverage, `min_count` trade-off table | |

Read back: `corpus = [l.split() for l in open('data/harrypotter_words.txt', encoding='utf-8')]`

**Tuning suggestions for this corpus** (only 56k tokens — two-plus orders of magnitude smaller than text8):

* `min_count=2~5`: `min_count=5` leaves only 1,865 words covering 77.2% of tokens; `min_count=10` drops to 974 words,
  and many character/item names become OOV. Use a small value if you want analogy evaluation.
* `vector_size=50~100`, `epochs=20~50` (small corpora need several passes), `sample=1e-3` ("说/地" are very dense).
* Co-occurrence: use `scipy.sparse` for word-level (10k vocab cannot be dense); **char-level 2,574 vocab can be dense (~26MB, float32)
  and fed to `mittens`** — start with char-level if you want it easy.
* Alias normalization is the most interesting variable here: without it, "哈利/波特" and "福尔得摩特/那个人" are each sparse;
  with it, a word's counts are more concentrated and quality clearly differs.

## *Harry Potter* co-occurrence matrices (`build_harrypotter_cooc.py`)

```bash
python build_harrypotter_cooc.py                    # word + char, window=2,5,10, all done in under 1s
python build_harrypotter_cooc.py --level word --window 10
python build_harrypotter_cooc.py --min-count 5       # drop rare words (10k → 1.8k vocab)
python build_harrypotter_cooc.py --decay --symmetric  # 1/d weighting + symmetrize (control experiment)
python build_harrypotter_cooc.py --no-save --top-pairs 30   # statistics only, write nothing
```

Implementation: for each offset $d=1..w$, encode word pairs as integers `i*V+j` and count in one go with `np.unique`,
then drop cross-line pairs with a row-id array — two orders of magnitude faster than a Python double loop; a 10-window on
56k tokens takes 0.1s. Matrices are saved as **self-contained npz** (csr arrays + vocab packed together).

| File | Matrix | Nonzeros | Size |
|---|---|---|---|
| `harrypotter_cooc_word_w2/w5/w10.npz` | 10,191² | 88k / 199k / 338k | 0.3 / 0.5 / 0.7 MB |
| `harrypotter_cooc_char_w2/w5/w10.npz` | 2,574² | 86k / 193k / 299k | 0.2 / 0.3 / 0.5 MB |

Read back (either form works):

```python
import wvlab as L                      # or from build_harrypotter_cooc import load_cooc
vocab, X = L.load_cooc('data/harrypotter_cooc_word_w10.npz')
w2i = {w: i for i, w in enumerate(vocab)}
X[w2i['哈利'], w2i['说']]               # count → 176 (w10) / 131 (w5)
```

Two phenomena already visible (great experiment material):

* **The top pairs are dominated by "说" (said) and titles**: `哈利-说(131)`, `罗恩-说(89)`, `麦康娜-教授(88)` (w5) — exactly why
  GloVe needs the $f(x)$ weight and word2vec needs subsampling.
* **Abbreviations/aliases dilute counts**: `哈利` alone appears 1,381 times, while the full written form `哈利波特` almost never does;
  one character also has several names (`福尔得摩特` 35, `那个人` 28, `伏地魔` 0).
  Rerun with the `--alias` corpus (`data/harrypotter_words_alias.txt`) to see the difference —
  `python build_harrypotter_cooc.py --input data/harrypotter_words_alias.txt --min-count 5`.

The char matrix is only 2,574², `X.toarray()` is ~26MB (float32), **directly feedable to `mittens`**;
word-level 10,191² stays sparse, sampling over nonzeros during training (as in `03_glove.ipynb`).

Then see `notebooks/05_harrypotter_cooccurrence_glove.ipynb`:
first read the matrix (over half of pairs occur only once; `哈利-说` has 131; the first 100 singular values capture most energy),
then get a **training-free mlline with PPMI + truncated SVD** (seconds),
and finally train word- and char-level GloVe on the same matrix, comparing neighbors and Spearman.

## How evaluation works (`wvlab.py`)

* `eval_similarity(wv, pairs)` → **Spearman** between model cosine and human scores (WordSim-353)
* `eval_analogies(wv, cats, method="3cosadd" | "3cosmul", max_per_cat=N)`
  → Google analogy top-1 accuracy, returning **overall + per-category accuracy**
* Analogy format: `athens greece baghdad iraq` means **athens is to greece as baghdad is to iraq**,
  i.e. `vec(iraq) ≈ vec(greece) - vec(athens) + vec(baghdad)` (watch the direction — getting it backwards drives accuracy to 0;
  this is the most common mistake)
* `as_matrix(wv)` unifies gensim `KeyedVectors` or a `{word: vector}` dict into a normalized matrix,
  so your own models plug into the same evaluation functions

## Known pitfalls

1. **`Exception ignored in: 'gensim.models.word2vec_inner.our_dot_float'`**
   cython-layer noise from gensim 4.4 under numpy 2.x; results unaffected. `wvlab.quiet()` swallows it —
   wrap training in `with L.quiet():`.
2. **`RuntimeWarning: ... in matmul`**
   a false positive from macOS Accelerate BLAS doing float32 GEMM; values are correct; silenced via `np.errstate` in `wvlab`.
3. **MPS numeric differences**: scratch implementations on `mps` differ slightly run to run (conclusions unaffected).
   Set `device = "cpu"` for full reproducibility.
4. **Vocab coverage**: `min_count=10` drops many rare forms (`sadder`, `taught`, …); analogy coverage may be only 70~90%,
   which is normal; `eval_*` reports coverage together with accuracy.
5. **Pretrained download**: `04`'s `DOWNLOAD_PRETRAINED = True` pulls `glove-wiki-gigaword-50` (~70MB, cached in `~/gensim-data`)
   from gensim-data; set it to `False` when offline.
6. Other Chinese corpora also work: replace `data/哈利波特与魔法石.txt` with any pre-segmented text (space-separated) and the
   pipeline is identical; just pre-segment Chinese with a tokenizer like `jieba` first.

## References

* Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality* (2013)
* Pennington, Socher, Manning, *GloVe: Global Vectors for Word Representation* (2014)
* Levy & Goldberg, *Neural Word Embedding as Implicit Matrix Factorization* (2014)
* CS224n assignment a2 (scratch word2vec)
