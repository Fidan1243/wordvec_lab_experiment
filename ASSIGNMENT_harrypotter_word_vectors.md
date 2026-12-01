# Assignment: Train word vectors on *Harry Potter and the Sorcerer's Stone* (co-occurrence → SVD / GloVe → evaluation & visualization)

> Deliverable: **one lab report (PDF)**. No code submission.
> Weight: **20%** of the final grade. Individual work.

---

## 1. Purpose

The first four labs used the English text8 and pre-tokenized data. This time you switch to a Chinese book of only
**~139k characters (~56k words)** and walk the whole pipeline yourself: **clean → tokenize → count co-occurrence →
two ways to get embeddings → evaluate & visualize**.

The point is not "getting it to run" (that's fast), but **whether you can explain why every design choice must exist**.
Anywhere you can say "if we didn't do this, the result would be X", that's a scoring point.

---

## 2. Required work (four stages)

### Stage 1: Data preparation (part of the results score)

1. Read `data/哈利波特与魔法石.txt` (UTF-8); clean it: title line, character list ("人物介绍"), chapter titles, punctuation,
   sentence splitting. Note that the interpunct in "哈利·波特" would otherwise split the name into "哈利 / 波特".
2. Tokenize with `jieba` and **maintain your own user dictionary** (characters, houses, magic items, places), or names like
   "荷米恩 / 哈格力 / 快迪斯" get split. Report how many entries you added and which categories.
3. Report basic corpus statistics: lines / tokens / vocab size / hapax (count-1 words) ratio / top-20 frequent words.

### Stage 2: Co-occurrence matrix

1. Build windowed co-occurrence matrices covering at least **window = 2 / 5 / 10**, and discuss whether $1/d$ weighting is needed.
2. Report matrix scale: nonzeros, density, max count, mean neighbors per word, count quantiles.
3. Pick **8~12 characters/houses/magic items you care about** and draw a co-occurrence sub-matrix heatmap (raw log counts and row-normalized).

### Stage 3: Two ways to get embeddings

| Method | Requirement |
|---|---|
| **A. PPMI + truncated SVD** | Implement PPMI yourself (with context distribution smoothing, power 0.75), then truncated SVD (e.g. 100 dims) on the sparse matrix. Record the time. |
| **B. GloVe** | Train it yourself (AdaGrad + weighted least squares), objective $J=\sum_{ij} f(X_{ij})(w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij})^2$. **Tune `x_max` for the small corpus** and show experimentally how you chose it. |

Both: report training/decomposition time, loss curve (or explained variance), and **the reason for your final dimension**.

### Stage 4: Evaluation and visualization

1. **Qualitative neighbor comparison**: at least 6 query words (e.g. 哈利 / 罗恩 / 荷米恩 / 哈格力 / 点金石 / 霍格瓦彻);
   list "raw co-occurrence → PPMI+SVD → GloVe" neighbor columns and explain the differences.
2. **Quantitative evaluation**: write a similarity-scoring set of **≥20 word pairs** (0–10) for *Harry Potter*; evaluate each
   model with Spearman. Explain your scoring criteria and how you handle words not in the vocab (OOV).
3. **Visualization**: at least 2 t-SNE or PCA figures (a character group / a house-or-item group), and **state what each figure shows**
   (captions must contain a conclusion, not just "Figure 3 visualization").
4. **Granularity comparison**: build a **char-level** co-occurrence matrix + GloVe and compare with word-level (3 examples each).

---

## 3. Report requirements (no code)

**Structure (suggested 6~10 pages of body text)**

1. **Method summary** (half page): what you did; key hyperparameters (one table: window, dim, `x_max`, `alpha`, epochs, LR, `min_count`).
2. **Results** (2~4 pages): tables + figures, presented objectively, no commentary.
3. **Analysis & discussion** (2~4 pages): **the main scoring part**, answering Section 4.
4. **Conclusions & limitations** (half page): what this method cannot do on this book, and how you'd improve it.

**Hard formatting requirements**

* PDF, filename `StudentID_Name_harrypotter_word_vectors.pdf`.
* All figures need **axis labels**, a **one-sentence conclusion caption**, and units.
* **Do not paste code.** To describe algorithms use formulas or pseudocode ≤ 10 lines.
  If you used the provided scripts, mention it in one sentence (e.g. "Data cleaning and tokenization follow the course script; hyperparameters in Table 1").
* Cite references (e.g. Pennington 2014, Levy & Goldberg 2014) with provenance.

---

## 4. Required discussion questions (**45 points total; the core**)

> Answer each **using your own experimental numbers**, not by reciting slides. Conceptual hand-waving gets at most half credit.

### 1. Heavy tail and the weighting function (10 pts)

* What fraction of pairs occur only once? What is the highest count? How many orders of magnitude apart?
* If you change GloVe's objective from fitting $\log X_{ij}$ to fitting $X_{ij}$ directly, what happens? Explain from the
  perspective of **which terms dominate the loss**.
* What role does $x_{\max}$ in $f(x)=\min(1,(x/x_{\max})^\alpha)$ play? Change `x_max` from 100 to 10: how do the loss curve and
  neighbors change? Why must it be smaller for small corpora?
* In your own words: **why do all these designs point to "suppress frequent, protect rare"**?

### 2. Frequent-word pollution and three "same cure" (8 pts)

* What share of the corpus is "说" ("哈利说")? How many top pairs does it occupy?
* Three tools appeared in this course: word2vec's **frequent-word subsampling** ($P_\text{keep}\propto\sqrt{t/f}$), PPMI's
  **$P_\alpha \propto c^{0.75}$**, and GloVe's **$f(x)$ weight**.
  Are they the same thing said three ways? Give your judgment with **one piece of experimental evidence** (e.g. turn one off, how do metrics change?).

### 3. Low-rank assumption and the relationship between the two methods (8 pts)

* Plot the singular-value spectrum. How much energy do the top 10 / 50 / 100 capture? How many "degrees of freedom" do word relations have?
* Truncated SVD vectors **need no training** yet are usable — why? What is the cost (compared with GloVe, what shortcomings do you see)?
* Levy & Goldberg (2014) argue SGNS implicitly factorizes a "shifted PMI matrix". Combining your SVD and GloVe results,
  discuss your understanding of "trained vectors" vs "factorization vectors": **does the difference come from the objective, or from engineering details?**

### 4. Two Chinese-specific traps: tokenization and aliases (10 pts)

* Give **3 tokenization errors you found yourself** (e.g. "哈格力" split into "哈 / 格 / 力"), and analyze how each pollutes co-occurrence counts and thus the vectors.
* In this book `哈利` appears 1,000+ times, while the full written form `哈利波特` almost never does; one character may also have several names
  (`福尔得摩特`, `那个人`, "he-who-must-not-be-named"). Explain how **alias/abbreviation dilution** makes some word vectors "look bad",
  and give your solution with a **before/after comparison**.
* Do these two traps also exist in English (or another language you know)? Give an example and your judgment.

### 5. Reliability of evaluation (9 pts)

* Your 20+ similarity scores are **your own** standard. What biases does this introduce? How would you check its reliability?
* Why are tasks like the Google analogy set basically unusable on a novel corpus? If you had to design an analogy evaluation, what questions would you write?
* Does a high intrinsic score (Spearman/neighbors) mean downstream tasks (e.g. clustering by chapter, relation extraction) must be good?
  Explain how you'd design an **extrinsic evaluation**.

### 6. Granularity and scale (counted in questions 1 and 4; not separate)

* Char-level vs word-level: pros and cons each? In your results, which gives "semantic neighbors" more easily, and which is more stable?
* This book has only 56k tokens. If it were 5.6M tokens, which conclusions would change and which wouldn't?

---

## 5. Grading

| Dimension | Points | Key points |
|---|---|---|
| Completeness & correctness | 30 | All four stages done; numbers self-consistent; figures well-formed (labels, captions, units); full hyperparameter table |
| **Analysis & discussion (Section 4)** | **45** | Per question: clear conclusion + **support from your own data** + explains "why" and "what if we did it differently" |
| Method & rigor | 15 | Objective/formulas correct; data decisions explained; citations proper; no code |
| Expression & logic | 10 | Clear structure; figures and text agree; restrained conclusions (no over-generalization) |

**Four reference bands**

| Band | Characteristics |
|---|---|
| Excellent (90+) | Every design choice backed by **your own evidence**; identifies failure boundaries; independent observations on corpus-specific traps (tokenization/aliases); reserved conclusions with follow-up ideas |
| Good (75–89) | Complete and numerically correct, but analysis matches slides without own-data support; occasional over-generalization |
| Pass (60–74) | Pipeline runs, figures present, but analysis stays at "reciting concepts" or misses the question; unexplained anomalies |
| Fail (<60) | Missing stages; figures without labels/captions; vague analysis or copied slides; code submitted instead of a report |

**Concrete "mediocre → excellent" contrasts**

* Mediocre: "GloVe is better than SVD." → Excellent: "On 24 hand-written similarity pairs, PPMI+SVD and GloVe score Spearman … (fill in your
  two measured values), but GloVe is clearly more stable on rare names (e.g. `马尔夫`'s neighbors); at `x_max=100` GloVe barely learns,
  because this book's max co-occurrence count is only 131, crushing most pair weights to a tiny value."
* Mediocre: "Tokenization affects results." → Excellent: "Errors splitting `哈格力` into `哈/格/力` break the co-occurrence of `哈`, `格`, `力`
  and `哈格力` into pieces, pushing the real proper noun into the low-frequency band (<5, dropped by min_count), so these characters'
  vectors end up driven almost entirely by high-frequency usage."

---

## 6. Submission notes

* Deadline: **per the course platform announcement**; late by 10% per day (up to 50%).
* Submit: PDF on the platform; also attach the `harrypotter_cooc_*.npz` and the **neighbor output text** of your final vectors in an appendix (no code).
* Discussion and references are allowed, but **the report text must be your own**; cite others' conclusions.
  If a report only swaps parameters without re-running experiments (e.g. changed the corpus but neighbors identical to the slides), it is graded as fail.
* You may use the provided cleaning/tokenization scripts and notebooks; but **you must actually run every number in your report**.

---

## 7. FAQ

**Q: Can I use `gensim`'s `Word2Vec` instead of training GloVe by hand?**
Yes, but you must implement at least one method yourself (PPMI+SVD or GloVe) and write its objective.

**Q: Can I just use pretrained Chinese vectors?**
Not as the main body. You may include it as an "upper-bound reference" in comparisons (to show the effect of scale); it doesn't count toward the main score.

**Q: What if there's too much OOV?**
Explain your trade-off in the report (e.g. `min_count=2` retains 90% of tokens) and discuss the OOV effect on evaluation coverage —
this is itself a scoring point, not something to hide.

**Q: Am I penalized for poor results?**
No. **Conclusions consistent with your data, with a good explanation for why they're poor, make a good report.** Conversely,
pretty results you can't explain score lower.
