#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Clean and tokenize *Harry Potter and the Sorcerer's Stone* (UTF-8 Chinese txt) into trainable corpora.

Outputs (default under data/):
    harrypotter_dict.txt      jieba user dictionary (proper nouns: 哈利波特/荷米恩/哈格力…); add your own words
    harrypotter_words.txt     * word-level corpus: one sentence per line, space-separated (used directly by gensim / co-occurrence)
    harrypotter_chars.txt     char-level corpus: one sentence per line, single chars space-separated (only with --char)
    harrypotter_aliases.txt   alias map (哈利波特 ← 哈利/波特…); used only with --alias
    harrypotter_stats.json    statistics (sentences, tokens, vocab size, top words…)

Usage:
    python prepare_harrypotter.py                       # word-level, default settings
    python prepare_harrypotter.py --char                # also build the char-level corpus
    python prepare_harrypotter.py --alias               # normalize different names of the same character
    python prepare_harrypotter.py --keep-stopwords      # do not filter function words (control group)
    python prepare_harrypotter.py --inspect             # only inspect the file, write nothing

Read back the corpus:
    corpus = [line.split() for line in open('data/harrypotter_words.txt', encoding='utf-8')]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DEFAULT_INPUT = DATA / "哈利波特与魔法石.txt"


# ============================================================ 1. Encoding detection
def detect_encoding(path: Path) -> str:
    """Guess encoding by "decodes successfully + high CJK ratio". Chinese txt is usually utf-8 / gb18030 / big5."""
    raw = path.read_bytes()
    best, best_score = None, -1.0
    for enc in ["utf-8-sig", "utf-8", "gb18030", "big5", "utf-16"]:
        try:
            # Must decode the whole file: truncating at an arbitrary byte splits multi-byte chars and misdetects
            text = raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
        if not text:
            continue
        sample = text[:20_000]
        cjk = sum(1 for ch in sample if "\u4e00" <= ch <= "\u9fff")
        score = cjk / max(len(sample), 1)
        # gb18030 can "successfully" decode big5 text into garbage, so filter garbage by CJK ratio
        if score > best_score:
            best, best_score = enc, score
    if best is None or best_score < 0.05:
        raise RuntimeError(f"cannot guess encoding of {path.name}, please pass --encoding")
    return best


def read_text(path: Path, encoding: str | None = None) -> str:
    enc = encoding or detect_encoding(path)
    text = path.read_bytes().decode(enc)
    print(f"read {path.name}: encoding {enc}, {len(text):,} chars")
    return text


# ============================================================ 2. Cleaning
# Chapter title line: " 第一章 幸存的男孩" / " 第二章　消失的玻璃" (half-width or full-width space separator)
CHAPTER_MARK = re.compile(r"^\s*第[一二三四五六七八九十百零〇两0-9]+章[ \u3000　].*$", re.M)
# Book-title brackets ("《哈利波特1-哈利波特与魔法石》" etc.), drop the whole span
BOOK_TITLE = re.compile(r"《[^》]*》")
# Interpuncts inside names: "哈利·波特" → "哈利波特", otherwise jieba splits into "哈利 / 波特"
DOT = re.compile(r"[·．・‧]")
# Sentence splitting: treat these punctuation marks as sentence breaks (newlines too)
SENT_SPLIT = re.compile(r"[。！？；!?;…\n\r]+")
# Keep only tokens containing Chinese/letters/digits; drop punctuation, symbols, whitespace
TOKEN_OK = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")
# Parenthetical asides; drop the whole span
PAREN = re.compile(r"[（(][^）)]{0,30}[）)]")


def strip_front_matter(text: str) -> str:
    """Drop the book-title line and the "人物介绍" (character list) before the body — metadata, not narrative text.

    Approach: find the first chapter title and keep from there.
    """
    m = CHAPTER_MARK.search(text)
    return text[m.start():] if m else text


def clean_and_split(text: str) -> tuple[list[tuple[int, str]], dict]:
    """→ ([(paragraph_no, sentence), ...], stats). Paragraph number lets later chunk-merging stay within a paragraph."""
    stats = {}

    # (1) Start from the body (first chapter title); drop the preceding title line and character list
    text = strip_front_matter(text)

    # (2) Remove chapter-title lines but record the chapter count
    chapters = CHAPTER_MARK.findall(text)
    text = CHAPTER_MARK.sub("\n", text)
    stats["chapters"] = len(chapters)

    # (3) Remove leftover book-title marks and interpuncts
    text = BOOK_TITLE.sub("\n", text)
    text = DOT.sub("", text)

    # (4) Full-width spaces / tabs → normal spaces
    text = text.replace("\u3000", " ").replace("\t", " ")

    # (5) Split into paragraphs and sentences, and clean (keep paragraph number)
    sents, para_no = [], 0
    for para in text.split("\n"):
        para_no += 1
        for piece in SENT_SPLIT.split(para):
            piece = PAREN.sub("", piece).strip()
            piece = piece.strip("　 ”’\"'、，,:：·—-_=~`|/\\[]{}<>#*&^%$@!?…")
            if len(piece) >= 2:
                sents.append((para_no, piece))
    stats["sentences"] = len(sents)
    stats["paragraphs"] = para_no
    return sents, stats


# ============================================================ 3. Proper-noun dictionary
# This translation is dated: Hogwarts=霍格瓦彻, Hermione=荷米恩, Dumbledore=丹伯多, Quidditch=快迪斯,
# Diagon Alley=戴阿宫道, Muggle=马格人. The dictionary must match the text, or names get split.
DEFAULT_WORDS = """\
哈利波特 哈利 波特 荷米恩 荷米恩格林佐 格林佐 罗恩 罗恩威斯里 威斯里 哈格力 鲁贝斯哈格力
丹伯多 艾伯斯丹伯多 麦康娜 史纳皮 屈拉 马尔夫 杰高马尔夫 达德里 维能杜斯利 杜斯利
帕尤妮亚 玛各 莉莉 杰姆斯 尼维尔 兰博顿尼维尔 谢默斯 李乔丹 克来伯 高尔 尼可拉斯弗兰马尔
弗兰马尔 佛地魔 福尔得摩特 那个人 诺丽丝 费驰 亚格斯费驰 波姆弗雷 波姆弗雷夫人 胖大婶
宾西 费立维克 胡施 奥立弗伍德 马库斯夫林特 夫林特 海维 弗兰 弗拉菲 诺贝特 史普露
罗曼 班尼 佛罗伦斯 斯卡伯斯 汤姆里德尔 金妮 弗来德 乔治 伯希 比尔 查理
霍格瓦彻 霍格瓦彻魔法学校 魔法学校 格林芬顿 史林德林 赫夫帕夫 拉文克劳
普里怀特街 女贞路 戴阿宫道 古灵阁 破釜酒吧 九又四分之三月台 霍格莫德 禁忌森林 禁林
魔法 魔杖 飞天扫帚 光轮2000 快迪斯 金色飞贼 点金石 魔法石 三头犬 隐身衣 隐形衣
厄里斯魔镜 魔法镜 魔药 魔药课 变形术 咒语 魔咒 粉身碎骨 统统石化 阿拉霍洞开
荧光闪烁 除你武器 守护神 摄魂怪 猫头鹰 猫头鹰棚屋 独角兽 人头马兽 马人 家养小精灵
巨怪 山怪 妖精 龙 老鼠 蝙蝠 巫师 女巫 魔法师 教授 校长 学院 学生 主人 少爷
"""

DEFAULT_ALIASES = """\
哈利波特 哈利 波特
荷米恩 荷米恩格林佐 格林佐
罗恩 罗恩威斯里
哈格力 鲁贝斯哈格力
丹伯多 艾伯斯丹伯多
福尔得摩特 佛地魔 那个人
尼可拉斯弗兰马尔 弗兰马尔
点金石 魔法石
霍格瓦彻 霍格瓦彻魔法学校
格林芬顿 格林芬顿学院
史林德林 史林德林学院
"""

# A set of pure function words: they appear tens of thousands of times and would leave the co-occurrence matrix as
# almost only "的/了/是". Filtered by default (use --keep-stopwords to keep the raw corpus; the contrast is itself an experiment).
# Intentionally keeping content-bearing frequent words (说/道/来/去/见/打) — leave those to word2vec subsampling
# or GloVe's f(x) weight; deleting them loses information.
DEFAULT_STOPWORDS = """\
的 了 着 是 在 有 和 与 及 就 都 也 又 还 只 而 或 但 却 因 故 若 如 于 其 之 者 所 乃 遂
我 你 他 她 它 我们 你们 他们 自己 这个 那个 这 那 此 彼 何 怎 怎么 如何 为何
一 二 三 四 五 六 七 八 九 十 百 千 万 两 几 些 个 般 样 等
不 未 无 非 莫 没 很 更 最 再 才 便 即 仍 尚 且
"""

# ============================================================ 4. Main pipeline
def ensure_aux_files(dict_path: Path, alias_path: Path) -> None:
    if not dict_path.exists():
        dict_path.write_text(DEFAULT_WORDS, encoding="utf-8")
        print(f"wrote user dictionary {dict_path.name} ({len(DEFAULT_WORDS.split())} words, edit freely)")
    if not alias_path.exists():
        alias_path.write_text(DEFAULT_ALIASES, encoding="utf-8")
        print(f"wrote alias table {alias_path.name} (one line: canonical alias1 alias2 …)")


def load_user_dict(path: Path) -> list[str]:
    words = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            words.extend(line.split())
    return words


def load_aliases(path: Path) -> dict[str, str]:
    alias = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            canonical, variants = parts[0], parts[1:]
            alias[canonical] = canonical
            for v in variants:
                alias[v] = canonical
    return alias


def merge_chunks(items: list[tuple[int, list[str]]], chunk: int) -> list[list[str]]:
    """Merge adjacent same-paragraph sentences up to ~chunk tokens (never crossing paragraphs).

    Why merge: a Chinese sentence is often only 7~10 words, so with window 5 you rarely see cross-sentence collocations;
    concatenating to ~40 tokens before word2vec / co-occurrence gives much more training signal.
    chunk=0 keeps sentences as units.
    """
    if not chunk:
        return [toks for _, toks in items]
    out, buf, cur_para = [], [], None
    for para, toks in items:
        if para != cur_para:
            if buf:
                out.append(buf)
            buf, cur_para = [], para
        buf.extend(toks)
        if len(buf) >= chunk:
            out.append(buf)
            buf = []
    if buf:
        out.append(buf)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean and tokenize *Harry Potter and the Sorcerer's Stone* with jieba")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="input txt")
    ap.add_argument("--encoding", default=None, help="force an encoding (default: auto-detect)")
    ap.add_argument("--out-dir", type=Path, default=DATA)
    ap.add_argument("--words-out", default="harrypotter_words.txt")
    ap.add_argument("--chars-out", default="harrypotter_chars.txt")
    ap.add_argument("--dict", type=Path, default=None, help="path to the user dictionary")
    ap.add_argument("--chunk", type=int, default=40,
                    help="merge adjacent same-paragraph sentences up to ~N tokens; 0=keep sentences (default 40)")
    ap.add_argument("--alias", action="store_true", help="normalize several names of the same character")
    ap.add_argument("--keep-stopwords", action="store_true", help="do not filter function words")
    ap.add_argument("--char", action="store_true", help="also build the char-level corpus")
    ap.add_argument("--inspect", action="store_true", help="only inspect the file, write nothing")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"input file not found: {args.input}")

    text = read_text(args.input, args.encoding)
    sents, stats = clean_and_split(text)
    n_chars = sum(len(t) for _, t in sents)
    print(f"after cleaning: {stats['sentences']:,} sentences / {stats.get('paragraphs', 0):,} paragraphs / {n_chars:,} chars"
          f" / found {stats['chapters']} chapters")

    if args.inspect:
        print("\nfirst 8 sentences:")
        for _, s in sents[:8]:
            print("  ", s[:60])
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dict_path = args.dict or (args.out_dir / "harrypotter_dict.txt")
    alias_path = args.out_dir / "harrypotter_aliases.txt"
    ensure_aux_files(dict_path, alias_path)

    # ---- initialize jieba
    import jieba
    jieba.setLogLevel("ERROR")            # silence "Building prefix dict…" logs
    for w in load_user_dict(dict_path):
        jieba.add_word(w, freq=10000)
    alias = load_aliases(alias_path) if args.alias else {}
    stops = set() if args.keep_stopwords else set(DEFAULT_STOPWORDS.split())

    # ---- tokenize
    tok_sents, dropped_stop, dropped_short = [], 0, 0
    for para, sent in sents:
        toks = []
        for t in jieba.cut(sent, cut_all=False):
            if not TOKEN_OK.fullmatch(t):
                continue
            if alias:
                t = alias.get(t, t)
            if t in stops:
                dropped_stop += 1
                continue
            toks.append(t)
        if len(toks) >= 2:
            tok_sents.append((para, toks))
        else:
            dropped_short += 1

    # ---- merge into training lines
    corpus = [c for c in merge_chunks(tok_sents, args.chunk) if len(c) >= 3]

    # ---- write the word-level corpus
    words_path = args.out_dir / args.words_out
    with words_path.open("w", encoding="utf-8") as f:
        for toks in corpus:
            f.write(" ".join(toks) + "\n")

    # ---- statistics
    counter = Counter(t for toks in corpus for t in toks)
    n_tokens = sum(counter.values())
    lens = [len(t) for t in corpus]
    cum, cover = 0, {}
    for k, (_, c) in enumerate(counter.most_common(), 1):
        cum += c
        if k in (100, 1000, 5000):
            cover[f"top{k}"] = round(cum / n_tokens, 3)
    stats_words = dict(
        **stats,
        mode="word",
        tokens_per_line=args.chunk,
        lines=len(corpus),
        tokens=n_tokens,
        vocab_size=len(counter),
        hapax=sum(1 for c in counter.values() if c == 1),
        mean_len=round(sum(lens) / max(len(corpus), 1), 1),
        max_len=max(lens) if lens else 0,
        dropped_short=dropped_short,
        dropped_stop=dropped_stop,
        alias=bool(args.alias),
        filter_stopwords=not args.keep_stopwords,
        coverage=cover,
        top50=[[w, c] for w, c in counter.most_common(50)],
    )

    print(f"\n* word-level corpus → {words_path.relative_to(HERE)}")
    print(f"  {len(corpus):,} lines / {n_tokens:,} tokens / vocab {len(counter):,}"
          f" / mean {stats_words['mean_len']} words per line")
    print(f"  hapax (count==1) {stats_words['hapax']:,}, {stats_words['hapax']/max(len(counter),1):.1%} of the vocab")
    print(f"  coverage: top100 {cover['top100']:.1%} / top1000 {cover['top1000']:.1%} / top5000 {cover['top5000']:.1%}")
    print("  Top 30:", "  ".join(f"{w}({c})" for w, c in counter.most_common(30)))
    for mc in (2, 5, 10, 20):
        kept = [c for c in counter.values() if c >= mc]
        cover_mc = sum(kept) / n_tokens
        stats_words.setdefault("min_count", {})[str(mc)] = {"words": len(kept), "token_coverage": round(cover_mc, 3)}
        print(f"  min_count={mc:<2} → vocab {len(kept):>6,}, covers {cover_mc:.1%} of tokens")
    print("  preview:", " ".join(corpus[0][:30]), "…")

    # ---- char-level corpus (optional)
    if args.char:
        chars_path = args.out_dir / args.chars_out
        char_counter = Counter()
        with chars_path.open("w", encoding="utf-8") as f:
            for para, sent in sents:
                cs = [c for c in sent if "\u4e00" <= c <= "\u9fff"]
                if len(cs) >= 5:
                    f.write(" ".join(cs) + "\n")
                    char_counter.update(cs)
        stats["total_chars"] = sum(char_counter.values())
        stats["char_vocab"] = len(char_counter)
        print(f"\nchar-level corpus → {chars_path.relative_to(HERE)}: "
              f"{sum(char_counter.values()):,} chars / char vocab {len(char_counter):,}")

    stem = Path(args.words_out).stem
    stats_path = args.out_dir / ("harrypotter_stats.json" if stem == "harrypotter_words" else f"{stem}_stats.json")
    stats_path.write_text(json.dumps(stats_words, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"stats → {stats_path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
