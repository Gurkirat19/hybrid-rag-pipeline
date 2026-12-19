"""Retrieval core: dense (hashing TF-IDF), BM25 from scratch, RRF fusion,
and a local cross-encoder-style reranker. No API key, no model download.

Dense side
----------
A signed feature-hashing vectorizer (dim=512) over unigrams+bigrams,
TF-IDF weighted with IDF fitted on the ingested corpus, L2-normalised so
cosine similarity is a dot product. It is *lexical-semantic*, not a neural
embedding — honest limitation, documented in the README. Swap in
sentence-transformers via ``app/adapters.py`` without touching callers.

Sparse side
-----------
Okapi BM25 implemented from scratch (k1=1.5, b=0.75, Robertson IDF with
the +1 smoothing variant so IDF is never negative).

Fusion
------
Reciprocal Rank Fusion (RRF, k=60): score = sum 1/(k + rank) over the two
ranked lists. Rank-based, so the incompatible BM25/cosine scales never
need calibrating against each other.

Reranker
--------
Cross-encoder-*style*: query and chunk are scored jointly (not as separate
vectors) from interaction features — term coverage, exact-phrase match,
bigram overlap, title/section match, term proximity window, plus the two
retrieval scores. Optional Cohere Rerank adapter in ``app/adapters.py``.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict

TOKEN_RE = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*", re.UNICODE)
STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been being "
    "what how when where who whom which why can could should would do does "
    "did i you he she it we they my your our their me him her us them this "
    "that these those at by from as if then than so such into about over "
    "under per via am an".split()
)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = TOKEN_RE.findall((text or '').lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def _ngrams(tokens: list[str]) -> list[str]:
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


# ---------------------------------------------------------------- dense ---
class HashingTfidfEmbedder:
    """Signed feature hashing + corpus IDF. Deterministic, dependency-free."""

    def __init__(self, dim: int = 512):
        if not 16 <= dim <= 8192:
            raise ValueError("dim must be between 16 and 8192")
        self.dim = dim
        self.idf: dict[str, float] = {}
        self.n_docs = 0

    def fit(self, texts: list[str]) -> "HashingTfidfEmbedder":
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(_ngrams(tokenize(text))))
        self.n_docs = max(1, len(texts))
        self.idf = {
            term: math.log((self.n_docs + 1) / (count + 1)) + 1.0
            for term, count in df.items()
        }
        return self

    def _bucket(self, term: str) -> tuple[int, float]:
        digest = hashlib.md5(term.encode()).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return idx, sign

    def embed(self, text: str) -> list[float]:
        counts = Counter(_ngrams(tokenize(text)))
        vec = [0.0] * self.dim
        default_idf = math.log(self.n_docs + 1) + 1.0
        for term, count in counts.items():
            idx, sign = self._bucket(term)
            tf = 1.0 + math.log(count)
            vec[idx] += sign * tf * self.idf.get(term, default_idf)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both L2-normalised


# ----------------------------------------------------------------- BM25 ---
class BM25Index:
    """Okapi BM25 from scratch over an in-memory chunk list."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(texts)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, tokens in enumerate(self.doc_tokens):
            for term in set(tokens):
                self.postings[term].append(i)

    def scores(self, query: str) -> dict[int, float]:
        query_terms = tokenize(query)
        result: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(query_terms):  # repeats must not amplify
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in self.postings.get(term, []):
                tf = self.term_freqs[i][term]
                denom = tf + self.k1 * (
                    1 - self.b + self.b * (self.doc_len[i] / self.avg_len if self.avg_len else 1)
                )
                result[i] += idf * (tf * (self.k1 + 1)) / denom
        return dict(result)


# --------------------------------------------------------------- fusion ---
def reciprocal_rank_fusion(
    ranked_lists: list[list[int]], k: int = 60, weights: list[float] | None = None
) -> dict[int, float]:
    """RRF: an item ranked r (1-based) in a list contributes weight/(k+r)."""
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[int, float] = defaultdict(float)
    for weight, ranked in zip(weights, ranked_lists):
        for rank, idx in enumerate(ranked, start=1):
            fused[idx] += weight / (k + rank)
    return dict(fused)


def rank_from_scores(scores: dict[int, float], top_n: int) -> list[int]:
    return [i for i, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max(0, top_n)]]


# ------------------------------------------------------------- reranker ---
def _proximity(tokens: list[str], query_terms: set[str]) -> float:
    """1.0 when all query terms sit in a tight window, decaying with span.

    Sliding window over hit positions: O(hits), so a long chunk with many
    repeated query terms cannot turn reranking into a cubic DoS.
    """
    hits = [(i, t) for i, t in enumerate(tokens) if t in query_terms]
    present = {t for _, t in hits}
    if len(present) < 2:
        return 0.0
    need, have, left, best = len(present), {}, 0, None
    for right, (pos, term) in enumerate(hits):
        have[term] = have.get(term, 0) + 1
        while len(have) == need:
            span = pos - hits[left][0] + 1
            best = span if best is None else min(best, span)
            lt = hits[left][1]
            have[lt] -= 1
            if have[lt] == 0:
                del have[lt]
            left += 1
    return len(present) / best if best else 0.0


def rerank_score(
    query: str,
    chunk_text: str,
    title: str = "",
    section: str = "",
    dense_score: float = 0.0,
    bm25_score: float = 0.0,
    bm25_max: float = 1.0,
) -> tuple[float, dict]:
    """Joint query×chunk interaction score in [0, 1] with feature breakdown."""
    q_tokens = tokenize(query)
    q_set = set(q_tokens)
    c_tokens = tokenize(chunk_text)
    c_set = set(c_tokens)
    if not q_set:
        return 0.0, {}

    coverage = len(q_set & c_set) / len(q_set)
    q_bigrams = {f"{a} {b}" for a, b in zip(q_tokens, q_tokens[1:])}
    c_bigrams = {f"{a} {b}" for a, b in zip(c_tokens, c_tokens[1:])}
    bigram = len(q_bigrams & c_bigrams) / len(q_bigrams) if q_bigrams else 0.0
    phrase = 1.0 if " ".join(q_tokens) in " ".join(c_tokens) and len(q_tokens) > 1 else 0.0
    title_hits = len(q_set & set(tokenize(f"{title} {section}"))) / len(q_set)
    proximity = _proximity(c_tokens, q_set)
    bm25_norm = bm25_score / bm25_max if bm25_max > 0 else 0.0

    features = {
        "coverage": round(coverage, 4),
        "bigram_overlap": round(bigram, 4),
        "exact_phrase": phrase,
        "title_match": round(title_hits, 4),
        "proximity": round(proximity, 4),
        "dense": round(max(0.0, dense_score), 4),
        "bm25_norm": round(bm25_norm, 4),
    }
    score = (
        0.30 * coverage
        + 0.15 * bigram
        + 0.10 * phrase
        + 0.10 * title_hits
        + 0.10 * proximity
        + 0.15 * max(0.0, dense_score)
        + 0.10 * bm25_norm
    )
    return round(min(1.0, score), 6), features
