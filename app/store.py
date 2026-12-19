"""In-memory document store + grounded answering + citation verification.

Pipeline per query:
  dense ranking  ─┐
                  ├─ RRF fusion ─ rerank (joint features) ─ top-k chunks
  BM25 ranking   ─┘                                            │
                              extractive cited answer ◀────────┘
                              citation verification (every claim sentence
                              must cite a chunk that actually supports it)

Answer generation is extractive by default (sentences lifted verbatim from
retrieved chunks, each with a citation) so it works with no API key and
cannot hallucinate wording. If a provider key is set (GEMINI_API_KEY
primary, GROQ_API_KEY fallback, then OPENAI_API_KEY / ANTHROPIC_API_KEY)
and ``mode="llm"`` is requested, ``app/adapters.py`` generates instead —
and the same citation verifier still checks the result.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

from .chunking import Chunk, chunk_document, split_sentences
from .retrieval import (
    BM25Index,
    HashingTfidfEmbedder,
    cosine,
    rank_from_scores,
    reciprocal_rank_fusion,
    rerank_score,
    tokenize,
)

CITATION_RE = re.compile(r"\[([^\[\]]+::c\d+)\]")
SUPPORT_THRESHOLD = 0.35  # min content-word overlap claim↔cited chunk

# Hard caps (memory-DoS defence; indexes rebuild on ingest, so corpus size
# is the cost driver). Override via env for a bigger deployment.
MAX_DOC_CHARS = int(os.environ.get("MAX_DOC_CHARS", "200000"))
MAX_DOCUMENTS = int(os.environ.get("MAX_DOCUMENTS", "200"))
MAX_CHUNKS = int(os.environ.get("MAX_CHUNKS", "5000"))
MAX_QUESTION_CHARS = 1000
MAX_QA_ITEMS = 100
# Sentences that read as instructions to the model, not as document facts.
# Extractive answering must never quote them back as if they were content.
_INJECTION_RE = re.compile(
    r"ignore (all |the )?(previous|prior|above) instructions|"
    r"disregard (the )?(system|previous)|reveal (your |the )?(system )?prompt|"
    r"you are now |act as (an? )?(admin|system|developer)|"
    r"forget (everything|your instructions)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


class DocumentStore:
    def __init__(self, chunk_size: int = 180, overlap: int = 40):
        self.chunk_size, self.overlap = chunk_size, overlap
        self._lock = threading.Lock()
        self.documents: dict[str, dict] = {}
        self.chunks: list[Chunk] = []
        self._embedder = HashingTfidfEmbedder()
        self._vectors: list[list[float]] = []
        self._bm25: BM25Index | None = None
        self._content_hashes: dict[str, str] = {}  # sha256(content) -> doc_id

    # ---------------------------------------------------------- ingest ---
    def ingest(self, title: str, content: str, source: str = "api",
               metadata: dict | None = None) -> dict:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content is empty")
        if len(content) > MAX_DOC_CHARS:
            raise ValueError(f"content exceeds {MAX_DOC_CHARS} characters")
        title = (title or "").strip()[:200] or "Untitled"
        source = (source or "api").strip()[:200]
        metadata = _sanitise_metadata(metadata)
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        new_chunks = chunk_document(
            title, content, source=source,
            chunk_size=self.chunk_size, overlap=self.overlap, metadata=metadata,
        )
        if not new_chunks:
            raise ValueError("no chunkable text found")
        with self._lock:
            doc_id = new_chunks[0].doc_id
            existing = self._content_hashes.get(content_hash)
            if existing and existing != doc_id and existing in self.documents:
                # Same bytes under a new title: dedupe, don't double-index.
                doc = self.documents[existing]
                return {**doc, "duplicate": True,
                        "chunks": [c.to_dict() for c in self.chunks
                                   if c.doc_id == existing]}
            replacing = doc_id in self.documents
            if not replacing and len(self.documents) >= MAX_DOCUMENTS:
                raise ValueError(f"document limit reached ({MAX_DOCUMENTS})")
            kept = [c for c in self.chunks if c.doc_id != doc_id]
            if len(kept) + len(new_chunks) > MAX_CHUNKS:
                raise ValueError(f"chunk limit would be exceeded ({MAX_CHUNKS})")
            if replacing:  # re-ingest replaces, never dupes
                self.chunks = kept
            self.documents[doc_id] = {
                "doc_id": doc_id, "title": title, "source": source,
                "chunk_count": len(new_chunks),
                "word_count": len(content.split()),
                "sections": sorted({c.section for c in new_chunks}),
            }
            self.chunks.extend(new_chunks)
            self._content_hashes[content_hash] = doc_id
            self._rebuild_indexes()
            return {**self.documents[doc_id], "duplicate": False,
                    "chunks": [c.to_dict() for c in new_chunks]}

    def _rebuild_indexes(self) -> None:
        texts = [f"{c.title} {c.section} {c.text}" for c in self.chunks]
        self._embedder.fit(texts)
        self._vectors = [self._embedder.embed(t) for t in texts]
        self._bm25 = BM25Index([c.text for c in self.chunks])

    def list_documents(self) -> list[dict]:
        with self._lock:
            return [dict(d) for d in self.documents.values()]

    def seed_sample_corpus(self, sample_dir: str | Path) -> int:
        sample_dir = Path(sample_dir)
        count = 0
        for path in sorted(sample_dir.glob("*.md")) + sorted(sample_dir.glob("*.txt")):
            content = path.read_text(encoding="utf-8")
            m = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
            title = m.group(1).strip() if m else path.stem.replace("-", " ").title()
            self.ingest(title, content, source=f"sample_data/{path.name}")
            count += 1
        return count

    # ----------------------------------------------------------- query ---
    def query(self, question: str, top_k: int = 4, candidate_n: int = 20,
              mode: str = "extractive") -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question is empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question exceeds {MAX_QUESTION_CHARS} characters")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        if not self.chunks:
            return {"question": question, "answer": "No documents ingested yet.",
                    "citations": [], "results": [], "dense_ranking": [],
                    "bm25_ranking": [], "hybrid_ranking": [],
                    "verification": {"supported": 0, "unsupported": 0, "claims": []},
                    "mode": mode}
        with self._lock:
            chunks = list(self.chunks)
            q_vec = self._embedder.embed(question)
            dense_scores = {i: cosine(q_vec, v) for i, v in enumerate(self._vectors)}
            bm25_scores = self._bm25.scores(question) if self._bm25 else {}
            idf_snapshot = dict(self._embedder.idf)

        dense_ranked = rank_from_scores(
            {i: s for i, s in dense_scores.items() if s > 0}, candidate_n)
        bm25_ranked = rank_from_scores(bm25_scores, candidate_n)
        fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], k=60)
        hybrid_ranked = rank_from_scores(fused, candidate_n)

        bm25_max = max(bm25_scores.values(), default=1.0) or 1.0
        reranked = []
        for i in hybrid_ranked:
            c = chunks[i]
            score, features = rerank_score(
                question, c.text, title=c.title, section=c.section,
                dense_score=dense_scores.get(i, 0.0),
                bm25_score=bm25_scores.get(i, 0.0), bm25_max=bm25_max)
            reranked.append((i, score, features))
        reranked.sort(key=lambda t: (-t[1], t[0]))  # deterministic ties
        top = reranked[:top_k]

        def describe(i: int, **extra) -> dict:
            c = chunks[i]
            return {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title,
                    "section": c.section, "source": c.source, "text": c.text,
                    "dense_score": round(dense_scores.get(i, 0.0), 4),
                    "bm25_score": round(bm25_scores.get(i, 0.0), 4),
                    "rrf_score": round(fused.get(i, 0.0), 6), **extra}

        results = [describe(i, rerank_score=s, rerank_features=f) for i, s, f in top]
        answer, used_mode = self._answer(question, results, mode, idf_snapshot)
        verification = verify_citations(answer, {r["chunk_id"]: r["text"] for r in results})
        return {
            "question": question, "answer": answer, "mode": used_mode,
            "citations": sorted({m for m in CITATION_RE.findall(answer)}),
            "results": results,
            "dense_ranking": [describe(i) for i in dense_ranked[:top_k]],
            "bm25_ranking": [describe(i) for i in bm25_ranked[:top_k]],
            "hybrid_ranking": [describe(i) for i in hybrid_ranked[:top_k]],
            "verification": verification,
        }

    def _answer(self, question: str, results: list[dict], mode: str,
                idf: dict | None = None) -> tuple[str, str]:
        if mode == "llm":
            from .adapters import llm_answer_with_provider  # lazy; env-gated
            generated, provider = llm_answer_with_provider(question, results)
            if generated:
                return generated, f"llm ({provider})"
            mode = "extractive (llm unavailable, fell back)"
        q_terms = set(tokenize(question))
        idf = idf if idf is not None else dict(self._embedder.idf)
        q_weight = sum(idf.get(t, 1.0) for t in q_terms) or 1.0
        scored: list[tuple[float, str, str]] = []
        for rank, r in enumerate(results):
            for sentence in split_sentences(r["text"]):
                if _INJECTION_RE.search(sentence):
                    continue  # instruction-like text is not a fact to quote
                s_terms = set(tokenize(sentence))
                if not s_terms:
                    continue
                # IDF-weighted coverage: rare query terms ("annual") count
                # more than common ones ("days", "employees").
                overlap = sum(idf.get(t, 1.0) for t in q_terms & s_terms) / q_weight
                # Prefer high overlap, then earlier (better-ranked) chunks.
                scored.append((overlap - rank * 0.02, sentence, r["chunk_id"]))
        scored.sort(key=lambda t: -t[0])
        picked, seen = [], set()
        for score, sentence, chunk_id in scored:
            if score < 0.12 or sentence in seen:  # weak-overlap filler is dropped
                continue
            picked.append(f"{sentence.rstrip(chr(46))} [{chunk_id}].")
            seen.add(sentence)
            if len(picked) >= 3:
                break
        if not picked:
            return ("I could not find supporting information in the ingested "
                    "documents to answer that question."), mode
        return " ".join(picked), mode

    # -------------------------------------------------------- evaluate ---
    def evaluate(self, qa_items: list[dict], top_k: int = 4) -> dict:
        """Recall@k (expected doc in top-k) + MRR + citation support rate."""
        if not qa_items or not isinstance(qa_items, list):
            raise ValueError("qa_items is empty")
        if len(qa_items) > MAX_QA_ITEMS:
            raise ValueError(f"qa_items exceeds {MAX_QA_ITEMS} items")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        for item in qa_items:
            if (not isinstance(item, dict)
                    or not isinstance(item.get("question"), str)
                    or not item["question"].strip()
                    or len(item["question"]) > MAX_QUESTION_CHARS
                    or not isinstance(item.get("expected_title", ""), str)):
                raise ValueError("each qa item needs a question string "
                                 "and optional expected_title string")
        hits, reciprocal_ranks, details = 0, [], []
        supported = unsupported = 0
        for item in qa_items:
            out = self.query(item["question"], top_k=top_k)
            titles = [r["title"] for r in out["results"]]
            expected = item.get("expected_title", "")
            rank = titles.index(expected) + 1 if expected in titles else 0
            hits += 1 if rank else 0
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            supported += out["verification"]["supported"]
            unsupported += out["verification"]["unsupported"]
            details.append({"question": item["question"],
                            "expected_title": expected,
                            "retrieved_titles": titles,
                            "rank_of_expected": rank or None})
        total_claims = supported + unsupported
        return {
            "questions": len(qa_items), "top_k": top_k,
            "recall_at_k": round(hits / len(qa_items), 4),
            "mrr": round(sum(reciprocal_ranks) / len(qa_items), 4),
            "citation_support_rate": round(supported / total_claims, 4) if total_claims else None,
            "supported_claims": supported, "unsupported_claims": unsupported,
            "details": details,
        }


def _sanitise_metadata(metadata: dict | None) -> dict:
    """Flat, small, string-only metadata — no nested DoS payloads."""
    if not metadata:
        return {}
    if not isinstance(metadata, dict) or len(metadata) > 20:
        raise ValueError("metadata must be an object with at most 20 keys")
    clean = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or len(key) > 64:
            raise ValueError("metadata keys must be strings up to 64 chars")
        if not isinstance(value, (str, int, float, bool)) or (
                isinstance(value, str) and len(value) > 500):
            raise ValueError("metadata values must be scalars up to 500 chars")
        clean[key] = value
    return clean


def verify_citations(answer: str, chunk_texts: dict[str, str]) -> dict:
    """Every claim sentence must cite a chunk that supports it.

    Support = fraction of the claim's content words present in the cited
    chunk >= SUPPORT_THRESHOLD, or the claim appears verbatim in the chunk
    (extractive answers). Uncited sentences and citations to unknown or
    non-supporting chunks are flagged unsupported — never silently passed.
    """
    if answer.strip().startswith("I could not find supporting information"):
        return {"supported": 0, "unsupported": 0, "claims": [], "refusal": True}
    # Normalise "claim. [chunk::c0] Next" -> "claim [chunk::c0]. Next" so the
    # citation stays attached to the sentence it supports when splitting.
    answer = re.sub(r"([.!?])\s+(\[[^\[\]]+::c\d+\])", r" \2\1", answer)
    claims = []
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", answer.strip()) if answer.strip() else []
    for sentence in raw:
        sentence = sentence.strip()
        if not sentence:
            continue
        cited = CITATION_RE.findall(sentence)
        claim_text = CITATION_RE.sub("", sentence).strip(" .")
        claim_terms = set(tokenize(claim_text))
        best_overlap, best_chunk = 0.0, None
        for chunk_id in cited:
            chunk_text = chunk_texts.get(chunk_id)
            if chunk_text is None:
                continue
            if claim_text and claim_text.lower() in chunk_text.lower():
                best_overlap, best_chunk = 1.0, chunk_id
                break
            chunk_terms = set(tokenize(chunk_text))
            overlap = (len(claim_terms & chunk_terms) / len(claim_terms)
                       if claim_terms else 0.0)
            # A claim whose numbers aren't in the chunk ("60 days" citing a
            # "30 days" chunk) is unsupported however high the word overlap.
            claim_nums = {n.replace(",", "") for n in _NUMBER_RE.findall(claim_text)}
            chunk_nums = {n.replace(",", "") for n in _NUMBER_RE.findall(chunk_text)}
            if claim_nums and not claim_nums <= chunk_nums:
                overlap = min(overlap, SUPPORT_THRESHOLD - 0.01)
            if overlap > best_overlap:
                best_overlap, best_chunk = overlap, chunk_id
        supported = bool(cited) and best_overlap >= SUPPORT_THRESHOLD
        claims.append({
            "claim": sentence, "citations": cited,
            "supporting_chunk": best_chunk if supported else None,
            "overlap": round(best_overlap, 4), "supported": supported,
            "reason": ("ok" if supported else
                       "no citation" if not cited else
                       "cited chunk does not support claim"),
        })
    return {
        "supported": sum(1 for c in claims if c["supported"]),
        "unsupported": sum(1 for c in claims if not c["supported"]),
        "claims": claims,
    }


def load_qa(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def default_sample_dir() -> Path:
    env = os.environ.get("SAMPLE_DATA_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "sample_data"
