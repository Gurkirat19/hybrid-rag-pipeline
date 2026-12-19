"""Tests: chunking, BM25, dense, RRF, reranking, citation verification,
end-to-end query, evaluation, and the HTTP API."""
import pytest
from fastapi.testclient import TestClient

from app.chunking import chunk_document, split_sections, split_sentences
from app.retrieval import (
    BM25Index,
    HashingTfidfEmbedder,
    cosine,
    reciprocal_rank_fusion,
    rerank_score,
    tokenize,
)
from app.store import DocumentStore, default_sample_dir, load_qa, verify_citations


@pytest.fixture(scope="module")
def store():
    s = DocumentStore()
    s.seed_sample_corpus(default_sample_dir())
    return s


# ------------------------------------------------------------- chunking ---
def test_chunking_metadata_and_sections():
    chunks = chunk_document(
        "Policy", "# Policy\n## Leave\nEmployees get leave. It accrues monthly.\n"
                  "## Sick\nSick leave is separate.", source="test")
    assert len(chunks) == 2
    assert chunks[0].section == "Leave" and chunks[1].section == "Sick"
    assert chunks[0].title == "Policy" and chunks[0].source == "test"
    assert chunks[0].chunk_id.endswith("::c0")
    assert chunks[0].word_count == len(chunks[0].text.split())


def test_chunking_overlap_carries_context():
    sentences = " ".join(f"Sentence number {i} contains unique marker{i} words here."
                         for i in range(30))
    chunks = chunk_document("Doc", sentences, chunk_size=40, overlap=10)
    assert len(chunks) > 2
    assert all(c.word_count <= 55 for c in chunks)  # budget + overlap seed
    # The tail of chunk 0 reappears at the head of chunk 1.
    tail = chunks[0].text.split()[-5:]
    assert " ".join(tail) in chunks[1].text


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_document("Doc", "hello world", chunk_size=10, overlap=10)


def test_split_helpers():
    assert split_sentences("One here. Two there! Three?") == [
        "One here.", "Two there!", "Three?"]
    sections = split_sections("intro text\n# T\n## A\nbody a")
    assert sections[0][0] == "(intro)" and sections[1][0] == "A"


# ----------------------------------------------------------------- BM25 ---
def test_bm25_ranks_exact_term_document_first():
    index = BM25Index([
        "the cat sat on the mat",
        "quantum entanglement enables spooky action",
        "the dog barked at the cat",
    ])
    scores = index.scores("quantum entanglement")
    assert max(scores, key=scores.get) == 1
    assert 0 not in scores  # no query term -> no score


def test_bm25_term_frequency_and_length_normalisation():
    index = BM25Index([
        "leave leave leave policy",
        "leave " + "filler " * 60,
    ])
    scores = index.scores("leave")
    assert scores[0] > scores[1]  # higher tf, shorter doc wins


def test_bm25_rare_term_beats_common_term():
    index = BM25Index(["policy leave", "policy sick", "policy travel"])
    assert index.idf["leave"] > index.idf["policy"]


# ---------------------------------------------------------------- dense ---
def test_dense_embedding_similarity():
    emb = HashingTfidfEmbedder().fit(
        ["annual leave policy", "sick leave rules", "deployment rollback plan"])
    q = emb.embed("annual leave")
    assert cosine(q, emb.embed("annual leave policy")) > \
        cosine(q, emb.embed("deployment rollback plan"))
    assert cosine(q, q) == pytest.approx(1.0, abs=1e-6)


def test_tokenize_drops_stopwords():
    assert tokenize("What is the leave policy?") == ["leave", "policy"]


# ------------------------------------------------------------------ RRF ---
def test_rrf_rewards_agreement_between_rankers():
    fused = reciprocal_rank_fusion([[0, 1, 2], [1, 0, 3]], k=60)
    # Docs ranked top-2 by both beat docs ranked by only one list.
    assert fused[0] > fused[2] and fused[1] > fused[3]
    assert fused[0] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_weights():
    fused = reciprocal_rank_fusion([[0], [1]], k=60, weights=[2.0, 1.0])
    assert fused[0] == pytest.approx(2 * fused[1])


# ------------------------------------------------------------- reranker ---
def test_reranker_prefers_coverage_and_phrase():
    good, feats = rerank_score(
        "annual leave days", "Employees receive 24 annual leave days per year.",
        title="Leave Policy", dense_score=0.4, bm25_score=5.0, bm25_max=5.0)
    bad, _ = rerank_score(
        "annual leave days", "The deployment pipeline rolls back on errors.",
        title="Deployment", dense_score=0.05, bm25_score=0.1, bm25_max=5.0)
    assert good > bad
    assert feats["coverage"] == 1.0 and feats["exact_phrase"] == 1.0


# --------------------------------------------------- citation verifier ---
def test_citation_verification_supported():
    chunks = {"doc::c0": "Employees receive 24 days of paid annual leave."}
    result = verify_citations(
        "Employees receive 24 days of paid annual leave [doc::c0].", chunks)
    assert result["supported"] == 1 and result["unsupported"] == 0


def test_citation_verification_flags_unsupported_and_uncited():
    chunks = {"doc::c0": "Employees receive 24 days of paid annual leave."}
    result = verify_citations(
        "The office is on Mars [doc::c0]. Salaries double every year. "
        "Leave is generous [missing::c9].", chunks)
    assert result["supported"] == 0 and result["unsupported"] == 3
    reasons = [c["reason"] for c in result["claims"]]
    assert reasons[1] == "no citation"


def test_citation_after_period_is_normalised():
    chunks = {"doc::c0": "Employees receive 24 days of paid annual leave."}
    result = verify_citations(
        "Employees receive 24 days of paid annual leave. [doc::c0]", chunks)
    assert result["supported"] == 1


# ------------------------------------------------------------ end-to-end ---
def test_query_end_to_end_grounded_and_cited(store):
    out = store.query("How many days of paid annual leave do employees get?")
    assert "24 days" in out["answer"]
    assert out["citations"], "answer must carry citations"
    assert out["verification"]["unsupported"] == 0
    assert out["results"][0]["title"] == "Leave Policy"
    for lane in ("dense_ranking", "bm25_ranking", "hybrid_ranking"):
        assert out[lane], f"{lane} must be populated"
    top = out["results"][0]
    assert top["dense_score"] > 0 and top["bm25_score"] > 0
    assert top["rrf_score"] > 0 and 0 <= top["rerank_score"] <= 1


def test_query_out_of_scope_refuses(store):
    out = store.query("What is the population of the capital of France?")
    # Either an explicit refusal, or a cited answer — never an uncited claim.
    assert out["verification"]["unsupported"] == 0


def test_ingest_then_query_new_document(store):
    s = DocumentStore()
    info = s.ingest("Parking Policy",
                    "# Parking\n## Permits\nEmployee parking permits cost "
                    "500 rupees per month and are issued by facilities.")
    assert info["chunk_count"] >= 1
    out = s.query("How much does an employee parking permit cost?")
    assert "500 rupees" in out["answer"]
    # Re-ingesting identical content replaces, never duplicates.
    s.ingest("Parking Policy",
             "# Parking\n## Permits\nEmployee parking permits cost "
             "500 rupees per month and are issued by facilities.")
    assert len(s.documents) == 1


def test_evaluate_metrics(store):
    result = store.evaluate(load_qa(default_sample_dir() / "qa_eval.json"), top_k=4)
    assert result["questions"] == 10
    assert result["recall_at_k"] >= 0.9
    assert result["mrr"] >= 0.9
    assert result["citation_support_rate"] == 1.0


# ------------------------------------------------------------------- API ---
@pytest.fixture(scope="module")
def client():
    from app.main import app
    return TestClient(app)


def test_api_health_and_documents(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["documents"] >= 8
    docs = client.get("/documents").json()
    assert docs["count"] == health["documents"]


def test_api_query_ingest_evaluate(client):
    out = client.post("/query", json={
        "question": "What is the hotel reimbursement cap in metro cities?"}).json()
    assert "6000" in out["answer"]
    assert out["verification"]["unsupported"] == 0

    created = client.post("/ingest", json={
        "title": "Cafeteria Menu",
        "content": "# Cafeteria\n## Lunch\nLunch is served from 12 PM to 3 PM "
                   "and costs 80 rupees for employees."})
    assert created.status_code == 201
    out = client.post("/query", json={
        "question": "What time is lunch served in the cafeteria?"}).json()
    assert "12 PM" in out["answer"]

    metrics = client.get("/evaluate").json()
    assert metrics["recall_at_k"] >= 0.9 and metrics["mrr"] >= 0.9


def test_api_rejects_empty_question(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
