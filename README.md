# Hybrid RAG Pipeline with Hybrid Search

**🚀 Live Demo:** [https://hybrid-rag-pipeline-0x25.onrender.com](https://hybrid-rag-pipeline-0x25.onrender.com) · 54 tests passing
>
> Free-tier hosting: first load may take ~30–60s to wake. Runs in mock/local mode until the owner adds Gemini/Groq API keys in Render.

Production-style RAG over a company's internal docs — policies and runbooks —
with **grounded answers and verified citations**. Dense retrieval and BM25 run
side by side, Reciprocal Rank Fusion merges their rankings, a reranker
re-scores the shortlist, and every sentence of the answer must cite a chunk
that actually supports it.

**Runs end-to-end with no API key and no model download.** The default dense
embedder, BM25 index, reranker and answer generator are all implemented
locally. Grounded LLM generation is **Gemini-first** (`GEMINI_API_KEY`,
primary) with **Groq fallback** (`GROQ_API_KEY`), then OpenAI/Claude if
configured; sentence-transformers embeddings, ChromaDB/Qdrant storage
and Cohere reranking are optional adapters (`app/adapters.py`),
env-gated and lazy-imported. With no key at all, answers stay extractive.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[txt / md / pdf upload] --> B[Section-aware chunking<br/>180 words, 40 overlap, metadata]
        B --> C[(Chunk store<br/>in-memory)]
    end
    subgraph Index
        C --> D[Dense index<br/>hashing TF-IDF vectors]
        C --> E[BM25 inverted index<br/>from scratch]
    end
    Q[Question] --> D
    Q --> E
    D -->|cosine ranking| F[RRF fusion<br/>k = 60]
    E -->|BM25 ranking| F
    F --> G[Reranker<br/>joint query×chunk features]
    G --> H[Top-k chunks]
    H --> I[Grounded answer<br/>extractive + citations<br/>or optional LLM]
    I --> J[Citation verification<br/>unsupported claims flagged]
    J --> K[Answer + dense / BM25 /<br/>hybrid rankings + scores]
```

## How it works

### Chunking (`app/chunking.py`)
Documents are split by Markdown headings into sections, then sentences are
greedily packed into ≤180-word chunks. Each next chunk re-includes the last
40 words of the previous one, so a fact straddling a boundary is still
retrievable whole. Over-long sentences are hard-split with the same overlap.
Every chunk carries provenance — doc id, title, source, section, chunk index,
char offsets — and citations point at chunk ids like
`leave-policy-e3c60c636d::c0`.

### Dense retrieval (`app/retrieval.py`)
A signed feature-hashing vectorizer (dim 512) over unigrams + bigrams,
TF-IDF weighted with IDF fitted on the ingested corpus, L2-normalised so
cosine similarity is a dot product. Deterministic, dependency-free, and
honestly *lexical-semantic* rather than neural — see Limitations.

### BM25, from scratch
Okapi BM25 (k1 = 1.5, b = 0.75) over an inverted index, with the
Robertson IDF variant `log(1 + (N − df + 0.5)/(df + 0.5))` so IDF is never
negative. BM25 is what saves exact-term queries — error codes, `SEV1`,
`6000 rupees` — that dense vectors blur.

### Hybrid fusion: Reciprocal Rank Fusion
`score(d) = Σ 1/(60 + rank(d))` over the dense and BM25 ranked lists.
Rank-based fusion means the incompatible cosine and BM25 score scales never
need calibrating against each other, and a chunk both retrievers agree on
beats a chunk only one of them loves.

### Reranking
A cross-encoder-*style* local reranker scores query and chunk **jointly**
(unlike the bi-encoder-style dense side): query-term coverage, bigram
overlap, exact-phrase match, title/section match, term-proximity window,
plus the dense and normalised BM25 scores. The feature breakdown is returned
per chunk (`rerank_features`) so ranking decisions are explainable.
Cohere Rerank is available as an optional adapter.

### Grounded answers + citation verification (`app/store.py`)
By default the answer is **extractive**: the best supporting sentences are
lifted verbatim from the top chunks (ranked by IDF-weighted query coverage),
each followed by its `[chunk_id]` citation. It cannot invent wording, and
when nothing supports an answer it says so instead of guessing. With
`"mode": "llm"` (which the frontend requests), generation goes to
**Gemini** (`gemini-2.0-flash` by default) first, falls back to **Groq**
(`llama-3.3-70b-versatile`), then OpenAI / Anthropic if those keys are
set, and finally back to the extractive answer if no provider is
configured or every configured provider fails. The response `mode`
labels what actually answered (e.g. `"llm (gemini)"`, `"llm (groq)"`),
the prompt demands a citation per sentence, retrieved excerpts are
fenced as untrusted data, and the same verifier checks the result.

The verifier splits the answer into claim sentences and requires each one to
cite a chunk whose content words support it (≥ 0.35 overlap, or verbatim
containment). Uncited sentences, citations to unknown chunks, and citations
that don't support the claim are all flagged `unsupported` in the response —
never silently passed.

### Evaluation
`sample_data/qa_eval.json` holds 10 questions with expected source documents.
`GET /evaluate` (or `python evaluate.py`) reports **recall@k**, **MRR** and
**citation support rate** with per-question ranks.

**Measured on the seeded corpus** (8 documents, 24 chunks):

| Metric | Value |
|---|---|
| Recall@4 | **1.00** (10/10, expected doc ranked #1 every time) |
| MRR | **1.00** |
| Citation support | **1.00** (28/28 claim sentences supported, 0 unsupported) |
| Tests | **54 passed** (`pytest -q`, incl. 21 security regressions, 10 LLM-adapter tests with mocked provider HTTP, + frontend-serving test) |

Small, clean sample corpus — treat these as a correctness smoke test of the
pipeline, not a benchmark claim. The eval harness is the reusable part:
point it at a bigger QA set and the same numbers become meaningful.

## Quick start

```bash
cd hybrid-rag-pipeline
cd frontend && npm ci && npm run build && cd ..   # build the React UI once
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
# Frontend:  http://localhost:8000/
# API docs:  http://localhost:8000/docs
```

Or with Docker:

```bash
docker compose up --build        # http://localhost:8000/
```

The 8 sample internal docs (leave/expense/security/remote-work policies,
incident & deployment runbooks, onboarding, performance review) are seeded
on startup. Set `SEED_SAMPLE_CORPUS=0` to start empty. FastAPI serves the
built frontend (`frontend/dist`) at `/` with same-origin assets; opened
without a backend, the same pipeline runs as a JS simulation over the same
corpus, and it switches to the live API when served. For UI development:
`cd frontend && npm run dev` (Vite proxies API calls to :8000).

## Deployment (Render)

`render.yaml` is a Render Blueprint for one free Docker web service
(`hybrid-rag-pipeline`, Singapore region, health check `/health`,
auto-deploy on push). The Dockerfile honours Render's injected `$PORT`
(default 8000 locally) and runs as a non-root user.

1. Render dashboard → New → Blueprint → select this repo.
2. When prompted, set **`GEMINI_API_KEY`** (primary LLM) and
   **`GROQ_API_KEY`** (fallback). They are `sync: false` in
   `render.yaml`, so they are entered in the dashboard only and never
   committed. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `COHERE_API_KEY`
   and `INGEST_API_KEY` are optional prompts — set `INGEST_API_KEY` to
   gate ingest/`POST /evaluate` on the public URL.
3. Deploy, then check `https://<service>.onrender.com/health`.

Model defaults are `GEMINI_MODEL=gemini-2.0-flash` and
`GROQ_MODEL=llama-3.3-70b-versatile` (set in `render.yaml`, overridable
in the dashboard). If neither key is set the service still runs, with
extractive cited answers. Note the free tier sleeps when idle, so the
first request after a pause is slow, and the in-memory corpus reseeds
from `sample_data/` on every restart.

## Frontend (built from the muse-frontend template)

The UI is a React + Vite + TypeScript app in `frontend/`, **built from the
downloaded [nicoburniske/muse-frontend](https://github.com/nicoburniske/muse-frontend)
template** rather than a hand-rolled layout:

- **Copied verbatim** (only import paths adapted, attribution header in each
  file): its `src/lib/component/` UI kit — `Button`, `Input`, `Badge`,
  `Tabs`, `Progress`, `ScrollArea`, `Seperator`, `Card`, `Table`, `TextArea`,
  `Label`, `Skeleton`, `Alert` — plus the `cn()` helper (`src/util/Utils.ts`)
  and `Prettify` type.
- **Theme**: the template's Tailwind config (HSL CSS-variable tokens,
  container, radius, accordion keyframes) and its `[data-theme='dark']`
  token block from `src/index.css`, applied by default — dark, no white
  background. Unused template plugins/themes were trimmed.
- **Layout**: the template's `SideNavBar` pattern (w-20 gradient rail,
  rounded icon pills) adapted to this app's sections; Heroicons, as in the
  template. Distinct from the Ant Design dashboard used in another project.
- **Licence**: muse-frontend is GPL-3.0; its licence ships at
  `frontend/LICENSE.muse-frontend` and the copied components remain under it.
- **Dependencies** were upgraded only as needed to build on current Node
  (React 18.3, Vite 6, Tailwind 3.4, current Radix releases); the template's
  GraphQL/Spotify/Jotai stack is not used. `npm run build` type-checks
  (`tsc`) and emits `frontend/dist` (JS ≈248 kB / 80 kB gzip).
- Functionality: question box + sample chips, dense vs BM25 vs
  hybrid-reranked lanes with scores and highlighted terms, cited answer with
  clickable citation badges, evaluation table, ingest form (with optional
  `X-API-Key` field), documents table — live API when served, standalone
  simulation of the same pipeline/corpus otherwise. Audited with the
  impeccable detector (`impeccable detect` on the built HTML: no findings).

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status + document/chunk counts |
| `GET /` | Frontend |
| `POST /ingest` | Ingest `{title, content, source?, metadata?}` → chunks with metadata |
| `POST /ingest/file` | Upload `.txt` / `.md`, or `.pdf` text via pypdf |
| `GET /documents` | Indexed documents with sections and chunk counts |
| `POST /query` | `{question, top_k?, mode?: "extractive"\|"llm"}` → answer, `mode` label (`llm (gemini)` / `llm (groq)` / extractive fallback), citations, verification, dense/BM25/hybrid rankings with scores |
| `GET /evaluate` | Recall@k / MRR / citation support on the sample QA set |
| `POST /evaluate` | Same, with your own `qa_items` |

```bash
curl localhost:8000/health

curl -X POST localhost:8000/query -H 'Content-Type: application/json' -d '{
  "question": "How many days of paid annual leave do employees get?", "top_k": 4}'

curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' -d '{
  "title": "Parking Policy",
  "content": "# Parking\n## Permits\nEmployee parking permits cost 500 rupees per month."}'

curl -F file=@handbook.pdf localhost:8000/ingest/file
curl "localhost:8000/evaluate?top_k=4"
```

Example answer from `/query`:

> Full-time employees receive 24 days of paid annual leave per calendar year
> [leave-policy-…::c0]. Annual leave accrues at 2 days per month …
> — verification: 3 supported, 0 unsupported

## Tests & evaluation

```bash
pytest -q            # 54 tests: chunking, BM25, dense, RRF, rerank,
                     # citation verification, end-to-end query, eval, API,
                     # security regressions (tests/test_security.py),
                     # + LLM adapters (tests/test_adapters.py, mocked HTTP:
                     #   Gemini/Groq shape+auth, precedence, fallback)
python evaluate.py   # recall@4 / MRR / citation support, per-question ranks
```

## Configuration (`.env.example`)

All optional. `CHUNK_SIZE`, `CHUNK_OVERLAP`, `SEED_SAMPLE_CORPUS`,
`SAMPLE_DATA_DIR`, `INGEST_API_KEY`, `CORS_ORIGINS`, and the
`MAX_*` size/count caps (see `.env.example`); `GEMINI_API_KEY` (primary)
and `GROQ_API_KEY` (fallback), then optional `OPENAI_API_KEY` /
`ANTHROPIC_API_KEY` (+ model names) for LLM generation; `COHERE_API_KEY`
for Cohere rerank; `QDRANT_URL` for the Qdrant adapter. On Render these
come from `render.yaml` (`sync: false` dashboard prompts).


## Security / threat model

Ingested documents and uploaded files are treated as **untrusted input** —
the realistic attacker here is a hostile document or file, not just a
hostile user.

| Threat | Defence |
|---|---|
| Memory DoS via huge upload/body | Streaming body cap (2 MB, drain-and-discard → 413); uploads read in bounded chunks; doc ≤200k chars, ≤200 docs, ≤5,000 chunks |
| PDF parser abuse | `%PDF-` magic check (no extension spoofing), ≤100 pages, extracted-text cap (decompression-bomb guard), encrypted/corrupt PDFs → generic 422 |
| Path traversal / binary-as-text | Client filename is basename-sanitised and never used as a path; NUL-byte binary and non-UTF-8 text rejected |
| Stored XSS via ingested docs | React renders every title/section/answer as text nodes (no `dangerouslySetInnerHTML` sink; regression-tested); term highlighting is segment-wise React nodes; CSP `script-src 'self'` + `nosniff` + frame-deny headers |
| Prompt injection in retrieved docs | Extractive mode never quotes instruction-like sentences; LLM mode fences excerpts as `<untrusted_document_excerpts>` under a system prompt that treats them as data, and the citation verifier still checks output |
| Citation spoofing | Verifier requires word support **and** exact number match — "60 days" citing a "30 days" chunk is flagged unsupported |
| Abuse / unauthenticated ingest | Per-IP rate limits (ingest 30/min, query 120/min); set `INGEST_API_KEY` to require `X-API-Key` (constant-time compare) on ingest + `POST /evaluate` before exposing beyond localhost |
| SSRF / secret leakage | Provider URLs are fixed HTTPS constants, responses size-capped, keys env-only and never logged/echoed; validation errors strip submitted input; generic 500s |
| Container escape surface | Non-root user, read-only FS, `cap_drop: ALL`, `no-new-privileges`, memory limit, localhost-only port binding in compose |

CORS is off by default (same-origin); `CORS_ORIGINS` accepts an explicit
allowlist (never `*`). Duplicate content is deduped by SHA-256 across
titles. Known residual: no per-user auth/tenancy in the default demo mode —
that is what `INGEST_API_KEY` + a reverse proxy are for.

## Honest limitations

- **Default embeddings are hashing TF-IDF, not neural.** They capture
  lexical overlap (with bigrams), not true paraphrase semantics. For real
  semantic search, plug in `sentence_transformer_embedder()` from
  `app/adapters.py` — the retrieval interface doesn't change.
- **In-memory store.** Indexes rebuild on ingest; fine for thousands of
  chunks, not millions. ChromaDB/Qdrant adapters are provided for the
  persistent/ANN step.
- **Citation verification is lexical.** It proves the cited chunk shares the
  claim's content words (or contains it verbatim); it does not do NLI-style
  entailment. A fluent-but-wrong LLM sentence reusing chunk vocabulary could
  pass — which is why extractive is the default.
- **PDF support is text extraction only** (pypdf): scanned/image PDFs yield
  no text and are rejected with a clear error; no OCR, no table structure.
- Eval numbers above are on a 10-question set over 8 short docs — a smoke
  test, not a benchmark.

## Resume bullets

- Built a production-style RAG pipeline (FastAPI) over internal policy/runbook
  docs: section-aware chunking with overlap + provenance metadata, hybrid
  dense (hashing TF-IDF) + from-scratch BM25 retrieval, Reciprocal Rank
  Fusion, and a joint-feature reranker with per-chunk score breakdowns.
- Implemented grounded answering with citation verification — every claim
  sentence must cite a supporting chunk or is flagged unsupported; extractive
  cited answers with no API key, Gemini-primary / Groq-fallback generation
  (then OpenAI/Claude) behind the same verifier.
- Added an evaluation harness (recall@k, MRR, citation support rate):
  recall@4 = 1.00 and MRR = 1.00 on a 10-question QA set over 8 seeded docs /
  24 chunks, 28/28 claim sentences citation-supported; 54 pytest tests
  covering chunking, BM25, RRF, reranking, verification, the API,
  security regressions (upload abuse, XSS, prompt injection, caps) and
  mocked Gemini/Groq adapter precedence/fallback.
- Shipped a dark React + TypeScript frontend (built from the
  nicoburniske/muse-frontend template's Radix/shadcn-style components)
  visualising dense vs BM25 vs hybrid rankings with scores and highlighted
  citations (live API + standalone JS simulation), served by FastAPI under a
  `script-src 'self'` CSP, plus multi-stage Dockerfile/docker-compose.

## Interview Q&A

**Why hybrid search instead of just embeddings?**
Dense vectors blur exact terms — error codes, IDs, numbers, rare names.
BM25 nails those but misses paraphrases. Hybrid gets both failure modes
covered; in this corpus, "SEV1 … 60 minutes" is a BM25-shaped query while
"how much time off do I get" is a dense-shaped one.

**Why RRF instead of averaging scores?**
Cosine ∈ [−1, 1] and BM25 ∈ [0, ∞) aren't comparable; normalising them is
fragile and corpus-dependent. RRF fuses *ranks*, which are scale-free, and
the k = 60 constant dampens the difference between rank 1 and rank 2 so
agreement between retrievers matters more than one retriever's top pick.

**How does chunking affect retrieval quality?**
Too large → diluted embeddings and wasted context; too small → facts split
across chunks and lost. Section-aware packing keeps a policy clause together,
and the 40-word overlap rescues boundary-straddling facts. Metadata
(section, title) also feeds the reranker's title-match feature.

**Bi-encoder vs cross-encoder reranking?**
Dense retrieval encodes query and chunk separately — fast, precomputable,
but the query never "sees" the chunk. Reranking scores them jointly, which
is more accurate but too slow for the whole corpus, so it runs only on the
fused shortlist. My local reranker mimics that joint scoring with
interaction features; Cohere Rerank is the drop-in neural version.

**How do you stop hallucinations?**
Three layers: extractive-by-default generation (sentences lifted verbatim),
mandatory per-sentence citations, and a verifier that flags any claim whose
cited chunk doesn't support it. Plus an explicit refusal when retrieval
finds nothing supporting. If an LLM generates instead, the verifier still
runs — generation is never trusted unchecked.

**How would you scale this?**
Swap hashing TF-IDF for sentence-transformers, move vectors to
ChromaDB/Qdrant with ANN search, persist BM25 (e.g. OpenSearch), make
ingestion async with a queue, cache embeddings by content hash, and grow
the eval set before tuning anything — recall@k/MRR on real questions first,
optimisation second.
