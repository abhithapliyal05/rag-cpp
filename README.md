# rag-cpp

A Retrieval-Augmented Generation (RAG) document Q&A system built in C++17/20 — not Python.

The point of this project isn't avoiding APIs. It's a deliberate architectural stance: **consume the smart-model parts (embeddings, reranking, final generation) as justified, swappable components, and own the systems layer around them** — retrieval, hybrid search, the reranking pipeline, serving, and especially the evaluation harness. The engineering that makes this project defensible lives in the code around the API calls, not in avoiding them.

## Results

Measured on a 33-question hand-written evaluation set spanning four systems papers (MapReduce, GFS, Dynamo, Raft), with two deliberate out-of-scope questions used to verify the system declines to hallucinate.

| Stage | Recall@3 | MRR | Faithfulness (1–5) |
|---|---|---|---|
| Dense vector search only | 31/33 (93.9%) | 0.869 | — |
| + Hybrid search (BM25 + RRF) | 33/33 (100%) | 0.899 | — |
| + Cross-encoder reranking | 33/33 (100%) | 0.939 | 5.0 (21 of 33 scored) |

Re-measured on 2026-12-15 with the current code, which embeds questions with the bge query prefix (raw output: `eval/results-after-prefix.txt`). Before the prefix change the same eval gave dense 32/33 and MRR 0.866, hybrid MRR 0.919, reranked MRR 0.939 (`eval/results-before-prefix.txt`). An earlier version of this table showed hybrid MRR 0.904, which the pre-prefix code no longer reproduces. Faithfulness is the judge's average over the questions Gemini answered; its free tier errored on the rest, so it is not compared between runs. First-stage differences of about 0.02 are within the noise of 33 questions; the final reranked results are identical before and after the prefix change.

**Recall@3** — did the correct passage appear in the top 3 retrieved chunks, checked against both source document and expected keywords/section.
**MRR (Mean Reciprocal Rank)** — added once recall@3 saturated at 100% and could no longer show further improvement; rewards ranking the correct chunk *earlier*, not just present. Computed identically across all three stages from the same candidate pools for a direct comparison.
**Faithfulness** — LLM-as-judge score (Gemini) on whether the generated answer's claims are actually supported by the retrieved context, not the model's outside knowledge.

Every one of these numbers was investigated, not just reported. Two examples worth knowing:
- An early 97%→100% jump in recall looked like a real gap; investigation found it was a bug in the eval harness (PDF ligature glyphs and a word-form mismatch fooling keyword matching), not a retrieval failure. Fixed the measurement, re-verified.
- Hybrid search initially showed *zero* improvement over dense search — traced to `plainto_tsquery` silently ANDing every word in a natural-language question together, collapsing BM25 to near-zero matches. Fixed with an OR-based tokenized query, verified in isolation before trusting the fix.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["POST /ingest"]
        A[PDF corpus] -->|pdftotext| B[Raw text]
        B -->|structure-aware chunking| C[Chunks + metadata]
        C -->|embed| D[(Postgres + pgvector)]
    end

    subgraph Query["POST /query"]
        Q[Question] -->|embed| E[Query embedding]
        E --> F{Hybrid Search}
        D --> F
        F -->|dense: pgvector cosine| F
        F -->|sparse: Postgres full-text/BM25| F
        F -->|Reciprocal Rank Fusion| G[~20 candidates]
        G -->|bge-reranker-v2-m3| H[Top 5, reranked]
        H -->|cited prompt| I[Gemini 3.1 Flash-Lite]
        I --> J[Answer + citations]
    end
```

Served over HTTP via a `cpp-httplib` service (`GET /health`, `POST /ingest`, `POST /query`), containerized with the rest of the stack — see [Running](#running).

**Embeddings & reranking run locally** via `llama.cpp`, two separate `llama-server` instances (embedding model with CLS pooling, reranker with rank pooling) — zero API cost, zero network dependency for retrieval. **Final generation** calls a hosted LLM (Gemini), since the point of the project is the systems layer, not reimplementing a language model.

## Stack

- **C++17/20**, CMake, vcpkg (local dev) / apt (container build)
- **cpp-httplib** — service layer (`/health`, `/ingest`, `/query`)
- **PostgreSQL + pgvector** via `libpqxx` — vector store, `<->`/`<=>` search, full-text/BM25
- **llama.cpp** — local embedding (`bge-small-en-v1.5`, Q8_0) and reranking (`bge-reranker-v2-m3`, Q8_0) inference
- **libcurl + nlohmann/json** — HTTP calls to `llama-server` and the hosted LLM
- **Gemini 3.1 Flash-Lite** — final answer generation (hosted, free tier)
- **Docker + Docker Compose** — four-container deployment (service, Postgres, two model servers)
- **Eval harness** — pure C++, no external test framework

## Why bi-encoder + cross-encoder, not just one

The embedding model (bi-encoder) encodes the query and every chunk *separately* into fixed vectors, compared afterward with a cheap distance function. This is fast enough to search the whole corpus, but the model never actually sees the query and a chunk together — it's guessing at relevance from two independent summaries.

The reranker (cross-encoder) feeds the query and a candidate chunk into the model *jointly*, so it can directly attend across both — far more accurate at judging true relevance. It's too slow to run against the whole corpus, which is exactly why it only runs on the ~20 candidates hybrid search has already narrowed things down to, not all ~520 chunks.

## Key engineering decisions

A few choices worth being able to defend, since they were deliberate trade-offs rather than defaults:

- **`pdftotext` over a layout-aware ML extractor (e.g. Docling).** Docling would produce cleaner structure, but at the cost of a PyTorch dependency and multi-minute cold starts for a part of the pipeline that isn't this project's differentiator. Extraction imperfections (e.g. two-column PDF layouts interleaving text) are handled downstream by structure-aware chunking rather than chased at the source.
- **Default `pdftotext` mode over `-layout`.** `-layout` preserves visual position but silently merges unrelated side-by-side columns onto one line — worse for a text pipeline than the reading-order heuristic default mode uses.
- **Word-count-based chunking, with a defensive token-length fallback.** Chunk size is tuned in words, but the embedding model's real limit is tokens (~512, and it was trained at that length — pushing the server past it degrades quality, so it isn't just raised as a config knob). Chunking targets stay conservative, and any chunk that still slips past the limit is truncated defensively rather than failing the whole ingestion run.
- **RRF over a single retrieval method.** Dense embeddings miss exact-term queries (e.g. "lease" in GFS got buried under topically-similar-but-irrelevant content); BM25 misses semantic paraphrases. Reciprocal Rank Fusion combines both without requiring their scores to share a scale.
- **MRR added alongside recall@k**, specifically because recall@3 saturated at 100% and could no longer demonstrate reranking's actual value — ranking the correct answer earlier, not just present somewhere in the top k.
- **`apt` over `vcpkg` inside the Docker build.** vcpkg's value is cross-platform reproducibility during local development; inside a Linux-only container, it would rebuild every dependency (including OpenSSL-linked `curl`) from source on every image build. Ubuntu's dev packages (`libpqxx-dev`, `libcurl4-openssl-dev`, `nlohmann-json3-dev`) are faster and simpler for a container that only ever targets one platform.
- **Multi-stage Docker build.** The build stage carries the full compiler toolchain and dev headers; the final runtime image starts fresh and copies across only the compiled binary and genuine runtime dependencies (`pdftotext`, `libcurl4`). The compiler never ships in what's actually deployed.
- **Connection details configurable via environment variables, not hardcoded.** Local development had everything on `localhost`; inside Docker Compose, sibling containers are reached by service name, not `localhost`. `DATABASE_URL`, `EMBED_SERVER_URL`, and `RERANK_SERVER_URL` default to local values for native dev and are overridden in the container environment — standard twelve-factor config, not a Docker-specific hack.
- **Two real cross-platform bugs found by testing the Docker build in isolation before full orchestration**, rather than debugging blind inside a multi-container startup: `_popen`/`_pclose` are MSVC-only (fixed with a `#ifdef _WIN32` branch to the POSIX names on Linux), and a hardcoded backslash path separator in a shelled-out command silently produced empty `pdftotext` output on Linux (backslash isn't a path separator there) — fixed by using a forward slash, which both platforms accept.

## Status

- [x] Week 1: local embedding inference, Postgres + pgvector, real corpus ingestion, full query→answer loop
- [x] Week 2 Days 1–2: eval harness (recall@k, LLM-judged faithfulness)
- [x] Week 2 Days 3–4: hybrid search (BM25 + RRF), measured improvement
- [x] Week 2 Day 5: cross-encoder reranking, measured improvement
- [x] `cpp-httplib` service layer (`/health`, `/ingest`, `/query`)
- [x] Multi-stage Docker build + Docker Compose deployment (4 containers, verified end-to-end)
- [ ] Public cloud deployment (Fly/Railway)

## Running

### Via Docker (the deployed service)

```powershell
# GEMINI_API_KEY must be set in your host environment first
docker-compose up
```

Brings up four containers — Postgres, two `llama-server` instances (embedding + reranking), and the C++ service — with health-check-gated startup ordering. Postgres initializes its schema automatically from `docker/init.sql` on first run.

```powershell
# Ingest each document (Postgres starts empty)
curl -s -X POST http://localhost:8090/ingest -H "Content-Type: application/json" -d '{"source": "raft"}'

# Ask a question
curl -s -X POST http://localhost:8090/query -H "Content-Type: application/json" -d '{"question": "What is a lease in GFS and what is its purpose?"}'
```

### Native (local development / eval harness)

The CLI tools (`ingest.exe`, `embed.exe`, `eval.exe`, `rag_cpp.exe`) run directly against a local Postgres and local `llama-server` instances — used for development and for running the eval harness, which isn't exposed as a service endpoint.

```powershell
# 1. Start both local model servers (separate terminals)
.\serve-embed.ps1      # embedding model, :8080
.\serve-rerank.ps1     # reranker model, :8081

# 2. Start Postgres
docker start rag-postgres

# 3. Ingest the corpus (chunks + BM25 index; embeddings backfilled separately)
.\build\Release\ingest.exe
.\build\Release\embed.exe

# 4. Ask a question interactively
.\build\Release\rag_cpp.exe

# 5. Run the eval harness
.\build\Release\eval.exe
```

Requires a `GEMINI_API_KEY` environment variable for the generation and faithfulness-judging steps.