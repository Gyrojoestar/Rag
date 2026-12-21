# gyrojoestar-rag

Question answering over annual reports of 10 Singapore-listed companies, with
hybrid retrieval, reranking, and cited answers. Runs locally on a 4B model.

![demo](docs/demo.gif)

## How it works

[architecture diagram image]

1. Analyse the question: find which companies it names
2. Retrieve candidate chunks (filtered by company)
3. Cap chunks per company, then rerank with a cross-encoder
4. If the best score is below the threshold, answer "not found"
5. Otherwise answer from the top chunks with numbered citations

Stack: PostgreSQL + pgvector, FastAPI, LangGraph, Ollama (qwen3.5:4b-q4_k_m),
all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L-6-v2, gemini-3.5-flash-lite.

## Quickstart

```bash
# 1. Start the database
docker compose up -d

# 2. Install dependencies
pip install -r requirements.txt

# 3. Ingest PDFs (put them in data/raw_pdfs)
py -m process.vectorise

# 4. Run the API
uvicorn backend.api.main:app --reload

# 5. Run the Frontend
python -m http.server 3000 --directory frontend

```

Needs: Docker, Python 3.12.9, Ollama with `qwen3.5:4b-q4_k_m` pulled.
Copy `.env.example` to `.env` and fill in [variables].

## Results

Eval set: 120 questions (50 single-hop, 25 comparison, 20 multi-hop,
20 unanswerable), split into dev and test. Test numbers below.

| Configuration | Recall@5 | MRR | Latency |
|---|---|---|---|
| Dense only (baseline) | TBD | TBD | TBD |
| + company filter | TBD | TBD | TBD |
| + cross-encoder reranker | TBD | TBD | TBD |
| + hybrid search | TBD | TBD | TBD |

[Two sentences on what helped and what did not.]

## Design decisions

| Decision | Alternative | Evidence |
|---|---|---|
| Fixed pipeline, not an agent router | Tool-calling router | [numbers or reason] |
| 800-character chunks with company prefix | 256-character chunks | [before and after] |
| [next decision] | | |

## Limitations

- [Limitation_1]
- [Limitation_2]
- [Limitation_3]
- [Limitation_4]