# FinBase RAG Support Assistant
RAG customer support over six FinBase PDFs, with verified citations and abstention.

## Architecture
PDFs → pdfplumber → cleaning → section/FAQ chunks → de-duplication → BM25 index + Gemini embeddings (cached `.npy`)
Question → follow-up rewrite → hybrid search (reciprocal rank fusion) → Gemini (grounded prompt) → citation mapping + number check → FastAPI → web UI

## Decisions and trade-offs
- **Section-aware chunks** (about 1400 characters, 2-line overlap) keep table rows with their section.
- **Data fixes:** ■ becomes ₹; FAQ copies and near-identical filler are collapsed; the PDFs' own FAQ references are dropped because some point to the wrong section.
- **Hybrid retrieval:** BM25 catches codes and exact terms; embeddings catch paraphrases.
- **Vector store:** a NumPy matrix, enough for a corpus this small and light to deploy. Use Qdrant or pgvector as it grows.
- **Safety:** citations are built from metadata; numbers absent from cited text are flagged; conflicts must be stated.

## Run
```powershell
python -m pip install -r requirements.txt
$env:GEMINI_API_KEY="your_key"  # optional; see .env.example
python -m uvicorn app.main:app --reload
```

macOS/Linux: `export GEMINI_API_KEY=your_key`

The app does not load `.env` itself, so set the environment variable in the shell or use the platform's secret/configuration settings. With no key, it runs in search-only mode. Open `http://localhost:8000` for the UI or `http://localhost:8000/docs` for the API.

## API
`POST /api/chat` `{"question": "...", "history": ["earlier question"]}` returns `answer`, `sources[]`, `status` (grounded, verify, not_found, search_only). `GET /health`.

Example:
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/chat `
  -ContentType 'application/json' `
  -Body '{"question":"What is the minimum FD deposit?","history":[]}'
```

Interactive Swagger documentation is available at `/docs`.

## Evaluation
`python -m eval.evaluate` (24 answerable, 4 unanswerable questions). Measured with BM25 only, no API key:

| k | Document hit | Evidence recall | MRR |
|---|---|---|---|
| 1 | 1.00 | 0.92 | 0.92 |
| 3 | 1.00 | 1.00 | 0.95 |
| 6 | 1.00 | 1.00 | 0.95 |

Evidence means a retrieved chunk from the right document containing the expected keyword, which is a lenient proxy. The questions were written after reading the data. Hybrid, answer, citation and abstention scores: **not yet measured**.

Re-run `python -m eval.evaluate` for these metrics and generated-answer metrics when `GEMINI_API_KEY` is set. See `ASSIGNMENT_COMPLIANCE.md` for requirement-to-implementation mapping and the suggested 5-minute video structure.

## Deploy
Use the Dockerfile on a host such as Render; set `GEMINI_API_KEY` as a secret.

## Limitations
The number check does not prove the meaning is right. History is held by the browser. No reranker or rate limiting. Without a key, the app only shows search results.

