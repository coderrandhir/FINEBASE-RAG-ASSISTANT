# Assignment Compliance

## Requirements mapping
- **Documents and preprocessing:** six PDF files are loaded with `pdfplumber`; text is cleaned and converted to section-aware chunks.
- **Chunking:** approximately 1,400-character chunks preserve sections and overlap two lines. FAQ and section boundaries are respected.
- **Embeddings:** Gemini embeddings are generated and cached as NumPy `.npy` files.
- **Vector/retrieval:** NumPy cosine search is combined with BM25 using reciprocal rank fusion.
- **Generation:** Gemini receives only retrieved context and is instructed to cite every claim and abstain when unsupported.
- **Grounding:** source metadata is created from chunk metadata; citation numbers are mapped to sources; answer numbers are checked against cited text.
- **Conversation:** browser history is sent to the API for follow-up rewriting.
- **Interface:** FastAPI serves the web UI and Swagger API documentation.
- **Evaluation:** `eval/questions.json` provides 24 answerable and 4 unanswerable questions. The script reports retrieval, answer, citation, groundedness, and abstention metrics when configured.
- **Bonus features:** hybrid search, query rewriting, caching, logging, Docker, unit tests, and search-only fallback.

## Technology decisions
- **FastAPI:** lightweight, documented API and easy deployment.
- **pdfplumber:** reliable local PDF text extraction.
- **BM25 + Gemini embeddings:** exact-term and semantic retrieval complement each other.
- **NumPy cache:** appropriate for this small fixed corpus and avoids extra infrastructure overhead.
- **Gemini:** grounded generation with configurable model names and optional API-key-free operation.

## 5-minute video checklist
1. Problem and knowledge base (30 sec)
2. Architecture (45 sec)
3. Cleaning and chunking (45 sec)
4. Embeddings and hybrid retrieval (45 sec)
5. Prompt and hallucination mitigation (45 sec)
6. Evaluation and results (45 sec)
7. Live demo (30 sec)
8. Trade-offs and improvements (15 sec)
