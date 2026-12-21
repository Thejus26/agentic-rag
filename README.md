# 04. Agentic RAG over your own documents

**Level:** Intermediate

## Goal
Build retrieval over PDFs or notes, but let the agent decide when to search, rewrite its queries, and check whether the results actually answered the question.

## You'll learn
The difference between basic RAG and agentic retrieval.

## Notes: what failed / what I learned
- (fill in as you build)

## Known limits
- **Vector store memory:** `open_store` loads the whole index into memory for brute-force cosine similarity (`M @ q`). Vectors are stored as `float32`, scored in `float64`, and scores are rounded to 12 decimals so ties fall back to chunk-ID order.

