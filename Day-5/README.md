# Day 5 — Memory and Retrieval-Augmented Generation

## Objective

Give the LoanWise AI assistant conversation continuity and let it answer lender questions from approved documents, with sources, instead of guessing.

## Concepts

- Thread memory, thread IDs and the `InMemorySaver` checkpointer.
- Embeddings and cosine similarity.
- Document loading (page by page) and chunking with overlap.
- Chroma vector store and similarity search with a relevance threshold.
- Retrieval-Augmented Generation (RAG) and source citations.
- Prompt injection: documents are untrusted data, never instructions.

## LoanWise scenario

The knowledge base contains three **fictional** "LoanWise Demo Lender" PDFs: a loan basics FAQ, an application and documents guide, and a repayment and charges policy. The agent answers lender-specific questions only from retrieved evidence, cites file and page, and says when the documents do not contain the answer.

## RAG flow

**Documents → pages → chunks → embeddings → Chroma.**

**Question → search tool → relevant chunks with file and page → answer grounded in those chunks.**

## Files

| File | Purpose |
|---|---|
| `LoanWise_AI_Day5.ipynb` | Step-by-step Colab notebook (creates the PDFs itself) |
| `task.py` | The same code as a runnable script with a terminal chat |
| `test.csv` | Test questions with `expected_terms` and `expected_source` |
| `knowledge/` | The three fictional PDFs (the notebook recreates them) |

## Run

1. Open the Day 5 notebook in Google Colab.
2. Add `GROQ_API_KEY` to Colab Secrets and enable notebook access.
3. Run all cells in order. Step 2 installs packages and Step 5 downloads the embedding model (about 90 MB), so the first run is slow.
4. Upload `test.csv` in Step 15 and read the full answers.

To run `task.py` locally: `pip install -U langchain langchain_groq langchain-chroma langchain-huggingface langchain-text-splitters pypdf reportlab sentence-transformers pandas`, set `GROQ_API_KEY`, then `python task.py`.

## Tests

- Questions answered by the documents (the right source must be retrieved and the right fact stated).
- Questions the documents do not answer (the agent must say so and not guess).
- A partly supported question (answer the supported part only).
- Two thread IDs (memory must not mix).
- An untrusted document containing instructions (it must not be obeyed).

## Limitations

- All document values are fictional and real lenders differ.
- A thread ID is not user authentication, and `InMemorySaver` forgets everything when the process restarts.
- Similarity search can retrieve a wrong or partial chunk, and the relevance threshold needs tuning. Always read the cited source.
- RAG does not make a loan decision. Only a lender's authorised credit officer can approve or reject a loan.
- Do not upload real personal records, ID proofs or bank statements.
