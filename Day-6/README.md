# Day 6 — Workflows with LangGraph

## Objective

Create a LoanWise AI workflow that routes each message to the right processing path: EMI calculation, affordability check, loan application intake, FAQ from approved documents, or general help.

## Workflow design

```
START → classify ─┬─ emi_calculation ───► emi ────────┐
                  ├─ affordability_check ► affordability ┤
                  ├─ loan_application ──► application ──┼─► END
                  ├─ loan_faq ──────────► faq ──────────┤
                  └─ general ───────────► general ──────┘
```

- **emi / affordability / application:** collect the details, ask for what is missing, then calculate in Python (never by the model).
- **faq:** search the fictional lender documents (RAG from Day 5) and answer only from the evidence.
- **general:** greetings, thanks, approval requests and off-topic messages.

## Concepts

- Fixed workflows versus autonomous agents.
- Planning patterns: ReAct and Plan-and-Execute.
- Shared graph state with `TypedDict`.
- Nodes, edges and conditional routing.
- Structured output with Pydantic (intent and loan details).
- Graph compilation, invocation, streaming and visualisation.
- Per-thread state with a checkpointer, so details collected in earlier messages are remembered.

## Files

| File | Purpose |
|---|---|
| `LoanWise_AI_Day6.ipynb` | Step-by-step Colab notebook |
| `task.py` | The same code as a runnable script with a terminal chat |
| `test.csv` | Test messages with `expected_intent` and `expected_terms` |

## Run

1. Open the Day 6 notebook in Google Colab.
2. Add `GROQ_API_KEY` to Colab Secrets and enable notebook access.
3. Run all cells in order. Step 6 rebuilds the Day 5 document index and Step 5 downloads the embedding model (about 90 MB), so the first run is slow.
4. Use fictional data only.
5. Upload `test.csv` in Step 16 and read the full replies.

To run `task.py` locally: `pip install -U langchain langchain_groq langchain-chroma langchain-huggingface langchain-text-splitters langgraph pypdf reportlab sentence-transformers pandas`, set `GROQ_API_KEY`, then `python task.py`.

## Tests

Send at least one message through every route. Check the selected intent, the node path (with `stream_message`) and the final reply. Compare the generated graph with the intended workflow above. Also test: missing details across several messages, an approval request, an unsupported FAQ question and a message that contains an OTP.

## Safety

- The EMI and affordability numbers always come from Python functions.
- No path approves, rejects or promises a loan. Application replies always say that only a credit officer decides.
- A guardrail refuses messages that look like Aadhaar, PAN, OTP or password data before the graph runs. It is a simple pattern check and not a complete privacy solution.
- The affordability bands are illustrative teaching thresholds, not any lender's policy.
- The documents are fictional, and real lenders differ.

## Limitations

State is held in memory, so it is lost when the notebook restarts, and a thread ID is not user authentication. The classifier can still make mistakes, so read the replies. Saving inquiries and human approval are added on Day 7.
