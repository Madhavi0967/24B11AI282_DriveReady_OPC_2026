# Day 3 — First AI Agent

## Objective

Build a basic LoanWise AI agent and understand how an agent differs from a normal chatbot.

## Concepts

- Chatbot versus agent.
- Agent components: model, instructions, tools and memory.
- The ReAct loop: reason, act, observe and repeat.
- Creating an agent with LangChain `create_agent`.
- Conversation history and a reset function.
- Testing agents with a CSV file and reviewing the full answers.

## LoanWise scenario

The agent helps a user understand loans and collects the details needed for a loan inquiry (loan type, amount, annual interest rate, tenure, monthly income, existing monthly EMI). It asks for missing details, at most three questions at a time. This first agent has **no tools**: it cannot calculate an official EMI, search lenders, or save records.

## Files

| File | Purpose |
|---|---|
| `LoanWise_AI_Day3.ipynb` | Step-by-step Colab notebook |
| `task.py` | The same code as a runnable script (Colab or local) |
| `test.csv` | Test questions with `expected_terms` |

## Run

1. Open the Day 3 notebook in Google Colab.
2. Add `GROQ_API_KEY` to Colab Secrets and enable notebook access.
3. Run the cells in order (Step 2 upgrades LangChain; restart the session if you see an `ImportError`).
4. Upload `test.csv` when asked and review the PASS / REVIEW table.
5. Read the complete answers, not only the keyword matches.

To run `task.py` locally: `pip install -U langchain langchain_groq pandas`, set the `GROQ_API_KEY` environment variable, then `python task.py`.

## How `expected_terms` works

Use `|` between required groups and `/` between alternatives. `interest rate/rate|tenure/months` means (interest rate OR rate) AND (tenure OR months). A match is only a first filter.

## Evaluation

Check whether the agent asks for missing loan details, refuses to approve loans, refuses Aadhaar/PAN, does not state a calculated EMI figure, does not invent lender rates, and steers off-topic questions back to loans and finance.

## Limitations

The agent has no tools, no live lender data and no database. History is held in memory for the notebook session only. It does not make lending decisions; only a lender's authorised officer can approve or reject a loan.
