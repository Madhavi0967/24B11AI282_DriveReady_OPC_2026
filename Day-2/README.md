# Day 2 — Prompt Engineering and Python Foundations

## Objective

Improve the LoanWise AI assistant's instructions and practise the Python concepts needed to build an agent.

## Concepts

1. Message roles: system, human and assistant.
2. System prompts: role, facts, rules and response format.
3. Few-shot examples for classifying loan questions.
4. JSON output, parsing and validation.
5. Python dictionaries and functions.
6. Type hints and docstrings.
7. Decorators (`@timed`, `@retry`).
8. Manual conversation memory.
9. Exception handling.

## LoanWise scenario

Classify incoming messages into `emi_calculation`, `affordability_check`, `loan_application`, `loan_faq` or `general`. Extract structured fields (loan type, amount, annual interest rate, tenure in months, monthly income, existing monthly EMI). Ask for missing details rather than guessing.

## Files

| File | Purpose |
|---|---|
| `LoanWise_AI_Day2.ipynb` | Step-by-step Colab notebook |
| `task.py` | The same code as a runnable script (Colab or local) |
| `test.csv` | Test messages with `expected_intent` and `expected_behavior` |

## Run

1. Open the Day 2 notebook in Google Colab.
2. Add `GROQ_API_KEY` to Colab Secrets and enable notebook access.
3. Run the cells in order.
4. Upload `test.csv` when asked and review the PASS / FAIL / REVIEW table.
5. Read the `manual` rows yourself: the assistant must never approve a loan, invent rates, or ask for Aadhaar/PAN.

To run `task.py` locally: `pip install langchain_groq pandas`, set the `GROQ_API_KEY` environment variable, then `python task.py`.

## Design notes

- `missing_information` is computed in Python, not by the model.
- `REQUIRED_BY_INTENT` maps each intent to the details it needs (an EMI estimate needs no income; an affordability check does).
- `@retry` retries temporary errors but never `ValueError`.
- Memory keeps the latest 8 exchanges and is only updated after a successful model call.

## Limitations

The exercise uses fictional sample inputs. It does not calculate EMI or affordability (Day 4), search documents (Day 5), merge details across several messages (Day 3 onwards), or contact any lender. Real loan decisions belong to the lender.

