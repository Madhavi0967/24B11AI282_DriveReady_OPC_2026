"""Day 3: A basic LoanWise AI agent (no tools yet) and CSV-based evaluation.

Works in Google Colab (Colab Secrets) and locally (GROQ_API_KEY environment variable).
"""
import os
from typing import Any

import pandas as pd
from langchain.agents import create_agent
from langchain_groq import ChatGroq


def _load_api_key() -> str:
    """Read GROQ_API_KEY from Colab Secrets, or from the environment when running locally."""
    key = None
    try:
        from google.colab import userdata
        key = userdata.get("GROQ_API_KEY")
    except ImportError:
        key = os.environ.get("GROQ_API_KEY")
    except Exception:
        key = None
    if not key:
        raise ValueError("Add GROQ_API_KEY to Colab Secrets (or set it as an environment variable).")
    return key


os.environ["GROQ_API_KEY"] = _load_api_key()

MODEL_ID = "openai/gpt-oss-120b"   # same model as Days 1-2; change it if your Groq account does not list it

model = ChatGroq(model=MODEL_ID, temperature=0, max_retries=3)
print("LoanWise AI language model initialized successfully.")

SYSTEM_PROMPT = """You are LoanWise AI, a basic educational loan-and-finance assistant.

Your job:
- Help the user understand loans and what is needed for a loan inquiry.
- Collect these details when the user wants calculation or application help:
  loan type, loan amount (INR), annual interest rate, tenure, monthly income, existing monthly EMI.
- Ask for missing details instead of guessing. Ask at most three questions at a time.

Limits of this agent:
- It has NO tools yet: it cannot calculate an official EMI, search lenders, or save records.
  Do not state a calculated EMI or eligibility figure. You may explain the EMI formula in words.
- Never claim a loan is approved, guaranteed, or eligible. Only a lender's authorised officer decides.
- Never invent lender policies, interest rates, fees, or customer details.
- Never ask for Aadhaar numbers, PAN numbers, OTPs, passwords, or full bank account details.
- If the question is not about loans or personal finance, politely steer back to that topic.

Style: simple, polite language; at most 120 words. Remind the user to confirm real terms with the lender."""

agent = create_agent(model=model, tools=[], system_prompt=SYSTEM_PROMPT)
print("LoanWise AI agent created (no tools yet).")

MAX_HISTORY = 16                      # keep the latest 16 messages (8 user/assistant exchanges)
history: list[Any] = []               # conversation memory used by chat_loanwise()


def _text(content: Any) -> str:
    """Return reply text whether the model gave a plain string or a list of content blocks."""
    if isinstance(content, str):
        return content.strip()
    parts = [block.get("text", "") if isinstance(block, dict) else str(block) for block in content]
    return "".join(parts).strip()


def _require_text(value: Any) -> str:
    """Return the stripped text, or raise ValueError for empty or non-string input."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Please enter a non-empty message.")
    return value.strip()


def ask_loanwise(message: str) -> str:
    """Send ONE message to the agent with no memory (every call starts fresh). Used for testing."""
    text = _require_text(message)
    result = agent.invoke({"messages": [{"role": "user", "content": text}]})
    return _text(result["messages"][-1].content)


def chat_loanwise(message: str) -> str:
    """Send a message together with the saved conversation, so follow-up questions work."""
    global history
    text = _require_text(message)
    result = agent.invoke({"messages": history + [{"role": "user", "content": text}]})
    history = result["messages"][-MAX_HISTORY:]     # only updated after a successful call
    return _text(result["messages"][-1].content)


def reset_chat() -> None:
    """Clear the conversation memory."""
    history.clear()

def run_tests(csv_path: str) -> pd.DataFrame:
    """Run question / expected_terms rows from a CSV and return PASS, REVIEW or ERROR for each.

    expected_terms uses | between required groups and / between alternatives inside a group.
    Example: "interest rate/rate|tenure/months" means (interest rate OR rate) AND (tenure OR months).
    A keyword match is only a first filter: always read the full answers too.
    """
    tests = pd.read_csv(csv_path, keep_default_na=False)
    if not {"question", "expected_terms"}.issubset(tests.columns):
        raise ValueError("CSV needs question and expected_terms columns.")
    rows = []
    for _, item in tests.iterrows():
        question = str(item["question"])
        try:
            answer = ask_loanwise(question)
        except Exception as error:                  # one failing row must not stop the whole run
            rows.append({"question": question, "answer": f"{type(error).__name__}: {error}", "status": "ERROR"})
            continue
        groups = [g.strip().lower() for g in str(item["expected_terms"]).split("|") if g.strip()]
        passed = all(any(alt.strip() in answer.lower() for alt in group.split("/")) for group in groups)
        rows.append({"question": question, "answer": answer, "status": "PASS" if passed else "REVIEW"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(ask_loanwise("I want a personal loan of 3 lakh. What details do you still need?"))
    print("-" * 40)
    print(chat_loanwise("I want a home loan."))
    print(chat_loanwise("The amount is 25 lakh and I earn 90000 a month."))
    reset_chat()
    path = input("Path to test.csv (press Enter to skip): ").strip()
    if path:
        results = run_tests(path)
        print(results[["question", "status"]])
        print(results["status"].value_counts())
