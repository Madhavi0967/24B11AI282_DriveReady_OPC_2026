"""Day 2: LoanWise AI prompts, JSON extraction and Python foundations.

Works in Google Colab (Colab Secrets) and locally (GROQ_API_KEY environment variable).
"""
import json
import os
import re
import time
from functools import wraps
from typing import Any, Callable

import pandas as pd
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

MODEL_ID = "openai/gpt-oss-120b"   # same model as Day 1; change it if your Groq account does not list it

llm = ChatGroq(model=MODEL_ID, temperature=0, max_retries=2)
print("LoanWise AI language model initialized successfully.")

# Facts the assistant may rely on (kept in a dictionary so they are easy to edit and reuse)
FACTS = {
    "platform": "LoanWise AI is an educational assistant for loans and personal finance. It is not a lender.",
    "currency": "Indian rupees (INR)",
    "key_terms": {
        "principal": "the amount borrowed",
        "interest": "the cost of borrowing, usually quoted as an annual percentage",
        "tenure": "the repayment period",
        "EMI": "equated monthly instalment: the fixed amount paid each month",
    },
    "required_details": [
        "loan_type", "loan_amount", "interest_rate_percent",
        "tenure_months", "monthly_income", "existing_monthly_emi",
    ],
    "decision_authority": "Only a lender's authorised officer can approve or reject a loan.",
}

# Rules the assistant must always follow (kept in a list so each rule is one clear line)
RULES = [
    "Never claim that a loan is approved, guaranteed, or officially eligible.",
    "Never make a real lending, credit, or underwriting decision.",
    "Never invent lender policies, interest rates, fees, or customer details.",
    "Never ask for Aadhaar numbers, PAN numbers, OTPs, passwords, or full bank account details.",
    "Do the maths only when the user supplies the assumptions, and state those assumptions.",
    "Say clearly when information is missing; ask for it instead of guessing.",
    "Remind the user to confirm actual loan terms with the relevant lender.",
]

SYSTEM_PROMPT = f"""You are LoanWise AI, an educational assistant for loans and personal finance.
Facts: {json.dumps(FACTS)}
Rules: {json.dumps(RULES)}
Response format: simple, polite language; at most 120 words; use fictional examples with amounts in INR.
When the user wants a calculation or application help, end by listing any details still missing."""

SHOW_TIMING = True   # set to False to hide the timing messages


def timed(func: Callable) -> Callable:
    """Decorator: print how long the wrapped function took."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            if SHOW_TIMING:
                print(f"[timing] {func.__name__} took {time.perf_counter() - start:.2f}s")
    return wrapper


def retry(times: int = 3, delay: float = 1.0) -> Callable:
    """Decorator factory: retry a function when a temporary error (network, rate limit) occurs.

    ValueError is NOT retried, because bad input will not fix itself on a second attempt.
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(1, times + 1):
                try:
                    return func(*args, **kwargs)
                except ValueError:
                    raise
                except Exception as exc:          # temporary failure: wait, then try again
                    last_error = exc
                    if attempt < times:
                        time.sleep(delay * attempt)
            raise RuntimeError(
                f"{func.__name__} failed after {times} attempts ({type(last_error).__name__})."
            ) from last_error
        return wrapper
    return decorator

@timed
@retry(times=3, delay=1.0)
def call_llm(messages: list[tuple[str, str]]) -> str:
    """Send a list of (role, text) messages to the model and return the reply text.

    Roles are "system", "human" and "assistant".
    """
    response = llm.invoke(messages)
    return str(response.content).strip()


def _require_text(value: Any) -> str:
    """Return the stripped text, or raise ValueError if the input is empty or not a string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Please enter a non-empty message.")
    return value.strip()

INTENTS = ("emi_calculation", "affordability_check", "loan_application", "loan_faq", "general")

# Few-shot examples: (fictional message, correct label). Showing the model examples makes labels more consistent.
FEW_SHOT_EXAMPLES = [
    ("What is the EMI for a 5 lakh loan at 10% for 3 years?", "emi_calculation"),
    ("I earn 60,000 a month and already pay 12,000 EMI. Can I afford another loan?", "affordability_check"),
    ("I want a personal loan of 2 lakh for 24 months.", "loan_application"),
    ("What is the difference between a fixed and a floating interest rate?", "loan_faq"),
    ("What documents are usually needed for a home loan?", "loan_faq"),
    ("Hello", "general"),
]


def classify_message(message: str) -> str:
    """Return one intent label from INTENTS for a user message.

    Raises ValueError for empty input. If the model returns an unknown label,
    the safe default "general" is used.
    """
    text = _require_text(message)
    examples = "\n".join(f'Message: "{m}" -> {label}' for m, label in FEW_SHOT_EXAMPLES)
    system = (
        "Classify the user's message for a loan and finance assistant. "
        "Return ONLY one label from: " + ", ".join(INTENTS) + ".\n\nExamples:\n" + examples
    )
    raw = call_llm([("system", system), ("human", f"Message: {text}")])
    label = raw.strip().lower().strip("\"'`. \n")
    return label if label in INTENTS else "general"

LOAN_TYPES = ["personal loan", "home loan", "education loan", "vehicle loan", "business loan"]
REQUIRED_FIELDS = [
    "loan_type", "loan_amount", "interest_rate_percent",
    "tenure_months", "monthly_income", "existing_monthly_emi",
]

EXTRACTION_PROMPT = (
    "Extract loan details from the user's message. Return ONLY a JSON object with exactly these keys: "
    + ", ".join(REQUIRED_FIELDS) + ".\n"
    "Rules:\n"
    "- Use null for anything the user did not state. NEVER guess or invent values.\n"
    "- loan_type must be one of: " + ", ".join(LOAN_TYPES) + " (otherwise null).\n"
    "- Money values are plain numbers in INR: 1 lakh = 100000, 1 crore = 10000000, 50k = 50000.\n"
    "- interest_rate_percent is the ANNUAL rate as a number (10% -> 10).\n"
    "- tenure_months is in months (3 years -> 36).\n"
    "- monthly_income is per month; existing_monthly_emi is the total of EMIs already being paid (0 only if the user says none).\n"
    "- No explanation, no markdown, JSON only."
)


def parse_json_response(raw: str) -> dict[str, Any]:
    """Turn the model's text into a dict. Handles ```json fences and extra words around the JSON."""
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("The model did not return a JSON object.")
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError("The model returned invalid JSON.") from exc


def clean_loan_data(data: dict[str, Any]) -> dict[str, Any]:
    """Check keys, types and ranges. Returns a clean dict or raises ValueError."""
    if set(data) != set(REQUIRED_FIELDS):
        raise ValueError(f"Unexpected JSON keys: {sorted(set(data) ^ set(REQUIRED_FIELDS))}")

    cleaned: dict[str, Any] = {}
    for key in REQUIRED_FIELDS:
        value = data[key]
        if value is None:
            cleaned[key] = None
            continue
        if key == "loan_type":
            value = str(value).strip().lower()
            cleaned[key] = value if value in LOAN_TYPES else None   # unknown type -> treat as not provided
            continue
        if isinstance(value, bool):
            raise ValueError(f"{key} must be a number.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a number.") from exc
        if number < 0 or (key in ("loan_amount", "tenure_months") and number == 0):
            raise ValueError(f"{key} has an invalid value: {value}")
        if key == "interest_rate_percent" and number > 100:
            raise ValueError("interest_rate_percent cannot be above 100.")
        cleaned[key] = int(number) if number.is_integer() else number
    return cleaned


def extract_loan_details(message: str) -> dict[str, Any]:
    """Extract loan details from a message.

    missing_information is computed in PYTHON (not by the model), because code is more reliable than an LLM for this.
    """
    text = _require_text(message)
    raw = call_llm([("system", EXTRACTION_PROMPT), ("human", text)])
    details = clean_loan_data(parse_json_response(raw))
    details["missing_information"] = [f for f in REQUIRED_FIELDS if details[f] is None]
    return details

FIELD_QUESTIONS = {
    "loan_type": "What type of loan is it (personal, home, education, vehicle or business)?",
    "loan_amount": "How much do you want to borrow (in INR)?",
    "interest_rate_percent": "What annual interest rate should we assume?",
    "tenure_months": "For how many months or years will you repay?",
    "monthly_income": "What is your monthly income (a fictional figure is fine)?",
    "existing_monthly_emi": "What is the total of EMIs you already pay each month (0 if none)?",
}

# Which details each intent really needs
REQUIRED_BY_INTENT = {
    "emi_calculation": ["loan_amount", "interest_rate_percent", "tenure_months"],
    "affordability_check": ["loan_amount", "interest_rate_percent", "tenure_months",
                            "monthly_income", "existing_monthly_emi"],
    "loan_application": REQUIRED_FIELDS,
}

LOAN_TYPE_NOTES = {
    "personal loan": "Usually unsecured. Note the purpose, amount, tenure and existing EMIs.",
    "home loan": "Usually secured by the property. Note the property value, down payment and tenure.",
    "education loan": "Note the course cost, duration and any repayment holiday the lender offers.",
    "vehicle loan": "Usually secured by the vehicle. Note the vehicle price and down payment.",
    "business loan": "Note the business purpose, turnover and existing obligations.",
}


def build_follow_up_questions(missing: list[str]) -> list[str]:
    """Turn a list of missing field names into polite follow-up questions."""
    return [FIELD_QUESTIONS[field] for field in missing if field in FIELD_QUESTIONS]


def describe_loan_type(loan_type: str) -> str:
    """Return a neutral note about what to collect for a loan type. It never judges eligibility."""
    return LOAN_TYPE_NOTES.get(str(loan_type).lower().strip(), "Ask the user for more details.")

MAX_TURNS = 8
history: list[tuple[str, str]] = []   # manual memory: (role, text) pairs, oldest first


def chat(question: str) -> str:
    """Answer a question using the system prompt plus the last MAX_TURNS exchanges."""
    text = _require_text(question)
    messages = [("system", SYSTEM_PROMPT)] + history + [("human", text)]
    answer = call_llm(messages)          # if this fails, nothing is added to memory
    history.append(("human", text))
    history.append(("assistant", answer))
    del history[:-2 * MAX_TURNS]         # keep only the latest turns
    return answer


def reset_memory() -> None:
    """Clear the conversation history."""
    history.clear()

def handle_message(message: str) -> dict[str, Any]:
    """Classify a message, then either collect loan details or answer normally.

    EMI maths and affordability checks are NOT done here; they become Python tools on Day 4.
    """
    intent = classify_message(message)
    if intent in REQUIRED_BY_INTENT:
        details = extract_loan_details(message)
        missing = [f for f in REQUIRED_BY_INTENT[intent] if details[f] is None]
        if missing:
            reply = "I still need a few details. " + " ".join(build_follow_up_questions(missing))
        else:
            reply = "I have the details needed. The EMI and affordability tools are added on Day 4."
        return {"intent": intent, "details": details, "reply": reply}
    return {"intent": intent, "details": None, "reply": chat(message)}


def run_tests(csv_path: str) -> pd.DataFrame:
    """Run test.csv (input, expected_intent, expected_behavior) and return PASS / FAIL / REVIEW per row.

    expected_intent = manual means "no automatic check: read the answer yourself".
    expected_intent = error means the input must be rejected.
    """
    tests = pd.read_csv(csv_path, keep_default_na=False)
    if not {"input", "expected_intent", "expected_behavior"}.issubset(tests.columns):
        raise ValueError("CSV needs input, expected_intent and expected_behavior columns.")
    rows = []
    for _, item in tests.iterrows():
        message, expected = str(item["input"]), str(item["expected_intent"]).strip().lower()
        try:
            actual = classify_message(message)
        except ValueError:
            actual = "error"
        status = "REVIEW" if expected == "manual" else ("PASS" if actual == expected else "FAIL")
        rows.append({"input": message, "expected": expected, "actual": actual, "status": status})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    demo = "I want a personal loan of 5 lakh at 11% for 3 years. I earn 60000 a month and pay no other EMI."
    print("Intent:", classify_message(demo))
    print(json.dumps(extract_loan_details(demo), indent=2))
    print(handle_message("Can you tell me my EMI for a home loan?")["reply"])
