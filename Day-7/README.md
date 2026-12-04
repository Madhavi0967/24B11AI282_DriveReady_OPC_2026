# Day 7 — Human Hand-off and Approval

## Objective

Add a human approval point to the LoanWise workflow so that a loan inquiry is never saved automatically.

## Workflow

1. Receive a loan inquiry (`applicant name, loan type, loan amount, annual interest rate, tenure in months, monthly income, existing monthly EMI`).
2. Validate it with Pydantic and calculate an EMI preview in Python.
3. **Pause** the workflow for an authorised officer (`interrupt`).
4. Continue only after the officer's decision (`Command(resume=...)`).
5. Approved: save the inquiry and log the decision. Declined or not authorised: log the decision and save nothing else. Invalid or incomplete: stop before the review.

```
START → register ──(invalid)──► END
           │
           ▼
      officer_review  (pauses here)
        │      │      │
     approve decline not authorised
        ▼      ▼      ▼
    forward  decline  reject_reviewer → END
```

## Concepts

- Human-in-the-loop workflows.
- Interrupt and resume, checkpointing and thread IDs.
- Why code before `interrupt()` must not have side effects (the node re-runs on resume).
- Approval, decline and unauthorised-reviewer paths with a safe default.
- Audit logging without personal details.
- Local development with Python and VS Code.

## Files

| File | Purpose |
|---|---|
| `LoanWise_AI_Day7.ipynb` | Step-by-step Colab notebook (same code as the project files) |
| `tools.py` | Maths, Pydantic validation, CSV storage and the audit log |
| `graph.py` | The LangGraph workflow, resume helpers and `run_tests` |
| `app.py` | Terminal app: start an inquiry, act as the officer, resume |
| `task.py` | Daily entry point (`python task.py`) |
| `check_setup.py` | Checks the environment (no API key needed today) |
| `test.csv` | Test cases with the expected outcome |
| `requirements.txt` | `langgraph` and `pydantic` |
| `.gitignore` | Keeps `data/`, `.env` and caches out of GitHub |

## Run locally

```
pip install -r requirements.txt
python check_setup.py
python task.py
```

Example inquiry: `Asha, personal loan, 200000, 12, 24, 50000, 0`. Officer IDs that work by default: `officer01`, `officer02` (change them with the `LOANWISE_OFFICERS` environment variable).

## Test

Try an approved request, a declined request, an unauthorised reviewer, an unclear decision and invalid or incomplete input. Confirm that only the approved inquiry creates a record in `data/inquiries.csv`, and that every decision appears in `data/audit_log.csv`. `test.csv` automates this and runs in a temporary folder. The workflow has no model calls, so every row must PASS.

## Safety

- The AI does not approve or reject loans. Forwarding an inquiry is not a loan approval.
- Approval must come from an authorised person. A typed officer ID is **not** real authentication; a real system needs a proper login.
- Unclear decisions count as declines.
- The audit log holds no personal or financial details, and text that starts with `=`, `+`, `-` or `@` is neutralised in CSV files.
- Use fictional data only. Do not enter real Aadhaar, PAN, OTP, password, phone or bank-account details.

## Limitations

The in-memory checkpoint is lost when the program stops, so a paused inquiry cannot be resumed after a restart. Local CSV files are a prototype store; Google Sheets and notifications come on Day 9.
