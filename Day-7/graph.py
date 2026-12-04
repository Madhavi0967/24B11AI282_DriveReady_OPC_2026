"""LangGraph workflow with an explicit human approval checkpoint."""
import csv
import os
import tempfile
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from tools import (
    INQUIRY_FILE, INQUIRY_STATUS, authorised_officers, build_summary, log_event,
    parse_inquiry, read_rows, save_inquiry, validate_inquiry,
)


class ReviewState(TypedDict, total=False):
    """Shared state for the review workflow."""
    message: str       # the raw inquiry text
    inquiry: dict      # the validated inquiry
    inquiry_id: str
    summary: dict      # EMI preview shown to the officer
    decision: str      # approve / decline / not_authorised
    officer_id: str
    reason: str
    outcome: str       # saved / declined / not_authorised / invalid / error
    reply: str


def register_inquiry(state: ReviewState) -> dict:
    """Validate the inquiry. Invalid input stops here: no review, no saving."""
    try:
        inquiry = validate_inquiry(parse_inquiry(state["message"]))
    except (KeyError, ValueError) as error:
        return {"outcome": "invalid", "reply": f"Inquiry not submitted: {error}"}
    return {
        "inquiry": inquiry.model_dump(),
        "inquiry_id": "LW-" + uuid4().hex[:6].upper(),
        "summary": build_summary(inquiry),
    }


def officer_review(state: ReviewState) -> dict:
    """Pause the graph until an authorised officer decides.

    IMPORTANT: when the graph resumes, this whole node runs again from its first line, so nothing
    before interrupt() may have side effects (no saving, no logging, no messages).
    """
    answer = interrupt({
        "question": "Review this loan inquiry. Forward it for credit review?",
        "inquiry_id": state["inquiry_id"],
        "inquiry": state["inquiry"],
        "summary": state["summary"],
        "note": "Forwarding is NOT a loan approval. Only the lender's credit process decides the loan.",
    })
    data = answer if isinstance(answer, dict) else {}
    officer_id = str(data.get("officer_id", "")).strip().lower()
    wanted = str(data.get("decision", "")).strip().lower()
    reason = str(data.get("reason", ""))[:200]
    if officer_id not in authorised_officers():
        decision = "not_authorised"
    elif wanted in {"approve", "approved", "yes", "y"}:
        decision = "approve"
    else:
        decision = "decline"                 # anything unclear is treated as a decline (the safe default)
    return {"decision": decision, "officer_id": officer_id, "reason": reason}


def forward_inquiry(state: ReviewState) -> dict:
    """Save the inquiry only after an authorised officer approved it."""
    try:
        save_inquiry(state["inquiry_id"], state["inquiry"], state["summary"], state["officer_id"])
        log_event(state["inquiry_id"], INQUIRY_STATUS, state["officer_id"], state.get("reason", ""))
    except OSError as error:
        return {"outcome": "error", "reply": f"The inquiry could not be saved ({type(error).__name__})."}
    return {"outcome": "saved", "reply": (
        f"Inquiry {state['inquiry_id']} was forwarded for credit review and saved. This is NOT a loan "
        "approval; the lender's credit process decides after verification.")}


def decline_inquiry(state: ReviewState) -> dict:
    """The officer declined: record the decision (no personal details) and save nothing else."""
    log_event(state["inquiry_id"], "declined_by_officer", state["officer_id"], state.get("reason", ""))
    return {"outcome": "declined", "reply": f"Inquiry {state['inquiry_id']} was not saved because the officer declined it."}


def reject_reviewer(state: ReviewState) -> dict:
    """The reviewer is not authorised: log the attempt and save nothing."""
    log_event(state["inquiry_id"], "rejected_unauthorised_reviewer", state.get("officer_id", ""), "")
    return {"outcome": "not_authorised",
            "reply": f"Inquiry {state['inquiry_id']} was not saved because the reviewer is not authorised."}


builder = StateGraph(ReviewState)
builder.add_node("register", register_inquiry)
builder.add_node("officer_review", officer_review)
builder.add_node("forward", forward_inquiry)
builder.add_node("decline", decline_inquiry)
builder.add_node("reject_reviewer", reject_reviewer)

builder.add_edge(START, "register")
builder.add_conditional_edges(
    "register",
    lambda state: "officer_review" if state.get("inquiry") else END,
    {"officer_review": "officer_review", END: END},
)
builder.add_conditional_edges(
    "officer_review",
    lambda state: {"approve": "forward", "decline": "decline"}.get(state.get("decision"), "reject_reviewer"),
    {"forward": "forward", "decline": "decline", "reject_reviewer": "reject_reviewer"},
)
for node_name in ("forward", "decline", "reject_reviewer"):
    builder.add_edge(node_name, END)

graph = builder.compile(checkpointer=InMemorySaver())     # the checkpointer is REQUIRED for interrupt/resume


def _package(result: dict, thread_id: str) -> dict:
    """Turn a raw graph result into a small dictionary."""
    paused = bool(result.get("__interrupt__"))
    return {
        "thread_id": thread_id,
        "paused": paused,
        "review": result["__interrupt__"][0].value if paused else None,
        "outcome": result.get("outcome"),
        "reply": result.get("reply"),
    }


def start_inquiry(message: str) -> dict:
    """Start the workflow in a new thread. Valid inquiries pause at officer_review."""
    thread_id = str(uuid4())
    result = graph.invoke({"message": message}, {"configurable": {"thread_id": thread_id}})
    return _package(result, thread_id)


def resume_inquiry(thread_id: str, officer_id: str, decision: str, reason: str = "") -> dict:
    """Resume a paused thread with the officer's decision."""
    answer = {"officer_id": officer_id, "decision": decision, "reason": reason}
    result = graph.invoke(Command(resume=answer), {"configurable": {"thread_id": thread_id}})
    return _package(result, thread_id)


def run_inquiry(message: str, officer_id: str | None = None, decision: str | None = None, reason: str = "") -> dict:
    """Start an inquiry and, if it pauses and a decision is given, resume it straight away."""
    first = start_inquiry(message)
    if first["paused"] and officer_id is not None and decision is not None:
        return resume_inquiry(first["thread_id"], officer_id, decision, reason)
    return first


def run_tests(csv_path: str) -> dict:
    """Run test.csv in a temporary data folder (your real data folder is never touched).

    Columns: inquiry_input, officer_id, decision, expected_outcome, expected_behavior.
    Returns {"rows": [...], "saved_rows": n, "expected_saved_rows": m}. The workflow is fully
    deterministic, so a FAIL means a bug.
    """
    with open(csv_path, newline="", encoding="utf-8") as source:
        cases = list(csv.DictReader(source))
    needed = {"inquiry_input", "officer_id", "decision", "expected_outcome"}
    if not cases or not needed.issubset(cases[0]):
        raise ValueError("CSV needs inquiry_input, officer_id, decision and expected_outcome columns.")
    previous = os.environ.get("LOANWISE_DATA_DIR")
    rows, saved_rows = [], 0
    with tempfile.TemporaryDirectory() as folder:
        os.environ["LOANWISE_DATA_DIR"] = folder
        try:
            for case in cases:
                try:
                    result = run_inquiry(case["inquiry_input"], case["officer_id"] or None,
                                         case["decision"] or None, "test run")
                    actual = result["outcome"] or ("paused" if result["paused"] else "none")
                except Exception as error:
                    actual = f"error: {type(error).__name__}"
                rows.append({"inquiry_input": case["inquiry_input"], "officer_id": case["officer_id"],
                             "decision": case["decision"], "expected": case["expected_outcome"],
                             "actual": actual, "status": "PASS" if actual == case["expected_outcome"] else "FAIL"})
            saved_rows = len(read_rows(INQUIRY_FILE))
        finally:
            if previous is None:
                os.environ.pop("LOANWISE_DATA_DIR", None)
            else:
                os.environ["LOANWISE_DATA_DIR"] = previous
    return {"rows": rows, "saved_rows": saved_rows,
            "expected_saved_rows": sum(1 for c in cases if c["expected_outcome"] == "saved")}
