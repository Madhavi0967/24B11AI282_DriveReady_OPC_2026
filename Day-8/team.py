"""LangGraph supervisor workflow for the LoanWise AI specialist agents."""
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from tools import get_llm
from agents import (
    intake_agent, emi_agent, risk_agent, document_agent, insights_agent
)

class LoanWiseState(TypedDict, total=False):
    message: str
    intent: str
    application: dict
    missing_fields: list[str]
    validation_errors: list[str]
    emi_result: dict | None
    risk_result: dict | None
    document_result: dict
    insights: str
    reply: str
    next: str
    completed_agents: list[str]
    final_report: str

class SupervisorDecision(BaseModel):
    next: Literal["intake", "emi", "risk", "document", "insights", "FINISH"] = Field(
        description="The next specialist agent to run"
    )
    reason: str = Field(description="Short explanation for routing")

SUPERVISOR_PROMPT = """
You are the LoanWise AI master supervisor. Choose one next worker:
- intake: user submits loan application details or asks to check missing details.
- emi: user asks for EMI or repayment calculation.
- risk: user asks about affordability, repayment capacity or financial risk.
- document: user asks about document checking or verification.
- insights: user asks for a plain-language explanation of their supplied loan figures.
- FINISH: request is general and does not need a specialist, or all requested work is complete.

Do not claim a loan is approved. Do not route to a worker whose required data is unavailable
without allowing that worker to explain what is missing. One request can require multiple
workers. Use the current completed_agents list to avoid repeating workers.
"""

def _supervisor_llm():
    return get_llm().with_structured_output(SupervisorDecision)

def supervisor(state: LoanWiseState) -> dict:
    """Choose the next specialist, using simple keyword routing as a safe fallback."""
    message = state.get("message", "")
    done = state.get("completed_agents", [])
    if state.get("final_report"):
        return {"next": "FINISH"}

    try:
        decision = _supervisor_llm().invoke([
            ("system", SUPERVISOR_PROMPT),
            ("human", f"User request: {message}\nCompleted agents: {done}")
        ])
        candidate = decision.next
    except Exception:
        text = message.lower()
        if any(word in text for word in ["document", "pan", "aadhaar", "statement", "upload"]):
            candidate = "document"
        elif any(word in text for word in ["emi", "monthly payment", "repayment"]):
            candidate = "emi"
        elif any(word in text for word in ["afford", "risk", "salary", "income", "expenses"]):
            candidate = "risk"
        elif any(word in text for word in ["loan", "apply", "application"]):
            candidate = "intake"
        else:
            candidate = "insights"

    if candidate in done:
        candidate = "FINISH"
    return {"next": candidate}

def route(state: LoanWiseState) -> str:
    return state.get("next", "FINISH")

def _run_worker(worker_name, worker):
    def node(state: LoanWiseState) -> dict:
        update = worker(state)
        completed = list(state.get("completed_agents", []))
        completed.append(worker_name)
        update["completed_agents"] = completed
        return update
    return node

def compile_graph():
    builder = StateGraph(LoanWiseState)
    builder.add_node("supervisor", supervisor)
    builder.add_node("intake", _run_worker("intake", intake_agent))
    builder.add_node("emi", _run_worker("emi", emi_agent))
    builder.add_node("risk", _run_worker("risk", risk_agent))
    builder.add_node("document", _run_worker("document", document_agent))
    builder.add_node("insights", _run_worker("insights", insights_agent))

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route, {
        "intake": "intake", "emi": "emi", "risk": "risk",
        "document": "document", "insights": "insights", "FINISH": END
    })
    for worker in ["intake", "emi", "risk", "document", "insights"]:
        builder.add_edge(worker, "supervisor")

    return builder.compile(checkpointer=InMemorySaver())

graph = compile_graph()

def build_final_report(state: dict) -> str:
    """Format the current workflow state as a readable report."""
    lines = ["# LoanWise AI — Indicative Loan Assessment", ""]
    if state.get("application"):
        lines += ["## Application details", "```json",
                  __import__("json").dumps(state["application"], indent=2),
                  "```", ""]
    if state.get("missing_fields"):
        lines.append("Missing fields: " + ", ".join(state["missing_fields"]))
    if state.get("validation_errors"):
        lines.append("Validation issues: " + "; ".join(state["validation_errors"]))
    if state.get("emi_result"):
        lines += ["", "## EMI calculation", f"- Monthly EMI: ₹{state['emi_result']['monthly_emi']:,.2f}",
                  f"- Total repayment: ₹{state['emi_result']['total_repayment']:,.2f}",
                  f"- Total interest: ₹{state['emi_result']['total_interest']:,.2f}"]
    if state.get("risk_result"):
        risk = state["risk_result"]
        lines += ["", "## Affordability observations",
                  f"- Estimated balance after proposed EMI: ₹{risk['estimated_balance_after_new_emi']:,.2f}",
                  f"- EMI-to-income ratio: {risk['emi_to_income_percent']}%"]
        lines += [f"- Risk flag: {flag}" for flag in risk["risk_flags"]]
    if state.get("document_result"):
        lines += ["", "## Document review", state["document_result"]["message"]]
    if state.get("insights"):
        lines += ["", "## Financial insights", state["insights"]]
    lines += ["", "> Educational estimate only. Not a loan approval, credit decision, or regulated financial advice. Human review is required."]
    return "\n".join(lines)
