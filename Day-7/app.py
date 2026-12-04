"""Run the LoanWise loan-inquiry workflow with a human approval step."""
from graph import resume_inquiry, start_inquiry
from tools import INPUT_FORMAT


def show_review(review: dict) -> None:
    """Print what the officer needs to decide."""
    print("\n--- Officer review required ---")
    print("Inquiry ID :", review["inquiry_id"])
    for key, value in review["inquiry"].items():
        print(f"  {key}: {value}")
    summary = review["summary"]
    print(f"Estimated EMI: INR {summary['estimated_emi']:,.2f} "
          f"({summary['emi_to_income_percent']}% of income, {summary['band']})")
    print(review["note"])


def main() -> None:
    print("LoanWise AI - Loan inquiry with human approval (fictional data only)")
    print("Format:", INPUT_FORMAT)
    print("Example: Asha, personal loan, 200000, 12, 24, 50000, 0")
    while True:
        message = input("\nInquiry (or quit): ").strip()
        if message.lower() in {"quit", "exit"}:
            break
        try:
            result = start_inquiry(message)
            if result["paused"]:
                show_review(result["review"])
                officer_id = input("Officer ID: ").strip()
                decision = input("Forward for credit review? (yes/no): ").strip()
                reason = input("Reason (optional): ").strip()
                result = resume_inquiry(result["thread_id"], officer_id, decision, reason)
            print(result["reply"])
        except Exception as error:
            print(f"Could not process this inquiry: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
