"""Command-line interface for the LoanWise AI Day 8 supervisor workflow."""
import logging
from uuid import uuid4
from langgraph.errors import GraphRecursionError
from team import graph, build_final_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    filename="loanwise_day8.log"
)

def main():
    print("LoanWise AI — Day 8 Master Agent")
    print("Type 'quit' to exit.")
    print("Example: I need a personal loan of 500000, monthly income 60000, "
          "expenses 20000, existing EMI 5000, interest rate 12%, tenure 36 months.")
    while True:
        message = input("\nYou: ").strip()
        if message.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if not message:
            continue

        config = {
            "configurable": {"thread_id": str(uuid4())},
            "recursion_limit": 12
        }
        try:
            result = graph.invoke(
                {"message": message, "completed_agents": []},
                config
            )
            print("\nLoanWise AI:")
            print(build_final_report(result))
        except GraphRecursionError:
            print("Workflow stopped safely after reaching its step limit.")
        except Exception as error:
            logging.exception("LoanWise Day 8 workflow failed")
            print(f"Could not process the request: {type(error).__name__}: {error}")

if __name__ == "__main__":
    main()
