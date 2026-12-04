"""Verify the Day 7 environment. No API key is needed today: the workflow has no model calls."""
import sys

from tools import authorised_officers, data_dir

if __name__ == "__main__":
    print("Python location:", sys.executable)
    import langgraph, pydantic  # noqa: F401  (importing is part of the check)
    print("Package imports worked!")
    print("Authorised officer IDs:", sorted(authorised_officers()))
    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    print("Data folder is writable:", folder)
