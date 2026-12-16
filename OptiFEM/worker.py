"""Run one cancellable Studio job using a JSON message stream."""

import json
import sys
from .builder import calculate


def emit(*, stage):
    """Report a stage before its numerical work begins."""
    print(json.dumps({"stage": stage}), flush=True)


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin.buffer)
        if request["action"] not in ("mesh", "solve"):
            raise ValueError("Unknown study operation.")
        result = calculate(project=request["project"], solve=request["action"] == "solve", progress=emit)
        print(json.dumps({"result": result}, allow_nan=False, separators=(",", ":")), flush=True)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, ArithmeticError, RecursionError) as error:
        print(json.dumps({"error": str(error)}), flush=True)
