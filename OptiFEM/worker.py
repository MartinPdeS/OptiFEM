"""Run one cancellable Studio job using a JSON message stream."""

import json
import sys
from importlib.util import find_spec
from .builder import calculate


def emit(*, stage):
    """Report a stage before its numerical work begins."""
    print(json.dumps({"stage": stage}), flush=True)


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin.buffer)
        if request["action"] not in ("mesh", "solve"):
            raise ValueError("Unknown study operation.")
        result = calculate(
            project=request["project"],
            solve=request["action"] == "solve",
            progress=emit,
        )
        if find_spec("resource") is not None:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["peakBytes"] = peak if sys.platform == "darwin" else peak * 1024
        print(
            json.dumps({"result": result}, allow_nan=False, separators=(",", ":")),
            flush=True,
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        ArithmeticError,
        RecursionError,
    ) as error:
        print(json.dumps({"error": str(error)}), flush=True)
