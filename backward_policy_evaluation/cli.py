"""Command-line runner for JSON policy-evaluation examples."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .evaluator import backward_policy_evaluation


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a fixed finite-horizon policy from a JSON file."
    )
    parser.add_argument("config", type=Path, help="path to a JSON model and policy")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="show every Bellman backup on stderr",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="number of spaces used to format the JSON result (default: 2)",
    )
    args = parser.parse_args(argv)

    try:
        config = _load_config(args.config)
        trace = (
            (lambda message: print(f"[trace] {message}", file=sys.stderr))
            if args.trace
            else None
        )
        values = backward_policy_evaluation(
            transitions=config["transitions"],
            rewards=config["rewards"],
            policy=config["policy"],
            terminal_values=config.get("terminal_values"),
            probability_tolerance=config.get("probability_tolerance", 1e-9),
            trace=trace,
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

    result = {
        "stage_values": [
            {"stage": stage_number, "values": stage_values}
            for stage_number, stage_values in enumerate(values, start=1)
        ]
    }
    print(json.dumps(result, indent=args.indent, sort_keys=True))
    return 0


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    if not isinstance(config, Mapping):
        raise ValueError("configuration root must be a JSON object")
    for field in ("transitions", "rewards", "policy"):
        if field not in config:
            raise ValueError(f"configuration is missing {field!r}")
        if not isinstance(config[field], list):
            raise ValueError(f"configuration field {field!r} must be a list")
    if "terminal_values" in config and not isinstance(
        config["terminal_values"], Mapping
    ):
        raise ValueError("configuration field 'terminal_values' must be an object")
    return dict(config)
