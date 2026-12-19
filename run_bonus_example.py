"""Run Algorithm B at two uncertainty levels."""

from copy import deepcopy
from pathlib import Path

import yaml

from MDP.mdp_optimistic_learning.bonus_based_planning import (
    backward_best_policy_calculation_with_bonus,
)


def run_snapshot(example: dict, risky_visits: int) -> None:
    N = deepcopy(example["N"])
    N[0]["s_01"]["risky"] = risky_visits

    V, pi_k = backward_best_policy_calculation_with_bonus(
        S=example["S"],
        A=example["A"],
        P_hat=example["P_hat"],
        r_hat=example["r_hat"],
        N=N,
        delta=example["delta"],
        debug=example["debug"],
    )
    print(f"risky visits: {risky_visits}")
    print(f"V_1: {V[0]}")
    print(f"pi_1: {pi_k[0]}\n")


def main() -> None:
    example_file = (
        Path(__file__).parent
        / "MDP"
        / "mdp_optimistic_learning"
        / "examples"
        / "bonus_example.yaml"
    )
    with example_file.open(encoding="utf-8") as file:
        example = yaml.safe_load(file)

    print("=== High uncertainty ===")
    run_snapshot(example, risky_visits=10)

    print("=== Lower uncertainty ===")
    run_snapshot(example, risky_visits=500)


if __name__ == "__main__":
    main()
