"""Run fixed-policy value calculation and known-MDP best-policy calculation."""

from pathlib import Path

import yaml

from MDP.bellman_equations.policy_evaluation import (
    backward_deterministic_policy_evaluation,
)
from MDP.policy_optimization.backward_dynamic_programming import (
    backward_dynamic_programming,
)


def main() -> None:
    example_file = Path(__file__).parent / "MDP" / "policy_optimization" / "example.yaml"
    with example_file.open(encoding="utf-8") as file:
        example = yaml.safe_load(file)

    print("=== Backward value-function calculation ===")
    V_pi = backward_deterministic_policy_evaluation(
        S=example["S"],
        A=example["A"],
        P=example["P"],
        r=example["r"],
        pi=example["pi"],
        debug=example["debug"],
    )
    print(f"V_1^pi: {V_pi[0]}\n")

    print("=== Backward best-policy calculation ===")
    V_star, pi_star = backward_dynamic_programming(
        S=example["S"],
        A=example["A"],
        P=example["P"],
        r=example["r"],
        debug=example["debug"],
    )
    print(f"V_1*: {V_star[0]}")
    print(f"pi_1*: {pi_star[0]}")


if __name__ == "__main__":
    main()
