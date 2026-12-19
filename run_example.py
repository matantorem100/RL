"""Run fixed-policy value calculation and known-MDP best-policy calculation."""

from pathlib import Path

import yaml

from MDP.backward_calculations.backward_best_policy_calculation import (
    backward_best_policy_calculation,
)
from MDP.backward_calculations.backward_value_function_calculation import (
    backward_value_function_calculation,
)


def main() -> None:
    example_file = Path(__file__).parent / "MDP" / "backward_calculations" / "example.yaml"
    with example_file.open(encoding="utf-8") as file:
        example = yaml.safe_load(file)

    print("=== Backward value-function calculation ===")
    V_pi = backward_value_function_calculation(
        S=example["S"],
        A=example["A"],
        P=example["P"],
        r=example["r"],
        pi=example["pi"],
        debug=example["debug"],
    )
    print(f"V_1^pi: {V_pi[0]}\n")

    print("=== Backward best-policy calculation ===")
    V_star, pi_star = backward_best_policy_calculation(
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
