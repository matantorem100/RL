"""Run backward_calculations best-policy calculation with confidence ranges."""

from pathlib import Path

import yaml

from MDP.mdp_optimistic_learning.confidence_set_planning import (
    backward_best_policy_calculation_with_ranges,
)


def main() -> None:
    example_file = (
        Path(__file__).parent
        / "MDP"
        / "mdp_optimistic_learning"
        / "examples"
        / "confidence_set_example.yaml"
    )
    with example_file.open(encoding="utf-8") as file:
        example = yaml.safe_load(file)

    U, pi_k = backward_best_policy_calculation_with_ranges(
        S=example["S"],
        A=example["A"],
        C_P=example["C_P"],
        C_r=example["C_r"],
        debug=example["debug"],
    )
    print(f"U_1: {U[0]}")
    print(f"pi_1: {pi_k[0]}")


if __name__ == "__main__":
    main()
