"""Run tabular finite-horizon Natural Policy Gradient."""

from pathlib import Path

import yaml

from MDP.bellman_equations.policy_evaluation import (
    backward_stochastic_policy_evaluation,
)
from MDP.policy_optimization.natural_policy_gradient import (
    natural_policy_gradient,
)


def main() -> None:
    example_file = (
        Path(__file__).parent / "MDP" / "policy_optimization" / "example.yaml"
    )
    with example_file.open(encoding="utf-8") as file:
        example = yaml.safe_load(file)

    pi = natural_policy_gradient(
        S=example["S"],
        A=example["A"],
        P=example["P"],
        r=example["r"],
        eta=example["eta"],
        T=example["iterations"],
        debug=example["debug"],
    )
    V, _ = backward_stochastic_policy_evaluation(
        S=example["S"],
        A=example["A"],
        P=example["P"],
        r=example["r"],
        pi=pi,
    )

    print("pi^(T):")
    for h, pi_h in enumerate(pi, start=1):
        print(f"pi_{h}: {pi_h}")
    print(f"V_1^(pi_T): {V[0]}")


if __name__ == "__main__":
    main()
