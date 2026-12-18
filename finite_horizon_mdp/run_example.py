"""Run policy evaluation and optimal planning on the same YAML MDP."""

from pathlib import Path

import yaml

from finite_horizon_mdp.backward_optimal_planning import backward_optimal_planning
from finite_horizon_mdp.backward_policy_evaluation import backward_policy_evaluation


def main() -> None:
    example_file = Path(__file__).with_name("example.yaml")
    with example_file.open(encoding="utf-8") as file:
        example = yaml.safe_load(file)

    print("=== Algorithm I: fixed-policy evaluation ===")
    V_pi = backward_policy_evaluation(
        S=example["S"],
        A=example["A"],
        P=example["P"],
        r=example["r"],
        pi=example["pi"],
        debug=example["debug"],
    )

    print("V^pi:")
    for h, V_h in enumerate(V_pi, start=1):
        print(f"V_{h}^pi: {V_h}")

    print("\n=== Algorithm II: optimal planning ===")
    V_star, pi_star = backward_optimal_planning(
        S=example["S"],
        A=example["A"],
        P=example["P"],
        r=example["r"],
        debug=example["debug"],
    )

    print("V*:")
    for h, V_h in enumerate(V_star, start=1):
        print(f"V_{h}*: {V_h}")

    print("pi*:")
    for h, pi_h in enumerate(pi_star, start=1):
        print(f"pi_{h}*: {pi_h}")


if __name__ == "__main__":
    main()
