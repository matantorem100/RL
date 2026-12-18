"""Run Algorithm A optimistic planning on the YAML confidence sets."""

from pathlib import Path

import yaml

from finite_horizon_mdp.optimistic_backward_planning import (
    optimistic_backward_planning,
)


def main() -> None:
    example_file = Path(__file__).with_name("example.yaml")
    with example_file.open(encoding="utf-8") as file:
        example = yaml.safe_load(file)

    U, pi_k = optimistic_backward_planning(
        S=example["S"],
        A=example["A"],
        C_P=example["C_P"],
        C_r=example["C_r"],
        debug=example["debug"],
    )

    print("U:")
    for h, U_h in enumerate(U, start=1):
        print(f"U_{h}: {U_h}")

    print("pi_k:")
    for h, pi_h in enumerate(pi_k, start=1):
        print(f"pi_{h}: {pi_h}")


if __name__ == "__main__":
    main()
