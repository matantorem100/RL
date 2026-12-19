"""Reproduce the N=10, p_hat=0.5 estimation example from the study notes."""

from pathlib import Path

import yaml

from MDP.mdp_optimistic_learning.transition_and_reward_estimation import (
    add_episode,
    estimate_transitions_and_rewards,
    initialize_statistics,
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

    statistics = initialize_statistics(example["S"], example["A"])

    # Five risky successes and five risky failures: N=10 and p_hat=0.5.
    for outcome in ["s_02"] * 5 + ["s_12"] * 5:
        if outcome == "s_02":
            later_steps = [
                {
                    "h": 2,
                    "s": "s_02",
                    "a": "continue",
                    "reward": 0,
                    "s_next": "s_03",
                },
                {
                    "h": 3,
                    "s": "s_03",
                    "a": "finish",
                    "reward": 12,
                    "s_next": "s_04",
                },
            ]
        else:
            later_steps = [
                {
                    "h": 2,
                    "s": "s_12",
                    "a": "continue",
                    "reward": 0,
                    "s_next": "s_13",
                },
                {
                    "h": 3,
                    "s": "s_13",
                    "a": "finish",
                    "reward": -5,
                    "s_next": "s_04",
                },
            ]

        episode = [
            {
                "h": 1,
                "s": "s_01",
                "a": "risky",
                "reward": 0,
                "s_next": outcome,
            },
            *later_steps,
        ]
        add_episode(statistics, episode)

    P_hat, r_hat, C_P, C_r = estimate_transitions_and_rewards(
        S=example["S"],
        A=example["A"],
        statistics=statistics,
        reward_bounds=(-5.0, 12.0),
        delta=0.05,
    )

    print("N_1(s_01, risky):", statistics["N"][0]["s_01"]["risky"])
    print("P_hat_1(. | s_01, risky):", P_hat[0]["s_01"]["risky"])
    print("C_P_1(. | s_01, risky):", C_P[0]["s_01"]["risky"])
    print("r_hat_1(s_01, risky):", r_hat[0]["s_01"]["risky"])
    print("C_r_1(s_01, risky):", C_r[0]["s_01"]["risky"])


if __name__ == "__main__":
    main()
