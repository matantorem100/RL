"""Backward policy evaluation for a finite-horizon Markov decision process."""


def backward_policy_evaluation(
    transitions: list[dict[str, dict[str, dict[str, float]]]],
    rewards: list[dict[str, dict[str, float]]],
    policy: list[dict[str, str]],
    terminal_states: list[str],
    debug: bool = False,
) -> list[dict[str, float]]:
    """Return the value of every state at every stage for a fixed policy.

    List index 0 represents stage 1. The returned list has one extra entry for
    the terminal stage H + 1, where all values are initialized to zero.
    """
    horizon = len(policy)
    if len(transitions) != horizon or len(rewards) != horizon:
        raise ValueError("transitions, rewards, and policy must have the same length")

    values = [{} for _ in range(horizon + 1)]
    values[horizon] = {state: 0.0 for state in terminal_states}

    # Work backward: H, H - 1, ..., 1.
    for h in range(horizon - 1, -1, -1):
        for state, action in policy[h].items():
            immediate_reward = rewards[h][state][action]
            next_state_value = sum(
                probability * values[h + 1][next_state]
                for next_state, probability in transitions[h][state][action].items()
            )
            values[h][state] = immediate_reward + next_state_value

            if debug:
                print(
                    f"stage {h + 1}, state={state}, action={action}: "
                    f"{immediate_reward} + {next_state_value} = {values[h][state]}"
                )

    return values
