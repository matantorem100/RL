"""Backward dynamic programming for a fixed finite-horizon policy.

The implementation follows the Bellman backup from the supplied algorithm:

    V_h(s) = r(s, pi_h(s)) + sum P(s' | s, pi_h(s)) * V_{h+1}(s')

Stages are represented by list positions. Input position 0 is mathematical
stage 1, and the returned final position is the terminal stage H + 1.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TypeAlias, TypeVar


State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action", bound=Hashable)
TraceFunction: TypeAlias = Callable[[str], None]


def backward_policy_evaluation(
    transitions: Sequence[
        Mapping[State, Mapping[Action, Mapping[State, float]]]
    ],
    rewards: Sequence[Mapping[State, Mapping[Action, float]]],
    policy: Sequence[Mapping[State, Action]],
    terminal_values: Mapping[State, float] | None = None,
    *,
    probability_tolerance: float = 1e-9,
    trace: TraceFunction | None = None,
) -> list[dict[State, float]]:
    """Evaluate a fixed Markov policy by working backward in time.

    Args:
        transitions: One transition table per stage. A distribution is read as
            ``transitions[h][state][action][next_state] = probability``.
        rewards: One reward table per stage, addressed as
            ``rewards[h][state][action]``.
        policy: The fixed action for every evaluated state at every stage,
            addressed as ``policy[h][state]``.
        terminal_values: Values at stage H + 1. When omitted, every terminal
            state reached by the policy has value zero.
        probability_tolerance: Absolute tolerance used when checking that each
            selected transition distribution sums to one.
        trace: Optional callback that receives one readable line per Bellman
            backup. Passing ``print`` is convenient while debugging.

    Returns:
        A list of H + 1 dictionaries. Position 0 contains values for stage 1;
        the last position contains the terminal values for stage H + 1.

    Raises:
        ValueError: If horizons, probabilities, or policy references are
            inconsistent.
    """
    horizon = _validate_horizon(transitions, rewards, policy)
    if probability_tolerance < 0:
        raise ValueError("probability_tolerance must be non-negative")

    selected = _validate_and_select_model(
        transitions,
        rewards,
        policy,
        probability_tolerance,
    )
    values: list[dict[State, float]] = [dict() for _ in range(horizon + 1)]
    terminal_states = {
        next_state
        for distribution, _reward in selected[-1].values()
        for next_state in distribution
    }

    if terminal_values is None:
        values[-1] = {state: 0.0 for state in terminal_states}
    else:
        values[-1] = {
            state: _finite_number(value, f"terminal value for {state!r}")
            for state, value in terminal_values.items()
        }
        missing = terminal_states.difference(values[-1])
        if missing:
            formatted = ", ".join(repr(state) for state in sorted(missing, key=repr))
            raise ValueError(f"terminal_values is missing: {formatted}")

    for stage_index in range(horizon - 1, -1, -1):
        next_values = values[stage_index + 1]

        for state, action in policy[stage_index].items():
            distribution, immediate_reward = selected[stage_index][state]
            missing = set(distribution).difference(next_values)
            if missing:
                formatted = ", ".join(
                    repr(next_state) for next_state in sorted(missing, key=repr)
                )
                raise ValueError(
                    f"stage {stage_index + 1}, state {state!r}: next-state "
                    f"values are unavailable for {formatted}"
                )

            expected_next_value = sum(
                probability * next_values[next_state]
                for next_state, probability in distribution.items()
            )
            value = immediate_reward + expected_next_value
            values[stage_index][state] = value

            if trace is not None:
                trace(
                    f"stage {stage_index + 1}: V({state!r}) = "
                    f"reward {immediate_reward:g} + expected next value "
                    f"{expected_next_value:g} = {value:g} "
                    f"[action={action!r}]"
                )

    return values


def _validate_horizon(
    transitions: Sequence[object],
    rewards: Sequence[object],
    policy: Sequence[object],
) -> int:
    horizon = len(policy)
    if horizon == 0:
        raise ValueError("policy must contain at least one stage")
    if len(transitions) != horizon or len(rewards) != horizon:
        raise ValueError(
            "transitions, rewards, and policy must contain the same number "
            f"of stages (got {len(transitions)}, {len(rewards)}, and {horizon})"
        )
    return horizon


def _validate_and_select_model(
    transitions: Sequence[
        Mapping[State, Mapping[Action, Mapping[State, float]]]
    ],
    rewards: Sequence[Mapping[State, Mapping[Action, float]]],
    policy: Sequence[Mapping[State, Action]],
    probability_tolerance: float,
) -> list[dict[State, tuple[dict[State, float], float]]]:
    selected: list[dict[State, tuple[dict[State, float], float]]] = []

    for stage_index, stage_policy in enumerate(policy):
        stage_selection: dict[State, tuple[dict[State, float], float]] = {}
        for state, action in stage_policy.items():
            context = f"stage {stage_index + 1}, state {state!r}, action {action!r}"
            try:
                raw_distribution = transitions[stage_index][state][action]
            except KeyError as error:
                raise ValueError(f"{context}: transition distribution is missing") from error
            try:
                raw_reward = rewards[stage_index][state][action]
            except KeyError as error:
                raise ValueError(f"{context}: reward is missing") from error

            if not raw_distribution:
                raise ValueError(f"{context}: transition distribution is empty")

            distribution = {
                next_state: _finite_number(
                    probability,
                    f"{context}, probability for {next_state!r}",
                )
                for next_state, probability in raw_distribution.items()
            }
            negative = [state for state, probability in distribution.items() if probability < 0]
            if negative:
                raise ValueError(f"{context}: probabilities cannot be negative")

            probability_sum = sum(distribution.values())
            if not math.isclose(
                probability_sum,
                1.0,
                rel_tol=0.0,
                abs_tol=probability_tolerance,
            ):
                raise ValueError(
                    f"{context}: probabilities sum to {probability_sum:g}, not 1"
                )

            stage_selection[state] = (
                distribution,
                _finite_number(raw_reward, f"{context}, reward"),
            )
        selected.append(stage_selection)

    return selected


def _finite_number(value: float, description: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} must be a number") from error
    if not math.isfinite(number):
        raise ValueError(f"{description} must be finite")
    return number

