"""Bonus-based optimistic Bellman operator."""

from math import log, sqrt


def fixed_sample_hoeffding_radius(N: int, delta: float) -> float:
    """Return the illustrative fixed-sample confidence radius beta_N."""
    if N < 0:
        raise ValueError("N cannot be negative")
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1")
    if N == 0:
        return 1.0
    return min(1.0, sqrt(log(2.0 / delta) / (2.0 * N)))


def bonus_bellman_backup(
    empirical_reward: float | None,
    empirical_transition: dict[str, float | None],
    V_next: dict[str, float],
    beta_N: float,
    H: int,
    h: int,
) -> tuple[float, float, float]:
    """Return clipped Q, raw backup B, and bonus for one action.

    ``h`` is the one-based mathematical stage. Rewards are assumed to lie in
    [0,1], so the largest achievable remaining return is H-h+1.
    """
    if beta_N < 0:
        raise ValueError("confidence radii cannot be negative")

    reward = 0.0 if empirical_reward is None else empirical_reward
    expected_next_V = sum(
        (0.0 if p is None else p) * V_next[s_next]
        for s_next, p in empirical_transition.items()
    )
    bonus = H * beta_N
    backup = reward + expected_next_V + bonus
    Q = min(H - h + 1, backup)
    return Q, backup, bonus
