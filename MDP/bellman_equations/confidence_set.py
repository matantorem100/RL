"""Optimistic Bellman operator over rectangular confidence sets."""


def optimistic_transition_distribution(
    probability_bounds: dict[str, list[float]],
    U_next: dict[str, float],
    tolerance: float = 1e-12,
) -> dict[str, float]:
    """Return the plausible distribution maximizing q dot U_next."""
    q = {}
    upper_bounds = {}

    for s_next, interval in probability_bounds.items():
        if len(interval) != 2:
            raise ValueError(f"probability interval for {s_next} needs two bounds")

        lower, upper = interval
        if lower < 0 or upper > 1 or lower > upper:
            raise ValueError(f"invalid probability interval for {s_next}: {interval}")
        if s_next not in U_next:
            raise ValueError(f"value is unavailable for next state {s_next}")

        q[s_next] = lower
        upper_bounds[s_next] = upper

    if sum(q.values()) > 1 + tolerance or sum(upper_bounds.values()) < 1 - tolerance:
        raise ValueError("transition confidence intervals contain no distribution")

    remaining_probability = 1.0 - sum(q.values())
    for s_next in sorted(q, key=U_next.get, reverse=True):
        capacity = upper_bounds[s_next] - q[s_next]
        added_probability = min(capacity, remaining_probability)
        q[s_next] += added_probability
        remaining_probability -= added_probability
        if remaining_probability <= tolerance:
            break

    if remaining_probability > tolerance:
        raise ValueError("could not construct a plausible transition distribution")

    return q


def confidence_set_bellman_backup(
    reward_interval: list[float],
    probability_bounds: dict[str, list[float]],
    U_next: dict[str, float],
) -> tuple[float, float, dict[str, float]]:
    """Return optimistic Q, optimistic reward rho, and transition q."""
    if len(reward_interval) != 2 or reward_interval[0] > reward_interval[1]:
        raise ValueError(f"invalid reward interval: {reward_interval}")

    rho = reward_interval[1]
    q = optimistic_transition_distribution(probability_bounds, U_next)
    value = rho + sum(q[s_next] * U_next[s_next] for s_next in q)
    return value, rho, q
