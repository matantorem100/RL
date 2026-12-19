"""Algorithm B: optimistic backward planning with exploration bonuses."""

from collections.abc import Callable
from math import log, sqrt


def fixed_sample_hoeffding_radius(N: int, delta: float) -> float:
    """Return the illustrative beta_N used by the study examples.

    An unvisited state-action pair receives radius 1. For N > 0 this uses
    sqrt(log(2/delta)/(2N)), clipped to 1. This is a fixed-sample scalar radius;
    research experiments needing simultaneous adaptive guarantees should pass
    an appropriate confidence-radius function to the planner instead.
    """
    if N < 0:
        raise ValueError("N cannot be negative")
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1")
    if N == 0:
        return 1.0
    return min(1.0, sqrt(log(2.0 / delta) / (2.0 * N)))


def backward_best_policy_calculation_with_bonus(
    S: list[list[str]],
    A: dict[str, list[str]],
    P_hat: list[dict],
    r_hat: list[dict],
    N: list[dict],
    delta: float = 0.05,
    confidence_radius: Callable[[int], float] | None = None,
    debug: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, str]]]:
    """Calculate an optimistic policy using empirical estimates plus bonuses.

    This implements Algorithm B for rewards bounded in [0,1]:

        beta_N = confidence_radius(N_h(s,a))
        b_h(s,a) = H * beta_N
        B_h(s,a) = r_hat_h(s,a) + P_hat_h V_{h+1}(s,a) + b_h(s,a)
        Q_h(s,a) = min(H-h+1, B_h(s,a))
        V_h(s) = max_a Q_h(s,a)

    The clip H-h+1 is the largest remaining return under unit-bounded rewards.
    For an unvisited pair, the estimator's ``None`` values are treated as zero;
    beta_0=1 and clipping then supplies the maximum optimistic value.

    If ``confidence_radius`` is omitted, the illustrative fixed-sample
    Hoeffding radius is used. Pass a custom function for a theorem-specific,
    time-uniform, or simultaneous confidence construction.
    """
    H = len(S) - 1
    if len(P_hat) != H or len(r_hat) != H or len(N) != H:
        raise ValueError("S, P_hat, r_hat, and N describe different horizons")

    if confidence_radius is None:
        confidence_radius = lambda count: fixed_sample_hoeffding_radius(count, delta)

    V = [{} for _ in range(H + 1)]
    pi_k = [{} for _ in range(H)]
    V[H] = {s: 0.0 for s in S[H]}

    for h in range(H - 1, -1, -1):
        maximum_remaining_reward = H - h

        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            Q = {}

            for a in A[action_list_name]:
                count = N[h][s][a]
                beta_N = confidence_radius(count)
                if beta_N < 0:
                    raise ValueError("confidence radii cannot be negative")

                bonus = H * beta_N
                empirical_reward = r_hat[h][s][a]
                if empirical_reward is None:
                    empirical_reward = 0.0

                expected_next_V = sum(
                    (0.0 if p is None else p) * V[h + 1][s_next]
                    for s_next, p in P_hat[h][s][a].items()
                )
                backup = empirical_reward + expected_next_V + bonus
                Q[a] = min(maximum_remaining_reward, backup)

                if debug:
                    print(
                        f"h={h + 1}, s={s}, a={a}: N={count}, "
                        f"beta={beta_N:.6f}, b={bonus:.6f}, "
                        f"B={backup:.6f}, Q={Q[a]:.6f}"
                    )

            if not Q:
                raise ValueError(f"stage {h + 1}, state {s} has no actions")

            a_star = max(Q, key=Q.get)
            V[h][s] = Q[a_star]
            pi_k[h][s] = a_star

            if debug:
                print(
                    f"V_{h + 1}({s}) = {V[h][s]:.6f}, "
                    f"pi_{h + 1}({s}) = {a_star}\n"
                )

    return V, pi_k
