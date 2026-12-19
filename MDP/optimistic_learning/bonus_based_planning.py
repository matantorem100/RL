"""Algorithm B: optimistic planning with empirical-model bonuses."""

from collections.abc import Callable

from MDP.bellman_equations.bonus import (
    bonus_bellman_backup,
    fixed_sample_hoeffding_radius,
)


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
    """Return the bonus-optimistic values and executable policy pi_k."""
    H = len(S) - 1
    if len(P_hat) != H or len(r_hat) != H or len(N) != H:
        raise ValueError("S, P_hat, r_hat, and N describe different horizons")

    if confidence_radius is None:
        confidence_radius = lambda count: fixed_sample_hoeffding_radius(count, delta)

    V = [{} for _ in range(H + 1)]
    pi_k = [{} for _ in range(H)]
    V[H] = {s: 0.0 for s in S[H]}

    for h in range(H - 1, -1, -1):
        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            Q = {}

            for a in A[action_list_name]:
                beta_N = confidence_radius(N[h][s][a])
                value, backup, bonus = bonus_bellman_backup(
                    empirical_reward=r_hat[h][s][a],
                    empirical_transition=P_hat[h][s][a],
                    V_next=V[h + 1],
                    beta_N=beta_N,
                    H=H,
                    h=h + 1,
                )
                Q[a] = value

                if debug:
                    print(
                        f"h={h + 1}, s={s}, a={a}: "
                        f"N={N[h][s][a]}, beta={beta_N:.6f}, "
                        f"b={bonus:.6f}, B={backup:.6f}, Q={value:.6f}"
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
