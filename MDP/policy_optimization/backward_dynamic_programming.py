"""Known-model optimal policy calculation by backward dynamic programming."""

from MDP.bellman_equations.optimality import bellman_optimality_backup


def backward_dynamic_programming(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    debug: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, str]]]:
    """Return optimal values V* and a deterministic optimal policy pi*."""
    H = len(S) - 1
    if len(P) != H or len(r) != H:
        raise ValueError("S, P, and r describe different horizons")

    V_star = [{} for _ in range(H + 1)]
    pi_star = [{} for _ in range(H)]
    V_star[H] = {s: 0.0 for s in S[H]}

    for h in range(H - 1, -1, -1):
        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            value, a_star, Q = bellman_optimality_backup(
                actions=A[action_list_name],
                rewards=r[h][s],
                transitions=P[h][s],
                V_next=V_star[h + 1],
            )
            V_star[h][s] = value
            pi_star[h][s] = a_star

            if debug:
                print(f"Q_{h + 1}^*({s}, .) = {Q}")
                print(
                    f"V_{h + 1}^*({s}) = {value}, "
                    f"pi_{h + 1}^*({s}) = {a_star}\n"
                )

    return V_star, pi_star
