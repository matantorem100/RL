"""Backward best-policy calculation for a known finite-horizon MDP."""


def backward_best_policy_calculation(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    debug: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, str]]]:
    """Calculate V* and pi* when the MDP model P,r is known.

    Algorithm:
    1. Initialize every terminal value V*_{H+1}(s) to zero.
    2. Work backward_calculations from h=H to h=1.
    3. For every available action, calculate
       Q*_h(s,a) = r_h(s,a) + sum_{s'} P_h(s'|s,a)V*_{h+1}(s').
    4. Store the largest Q value in V*_h(s), and store its action in pi*_h(s).

    If several actions tie, the first action in A["a_ij"] is selected.
    """
    H = len(S) - 1
    if len(P) != H or len(r) != H:
        raise ValueError("S, P, and r describe different horizons")

    V_star = [{} for _ in range(H + 1)]
    pi_star = [{} for _ in range(H)]
    V_star[H] = {s: 0.0 for s in S[H]}

    for h in range(H - 1, -1, -1):
        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            Q_star = {}

            for a in A[action_list_name]:
                expected_next_V = sum(
                    p * V_star[h + 1][s_next]
                    for s_next, p in P[h][s][a].items()
                )
                Q_star[a] = r[h][s][a] + expected_next_V

                if debug:
                    print(
                        f"Q_{h + 1}^*({s}, {a}) = "
                        f"r {r[h][s][a]} + E[V_next^*] {expected_next_V} "
                        f"= {Q_star[a]}"
                    )

            if not Q_star:
                raise ValueError(f"stage {h + 1}, state {s} has no actions")

            a_star = max(Q_star, key=Q_star.get)
            V_star[h][s] = Q_star[a_star]
            pi_star[h][s] = a_star

            if debug:
                print(
                    f"V_{h + 1}^*({s}) = {V_star[h][s]}, "
                    f"pi_{h + 1}^*({s}) = {a_star}\n"
                )

    return V_star, pi_star
