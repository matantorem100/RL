"""Algorithm A: optimistic planning over transition and reward ranges."""

from MDP.bellman_equations.confidence_set import confidence_set_bellman_backup


def backward_best_policy_calculation_with_ranges(
    S: list[list[str]],
    A: dict[str, list[str]],
    C_P: list[dict[str, dict[str, dict[str, list[float]]]]],
    C_r: list[dict[str, dict[str, list[float]]]],
    debug: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, str]]]:
    """Return optimistic values U and the physical policy pi_k."""
    H = len(S) - 1
    if len(C_P) != H or len(C_r) != H:
        raise ValueError("S, C_P, and C_r describe different horizons")

    U = [{} for _ in range(H + 1)]
    pi_k = [{} for _ in range(H)]
    U[H] = {s: 0.0 for s in S[H]}

    for h in range(H - 1, -1, -1):
        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            optimistic_Q = {}

            for a in A[action_list_name]:
                value, rho, q = confidence_set_bellman_backup(
                    reward_interval=C_r[h][s][a],
                    probability_bounds=C_P[h][s][a],
                    U_next=U[h + 1],
                )
                optimistic_Q[a] = value

                if debug:
                    print(
                        f"Q_{h + 1}^+({s}, {a}) = {value}; "
                        f"rho={rho}, q={q}"
                    )

            if not optimistic_Q:
                raise ValueError(f"stage {h + 1}, state {s} has no actions")

            a_star = max(optimistic_Q, key=optimistic_Q.get)
            U[h][s] = optimistic_Q[a_star]
            pi_k[h][s] = a_star

            if debug:
                print(
                    f"U_{h + 1}({s}) = {U[h][s]}, "
                    f"pi_{h + 1}({s}) = {a_star}\n"
                )

    return U, pi_k
