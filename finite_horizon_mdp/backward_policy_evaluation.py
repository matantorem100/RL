"""Algorithm I: backward evaluation of a fixed finite-horizon policy."""


def backward_policy_evaluation(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    pi: list[dict[str, str]],
    debug: bool = False,
) -> list[dict[str, float]]:
    """Return V_h^pi(s) for every stage h and state s.

    s_ij is state i at stage j. A["a_ij"] is the list of actions available
    there. P[h][s][a][s_next] = p and pi[h][s] = a.
    """
    H = len(S) - 1
    if len(P) != H or len(r) != H or len(pi) != H:
        raise ValueError("S, P, r, and pi describe different horizons")

    V = [{} for _ in range(H + 1)]
    V[H] = {s: 0.0 for s in S[H]}

    for h in range(H - 1, -1, -1):
        for s in S[h]:
            a = pi[h][s]
            action_list_name = s.replace("s_", "a_", 1)

            if a not in A[action_list_name]:
                raise ValueError(f"{a} is not available in {action_list_name}")

            expected_next_V = sum(
                p * V[h + 1][s_next] for s_next, p in P[h][s][a].items()
            )
            V[h][s] = r[h][s][a] + expected_next_V

            if debug:
                print(
                    f"V_{h + 1}^pi({s}) [a={a}] = "
                    f"r {r[h][s][a]} + E[V_next] {expected_next_V} = {V[h][s]}"
                )

    return V
