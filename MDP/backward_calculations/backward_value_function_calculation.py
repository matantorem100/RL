"""Backward value calculation for a fixed finite-horizon policy."""


def backward_value_function_calculation(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    pi: list[dict[str, str]],
    debug: bool = False,
) -> list[dict[str, float]]:
    """Calculate V_h^pi(s) for a supplied policy pi.

    Algorithm:
    1. Initialize every terminal value V_{H+1}^pi(s) to zero.
    2. Work backward_calculations from h=H to h=1.
    3. At each state, use the action prescribed by pi[h][s].
    4. Apply the Bellman evaluation equation
       V_h^pi(s) = r_h(s,a) + sum_{s'} P_h(s'|s,a)V_{h+1}^pi(s').

    Naming convention: s_ij is state i at stage j, and A["a_ij"] is
    the list of actions available at that state and stage.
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
