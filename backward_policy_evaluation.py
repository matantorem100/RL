"""Backward policy evaluation for a finite-horizon Markov decision process."""


def backward_policy_evaluation(
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    pi: list[dict[str, str]],
    S_terminal: list[str],
    debug: bool = False,
) -> list[dict[str, float]]:
    """Return V_h^pi(s) for every stage h and state s.

    P[h][s][a][s_next] = p, r[h][s][a] is the immediate reward, and
    pi[h][s] = a. List index 0 represents mathematical stage 1.
    """
    H = len(pi)
    if len(P) != H or len(r) != H:
        raise ValueError("P, r, and pi must have the same number of stages")

    V = [{} for _ in range(H + 1)]
    V[H] = {s: 0.0 for s in S_terminal}

    # Work backward: H, H - 1, ..., 1.
    for h in range(H - 1, -1, -1):
        for s, a in pi[h].items():
            expected_next_V = sum(
                p * V[h + 1][s_next] for s_next, p in P[h][s][a].items()
            )
            V[h][s] = r[h][s][a] + expected_next_V

            if debug:
                print(
                    f"V_{h + 1}({s}) [a={a}] = "
                    f"r {r[h][s][a]} + E[V_next] {expected_next_V} = {V[h][s]}"
                )

    return V
