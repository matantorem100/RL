"""Algorithm II: Bellman optimality for a finite-horizon MDP."""


def backward_optimal_planning(
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    S_terminal: list[str],
    debug: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, str]]]:
    """Return the optimal values V* and deterministic Markov policy pi*.

    At every (h, s), the algorithm computes Q_h*(s, a) for every available
    action a, then chooses the action with the largest Q value.
    """
    H = len(P)
    if len(r) != H:
        raise ValueError("P and r must have the same number of stages")

    V_star = [{} for _ in range(H + 1)]
    pi_star = [{} for _ in range(H)]
    V_star[H] = {s: 0.0 for s in S_terminal}

    for h in range(H - 1, -1, -1):
        for s, actions in P[h].items():
            Q_star = {}

            for a, next_state_probabilities in actions.items():
                expected_next_V = sum(
                    p * V_star[h + 1][s_next]
                    for s_next, p in next_state_probabilities.items()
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

            # If actions tie, choose the one listed first in P[h][s].
            a_star = max(Q_star, key=Q_star.get)
            V_star[h][s] = Q_star[a_star]
            pi_star[h][s] = a_star

            if debug:
                print(
                    f"V_{h + 1}^*({s}) = {V_star[h][s]}, "
                    f"pi_{h + 1}^*({s}) = {a_star}\n"
                )

    return V_star, pi_star
