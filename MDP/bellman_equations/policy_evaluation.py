"""Bellman operators and backward evaluation for fixed policies."""

from math import isclose


def bellman_action_value(
    reward: float,
    transition_probabilities: dict[str, float],
    V_next: dict[str, float],
) -> float:
    """Apply Q(s,a) = r(s,a) + sum P(s'|s,a)V_next(s')."""
    return reward + sum(
        p * V_next[s_next] for s_next, p in transition_probabilities.items()
    )


def backward_deterministic_policy_evaluation(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    pi: list[dict[str, str]],
    debug: bool = False,
) -> list[dict[str, float]]:
    """Evaluate a deterministic stage-dependent policy by backward recursion."""
    H = len(S) - 1
    if len(P) != H or len(r) != H or len(pi) != H:
        raise ValueError("S, P, r, and pi describe different horizons")

    V = [{} for _ in range(H + 1)]
    V[H] = {s: 0.0 for s in S[H]}

    for h in range(H - 1, -1, -1):
        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            a = pi[h][s]
            if a not in A[action_list_name]:
                raise ValueError(f"{a} is not available in {action_list_name}")

            V[h][s] = bellman_action_value(r[h][s][a], P[h][s][a], V[h + 1])

            if debug:
                print(f"V_{h + 1}^pi({s}) [a={a}] = {V[h][s]}")

    return V


def backward_stochastic_policy_evaluation(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    pi: list[dict[str, dict[str, float]]],
) -> tuple[list[dict[str, float]], list[dict[str, dict[str, float]]]]:
    """Evaluate a stochastic policy and return both V^pi and Q^pi."""
    H = len(S) - 1
    if len(P) != H or len(r) != H or len(pi) != H:
        raise ValueError("S, P, r, and pi describe different horizons")

    V = [{} for _ in range(H + 1)]
    Q = [{} for _ in range(H)]
    V[H] = {s: 0.0 for s in S[H]}

    for h in range(H - 1, -1, -1):
        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            actions = A[action_list_name]
            probabilities = pi[h][s]

            if set(probabilities) != set(actions):
                raise ValueError(f"policy actions do not match {action_list_name}")
            if any(probabilities[a] < 0 for a in actions):
                raise ValueError("policy probabilities cannot be negative")
            if not isclose(
                sum(probabilities.values()), 1.0, rel_tol=0.0, abs_tol=1e-10
            ):
                raise ValueError(f"policy probabilities at ({h + 1}, {s}) do not sum to 1")

            Q[h][s] = {
                a: bellman_action_value(r[h][s][a], P[h][s][a], V[h + 1])
                for a in actions
            }
            V[h][s] = sum(probabilities[a] * Q[h][s][a] for a in actions)

    return V, Q
