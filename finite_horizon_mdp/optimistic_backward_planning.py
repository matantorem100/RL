"""Algorithm A: optimistic backward planning over plausible MDPs."""


def optimistic_backward_planning(
    S: list[list[str]],
    A: dict[str, list[str]],
    C_P: list[dict[str, dict[str, dict[str, list[float]]]]],
    C_r: list[dict[str, dict[str, list[float]]]],
    debug: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, str]]]:
    """Return optimistic values U and the physical policy pi_k.

    C_r[h][s][a] = [lower_reward, upper_reward].
    C_P[h][s][a][s_next] = [lower_probability, upper_probability].

    For every action, the planner chooses the largest plausible reward and the
    plausible transition distribution that maximizes the next-stage value.
    Only the maximizing physical action is stored in pi_k.
    """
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
                reward_lower, reward_upper = C_r[h][s][a]
                if reward_lower > reward_upper:
                    raise ValueError(f"invalid reward interval at ({h + 1}, {s}, {a})")

                rho = reward_upper
                q = _optimistic_transition(C_P[h][s][a], U[h + 1])
                expected_next_U = sum(q[s_next] * U[h + 1][s_next] for s_next in q)
                optimistic_Q[a] = rho + expected_next_U

                if debug:
                    print(
                        f"Q_{h + 1}^+({s}, {a}) = rho {rho} + "
                        f"E_q[U_next] {expected_next_U} = {optimistic_Q[a]}"
                    )
                    print(f"  optimistic q = {q}")

            if not optimistic_Q:
                raise ValueError(f"stage {h + 1}, state {s} has no actions")

            # If actions tie, choose the one listed first in A["a_ij"].
            a_star = max(optimistic_Q, key=optimistic_Q.get)
            U[h][s] = optimistic_Q[a_star]
            pi_k[h][s] = a_star

            if debug:
                print(
                    f"U_{h + 1}({s}) = {U[h][s]}, "
                    f"pi_{h + 1}({s}) = {a_star}\n"
                )

    return U, pi_k


def _optimistic_transition(
    probability_bounds: dict[str, list[float]],
    U_next: dict[str, float],
) -> dict[str, float]:
    """Maximize q dot U_next subject to probability interval constraints."""
    tolerance = 1e-12
    q = {}
    upper_bounds = {}

    for s_next, interval in probability_bounds.items():
        if len(interval) != 2:
            raise ValueError(f"probability interval for {s_next} needs two bounds")

        lower, upper = interval
        if lower < 0 or upper > 1 or lower > upper:
            raise ValueError(f"invalid probability interval for {s_next}: {interval}")
        if s_next not in U_next:
            raise ValueError(f"value is unavailable for next state {s_next}")

        q[s_next] = lower
        upper_bounds[s_next] = upper

    lower_sum = sum(q.values())
    upper_sum = sum(upper_bounds.values())
    if lower_sum > 1 + tolerance or upper_sum < 1 - tolerance:
        raise ValueError("transition confidence intervals contain no distribution")

    remaining_probability = 1.0 - lower_sum
    states_by_value = sorted(q, key=U_next.get, reverse=True)

    for s_next in states_by_value:
        available_probability = upper_bounds[s_next] - q[s_next]
        added_probability = min(available_probability, remaining_probability)
        q[s_next] += added_probability
        remaining_probability -= added_probability

        if remaining_probability <= tolerance:
            break

    if remaining_probability > tolerance:
        raise ValueError("could not construct a plausible transition distribution")

    return q
