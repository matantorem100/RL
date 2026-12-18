"""Backward best-policy calculations for known and range-valued MDPs."""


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
    2. Work backward from h=H to h=1.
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


def backward_best_policy_calculation_with_ranges(
    S: list[list[str]],
    A: dict[str, list[str]],
    C_P: list[dict[str, dict[str, dict[str, list[float]]]]],
    C_r: list[dict[str, dict[str, list[float]]]],
    debug: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, str]]]:
    """Calculate optimistic values U and the physical policy pi_k.

    Algorithm:
    1. Initialize every terminal optimistic value U_{H+1}(s) to zero.
    2. Work backward from h=H to h=1.
    3. For each action, choose the upper reward bound rho from C_r.
    4. Construct the plausible transition q that maximizes q dot U_{h+1}:
       begin at every lower probability bound, then allocate the remaining
       probability to next states from highest to lowest U_{h+1}, without
       exceeding their upper bounds.
    5. Calculate Q_h^+(s,a) = rho + q dot U_{h+1}, then select its best action.

    C_r[h][s][a] = [lower_reward, upper_reward] and
    C_P[h][s][a][s_next] = [lower_probability, upper_probability].
    Only the physical action is stored in pi_k; rho and q are planning choices.
    """
    H = len(S) - 1
    if len(C_P) != H or len(C_r) != H:
        raise ValueError("S, C_P, and C_r describe different horizons")

    U = [{} for _ in range(H + 1)]
    pi_k = [{} for _ in range(H)]
    U[H] = {s: 0.0 for s in S[H]}
    tolerance = 1e-12

    for h in range(H - 1, -1, -1):
        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            optimistic_Q = {}

            for a in A[action_list_name]:
                reward_lower, reward_upper = C_r[h][s][a]
                if reward_lower > reward_upper:
                    raise ValueError(f"invalid reward interval at ({h + 1}, {s}, {a})")

                rho = reward_upper
                probability_bounds = C_P[h][s][a]
                q = {}
                upper_bounds = {}

                for s_next, interval in probability_bounds.items():
                    if len(interval) != 2:
                        raise ValueError(
                            f"probability interval for {s_next} needs two bounds"
                        )

                    lower, upper = interval
                    if lower < 0 or upper > 1 or lower > upper:
                        raise ValueError(
                            f"invalid probability interval for {s_next}: {interval}"
                        )
                    if s_next not in U[h + 1]:
                        raise ValueError(f"value is unavailable for next state {s_next}")

                    q[s_next] = lower
                    upper_bounds[s_next] = upper

                lower_sum = sum(q.values())
                upper_sum = sum(upper_bounds.values())
                if lower_sum > 1 + tolerance or upper_sum < 1 - tolerance:
                    raise ValueError(
                        "transition confidence intervals contain no distribution"
                    )

                remaining_probability = 1.0 - lower_sum
                states_by_value = sorted(q, key=U[h + 1].get, reverse=True)

                for s_next in states_by_value:
                    capacity = upper_bounds[s_next] - q[s_next]
                    added_probability = min(capacity, remaining_probability)
                    q[s_next] += added_probability
                    remaining_probability -= added_probability

                    if remaining_probability <= tolerance:
                        break

                if remaining_probability > tolerance:
                    raise ValueError(
                        "could not construct a plausible transition distribution"
                    )

                expected_next_U = sum(
                    q[s_next] * U[h + 1][s_next] for s_next in q
                )
                optimistic_Q[a] = rho + expected_next_U

                if debug:
                    print(
                        f"Q_{h + 1}^+({s}, {a}) = rho {rho} + "
                        f"E_q[U_next] {expected_next_U} = {optimistic_Q[a]}"
                    )
                    print(f"  optimistic q = {q}")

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
