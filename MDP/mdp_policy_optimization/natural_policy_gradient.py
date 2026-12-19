"""Finite-horizon tabular Natural Policy Gradient (NPG)."""

from math import exp, isclose, log


def evaluate_stochastic_policy(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    pi: list[dict[str, dict[str, float]]],
) -> tuple[list[dict[str, float]], list[dict[str, dict[str, float]]]]:
    """Calculate V_h^pi(s) and Q_h^pi(s,a) by backward Bellman evaluation.

    For h=H,...,1:

        Q_h^pi(s,a) = r_h(s,a) + sum P_h(s'|s,a)V_{h+1}^pi(s')
        V_h^pi(s) = sum pi_h(a|s)Q_h^pi(s,a)

    Unlike the deterministic evaluator in ``backward_calculations``, this
    function evaluates a probability distribution over actions at every
    stage-state pair.
    """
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
            if not isclose(sum(probabilities.values()), 1.0, abs_tol=1e-10):
                raise ValueError(f"policy probabilities at ({h + 1}, {s}) do not sum to 1")

            Q[h][s] = {}
            for a in actions:
                Q[h][s][a] = r[h][s][a] + sum(
                    p * V[h + 1][s_next]
                    for s_next, p in P[h][s][a].items()
                )

            V[h][s] = sum(probabilities[a] * Q[h][s][a] for a in actions)

    return V, Q


def natural_policy_gradient(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    eta: float,
    T: int,
    debug: bool = False,
) -> list[dict[str, dict[str, float]]]:
    """Run the tabular finite-horizon NPG update and return pi^(T).

    Algorithm:
    1. Initialize pi_h^(0)(.|s) uniformly over A(s).
    2. For t=0,...,T-1, evaluate Q^(pi_t) with the backward Bellman equation.
    3. At every (h,s), apply the normalized multiplicative update

           pi_h^(t+1)(a|s) proportional to
               pi_h^t(a|s) * exp(eta * Q_h^(pi_t)(s,a)).

    Log probabilities are maintained internally so long experiments do not
    overflow or underflow during exponentiation.
    """
    if eta < 0:
        raise ValueError("eta must be non-negative")
    if T < 0:
        raise ValueError("T must be non-negative")

    H = len(S) - 1
    log_pi = []

    for h in range(H):
        stage_log_pi = {}
        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            actions = A[action_list_name]
            if not actions:
                raise ValueError(f"{action_list_name} contains no actions")
            uniform_log_probability = -log(len(actions))
            stage_log_pi[s] = {a: uniform_log_probability for a in actions}
        log_pi.append(stage_log_pi)

    for t in range(T):
        pi = _probabilities_from_logs(log_pi)
        _, Q = evaluate_stochastic_policy(S, A, P, r, pi)
        next_log_pi = []

        for h in range(H):
            stage_log_pi = {}
            for s in S[h]:
                action_list_name = s.replace("s_", "a_", 1)
                actions = A[action_list_name]
                log_weights = {
                    a: log_pi[h][s][a] + eta * Q[h][s][a] for a in actions
                }
                largest_log_weight = max(log_weights.values())
                log_normalizer = largest_log_weight + log(
                    sum(exp(log_weights[a] - largest_log_weight) for a in actions)
                )
                stage_log_pi[s] = {
                    a: log_weights[a] - log_normalizer for a in actions
                }
            next_log_pi.append(stage_log_pi)

        log_pi = next_log_pi

        if debug:
            current_pi = _probabilities_from_logs(log_pi)
            print(f"iteration {t + 1}")
            for h in range(H):
                for s in S[h]:
                    print(f"  pi_{h + 1}(.|{s}) = {current_pi[h][s]}")

    return _probabilities_from_logs(log_pi)


def _probabilities_from_logs(
    log_pi: list[dict[str, dict[str, float]]],
) -> list[dict[str, dict[str, float]]]:
    return [
        {
            s: {a: exp(log_probability) for a, log_probability in actions.items()}
            for s, actions in stage.items()
        }
        for stage in log_pi
    ]
