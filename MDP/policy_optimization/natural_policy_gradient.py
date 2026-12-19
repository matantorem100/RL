"""Finite-horizon tabular Natural Policy Gradient (NPG)."""

from math import exp, log

from MDP.bellman_equations.policy_evaluation import (
    backward_stochastic_policy_evaluation,
)


def natural_policy_gradient(
    S: list[list[str]],
    A: dict[str, list[str]],
    P: list[dict[str, dict[str, dict[str, float]]]],
    r: list[dict[str, dict[str, float]]],
    eta: float,
    T: int,
    debug: bool = False,
) -> list[dict[str, dict[str, float]]]:
    """Run tabular finite-horizon NPG and return the stochastic policy pi^T.

    Each iteration evaluates Q^(pi_t) through the shared stochastic Bellman
    evaluator, then applies

        pi_h^(t+1)(a|s) proportional to
            pi_h^t(a|s) * exp(eta * Q_h^(pi_t)(s,a)).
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
        _, Q = backward_stochastic_policy_evaluation(S, A, P, r, pi)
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
            print(f"iteration {t + 1}: {current_pi}")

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
