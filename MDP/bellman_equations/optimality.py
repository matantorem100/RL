"""Bellman optimality operator for a known MDP."""

from MDP.bellman_equations.policy_evaluation import bellman_action_value


def bellman_optimality_backup(
    actions: list[str],
    rewards: dict[str, float],
    transitions: dict[str, dict[str, float]],
    V_next: dict[str, float],
) -> tuple[float, str, dict[str, float]]:
    """Evaluate every action and return value, greedy action, and Q values."""
    if not actions:
        raise ValueError("a Bellman optimality backup needs at least one action")

    Q = {
        a: bellman_action_value(rewards[a], transitions[a], V_next) for a in actions
    }
    a_star = max(Q, key=Q.get)
    return Q[a_star], a_star, Q
