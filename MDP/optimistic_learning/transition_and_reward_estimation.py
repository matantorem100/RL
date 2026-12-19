"""Estimate transitions, rewards, and confidence sets from shared episodes."""

from math import log, sqrt


def initialize_statistics(
    S: list[list[str]],
    A: dict[str, list[str]],
) -> dict[str, list[dict]]:
    """Create zeroed statistics for every stage-state-action tuple.

    The stored quantities are exactly those described in the study notes:
    N_h(s,a), N_h(s,a,s_next), and the sum of observed rewards. Statistics are
    attached to state-action-stage tuples, not to policies, so observations
    produced by different policies are pooled automatically.
    """
    H = len(S) - 1
    N = []
    N_next = []
    reward_sum = []

    for h in range(H):
        stage_N = {}
        stage_N_next = {}
        stage_reward_sum = {}

        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            stage_N[s] = {}
            stage_N_next[s] = {}
            stage_reward_sum[s] = {}

            for a in A[action_list_name]:
                stage_N[s][a] = 0
                stage_N_next[s][a] = {s_next: 0 for s_next in S[h + 1]}
                stage_reward_sum[s][a] = 0.0

        N.append(stage_N)
        N_next.append(stage_N_next)
        reward_sum.append(stage_reward_sum)

    return {"N": N, "N_next": N_next, "reward_sum": reward_sum}


def add_episode(
    statistics: dict[str, list[dict]],
    episode: list[dict[str, int | str | float]],
) -> None:
    """Add one observed episode to the shared statistics in place.

    Each step must contain the one-based stage ``h``, current state ``s``,
    physical action ``a``, observed ``reward``, and observed ``s_next``.
    """
    for step in episode:
        h = int(step["h"]) - 1
        s = str(step["s"])
        a = str(step["a"])
        s_next = str(step["s_next"])
        reward = float(step["reward"])

        try:
            statistics["N"][h][s][a] += 1
            statistics["N_next"][h][s][a][s_next] += 1
            statistics["reward_sum"][h][s][a] += reward
        except (IndexError, KeyError) as error:
            raise ValueError(
                f"invalid observation (h={h + 1}, s={s}, a={a}, s_next={s_next})"
            ) from error


def estimate_transitions_and_rewards(
    S: list[list[str]],
    A: dict[str, list[str]],
    statistics: dict[str, list[dict]],
    reward_bounds: tuple[float, float],
    delta: float = 0.05,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Calculate P_hat, r_hat and illustrative confidence sets C_P, C_r.

    For N_h(s,a) > 0:

        P_hat(s_next|s,a) = N_h(s,a,s_next) / N_h(s,a)
        r_hat(s,a) = reward_sum_h(s,a) / N_h(s,a)

    The fixed-sample Hoeffding radius from the notes is
    ``sqrt(log(2/delta)/(2*N))``. Probability intervals are clipped to [0,1].
    Reward intervals use the same radius scaled by the supplied reward range.

    If N_h(s,a) is zero, estimates are ``None`` and the confidence sets are
    fully plausible: [0,1] for every next-state probability and
    ``reward_bounds`` for the reward. These are illustrative fixed-sample
    intervals, not simultaneous guarantees for adaptive RL data collection.
    """
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1")

    reward_lower, reward_upper = reward_bounds
    if reward_lower > reward_upper:
        raise ValueError("reward_bounds must be ordered from lower to upper")

    H = len(S) - 1
    P_hat = []
    r_hat = []
    C_P = []
    C_r = []

    for h in range(H):
        stage_P_hat = {}
        stage_r_hat = {}
        stage_C_P = {}
        stage_C_r = {}

        for s in S[h]:
            action_list_name = s.replace("s_", "a_", 1)
            stage_P_hat[s] = {}
            stage_r_hat[s] = {}
            stage_C_P[s] = {}
            stage_C_r[s] = {}

            for a in A[action_list_name]:
                N_hsa = statistics["N"][h][s][a]

                if N_hsa == 0:
                    stage_P_hat[s][a] = {s_next: None for s_next in S[h + 1]}
                    stage_r_hat[s][a] = None
                    stage_C_P[s][a] = {
                        s_next: [0.0, 1.0] for s_next in S[h + 1]
                    }
                    stage_C_r[s][a] = [reward_lower, reward_upper]
                    continue

                radius = sqrt(log(2.0 / delta) / (2.0 * N_hsa))
                stage_P_hat[s][a] = {}
                stage_C_P[s][a] = {}

                for s_next in S[h + 1]:
                    probability = (
                        statistics["N_next"][h][s][a][s_next] / N_hsa
                    )
                    stage_P_hat[s][a][s_next] = probability
                    stage_C_P[s][a][s_next] = [
                        max(0.0, probability - radius),
                        min(1.0, probability + radius),
                    ]

                mean_reward = statistics["reward_sum"][h][s][a] / N_hsa
                reward_radius = (reward_upper - reward_lower) * radius
                stage_r_hat[s][a] = mean_reward
                stage_C_r[s][a] = [
                    max(reward_lower, mean_reward - reward_radius),
                    min(reward_upper, mean_reward + reward_radius),
                ]

        P_hat.append(stage_P_hat)
        r_hat.append(stage_r_hat)
        C_P.append(stage_C_P)
        C_r.append(stage_C_r)

    return P_hat, r_hat, C_P, C_r
