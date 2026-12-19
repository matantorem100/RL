# Bellman Equations

This folder contains reusable Bellman operators rather than complete research
algorithms:

- `policy_evaluation.py`: deterministic and stochastic policy evaluation.
- `optimality.py`: known-model maximization over actions.
- `confidence_set.py`: maximization over plausible rewards and transitions.
- `bonus.py`: empirical backup plus an exploration bonus and clipping.

Policy-optimization and optimistic-learning algorithms import these operators,
so the mathematical backups have a single implementation.
