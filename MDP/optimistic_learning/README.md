# Optimistic Learning

This folder contains the unknown-MDP learning pipeline:

1. Estimate `P_hat`, `r_hat`, counts, and confidence sets from episodes.
2. Plan with Algorithm A (explicit confidence-set optimization) or Algorithm B
   (empirical Bellman backups plus bonuses).
3. Execute the resulting physical policy and add the episode to shared data.

Both planners import their local backups from `MDP/bellman_equations`.
