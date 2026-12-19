# Optimistic Learning Pipeline

This folder contains the components for learning and planning when the true
finite-horizon MDP is unknown.

1. `transition_and_reward_estimation.py` pools episode observations and
   produces `P_hat`, `r_hat`, `C_P`, and `C_r`.
2. `confidence_set_planning.py` implements Algorithm A by optimizing directly
   over `C_P` and `C_r`.
3. `bonus_based_planning.py` implements Algorithm B using `P_hat`, `r_hat`,
   visit counts, and the bonus `H * beta_N`.

Both planners output a physical policy to execute for one episode. The new
episode is then added to the shared estimator before planning again.
