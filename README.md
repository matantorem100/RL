# Finite-Horizon MDP Research Repository

This repository is a small, executable research workspace for finite-horizon
Markov decision processes. Mathematical notation is kept close to the lecture
algorithms, while examples remain directly runnable in PyCharm.

## Repository map

```text
MDP/
├── backward/
│   ├── backward_value_function_calculation.py
│   ├── backward_best_policy_calculation.py
│   └── example.yaml
├── transitions_and_reward_estimations/
│   └── estimate_transitions_and_rewards.py
└── optimistic_planning/
    ├── bonus_based_backward_planning.py
    └── example.yaml
```

### `MDP/backward`

- Fixed-policy backward value calculation.
- Bellman-optimal planning for a known model.
- Algorithm A: optimistic planning over reward and transition confidence sets.

### `MDP/transitions_and_reward_estimations`

- Shared visit counts `N_h(s,a)` and transition counts `N_h(s,a,s_next)`.
- Empirical estimates `P_hat` and `r_hat`.
- Illustrative fixed-sample confidence intervals `C_P` and `C_r`.

### `MDP/optimistic_planning`

- Algorithm B: empirical Bellman planning with the bonus `H * beta_N`.
- Backups are clipped to the maximum remaining return for rewards in `[0,1]`.
- A custom confidence-radius function can be supplied for future research.

## Notation

- `s_ij`: state `i` at stage `j`.
- `a_ij`: list of actions available at `s_ij`.
- Lists use Python index `h=0` for mathematical stage `h=1`.

## Runnable examples

```bash
.venv/bin/python run_example.py
.venv/bin/python run_optimistic_example.py
.venv/bin/python run_estimation_example.py
.venv/bin/python run_bonus_example.py
```

The Hoeffding intervals in the examples are educational fixed-sample bounds.
They are not claimed to provide simultaneous guarantees for adaptive episodes;
the planning APIs are designed so a theorem-specific confidence construction
can replace them later.
