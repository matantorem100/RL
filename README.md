# Finite-Horizon MDP Research Repository

This repository is an executable research workspace for finite-horizon Markov
decision processes. It separates known-model baselines from the complete
optimistic-learning pipeline used when transitions and rewards are unknown.

## Repository map

```text
MDP/
├── backward_calculations/            # Known-MDP dynamic programming
│   ├── backward_value_function_calculation.py
│   ├── backward_best_policy_calculation.py
│   └── example.yaml
├── mdp_optimistic_learning/          # Unknown-MDP learning problem
│   ├── transition_and_reward_estimation.py
│   ├── confidence_set_planning.py    # Algorithm A
│   ├── bonus_based_planning.py       # Algorithm B
│   └── examples/
│       ├── confidence_set_example.yaml
│       └── bonus_example.yaml
└── mdp_policy_optimization/          # Known-MDP iterative optimization
    ├── natural_policy_gradient.py    # NPG
    ├── example.yaml
    └── README.md
```

## How the optimistic-learning components fit together

```text
episodes from the environment
             ↓
shared counts N_h(s,a), N_h(s,a,s') and reward sums
             ↓
P_hat, r_hat, C_P and C_r
             ↓
   ┌─────────┴─────────┐
   ↓                   ↓
Algorithm A         Algorithm B
optimize over       use P_hat, r_hat
C_P and C_r         plus H·beta_N
   └─────────┬─────────┘
             ↓
       executable policy pi_k
```

The estimator is shared by both planning approaches; it is not a separate
research problem. Algorithm A uses its confidence sets, while Algorithm B uses
its empirical model and visit counts.

## Known-MDP baselines

`MDP/backward_calculations` contains:

- Backward evaluation of a supplied policy.
- Bellman-optimal backward planning when `P` and `r` are known.

## Optimistic learning

`MDP/mdp_optimistic_learning` contains:

- Pooled transition/reward estimation across policies.
- Algorithm A: explicit optimization over plausible local models.
- Algorithm B: empirical Bellman backups with exploration bonuses.

Algorithm B assumes rewards in `[0,1]` because it clips each backup to the
maximum achievable remaining reward. Both confidence constructions are kept
replaceable so future research can use theorem-specific bounds.

## Policy optimization

`MDP/mdp_policy_optimization` contains iterative methods for optimizing a
stochastic policy in a known MDP. Tabular Natural Policy Gradient alternates
between backward evaluation of `Q^pi` and a normalized exponential policy
update. Its implementation keeps probabilities in log space for numerical
stability.

## Notation

- `s_ij`: state `i` at stage `j`.
- `a_ij`: list of actions available at `s_ij`.
- Python list index `h=0` represents mathematical stage `h=1`.

## Runnable examples

```bash
.venv/bin/python run_example.py
.venv/bin/python run_estimation_example.py
.venv/bin/python run_optimistic_example.py
.venv/bin/python run_bonus_example.py
.venv/bin/python run_npg_example.py
```

The default Hoeffding intervals are educational fixed-sample bounds, not a
claim of simultaneous validity under adaptive data collection.
