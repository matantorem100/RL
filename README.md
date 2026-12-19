# Finite-Horizon MDP Research Repository

This repository is an executable research workspace for finite-horizon Markov
decision processes. Reusable Bellman equations are separated from complete
policy-optimization and optimistic-learning algorithms.

## Repository map

```text
MDP/
├── bellman_equations/                 # Shared mathematical operators
│   ├── policy_evaluation.py
│   ├── optimality.py
│   ├── confidence_set.py
│   ├── bonus.py
│   └── README.md
├── policy_optimization/               # Known P and r
│   ├── backward_dynamic_programming.py
│   ├── natural_policy_gradient.py
│   ├── example.yaml
│   └── README.md
└── optimistic_learning/               # Unknown P and r
    ├── transition_and_reward_estimation.py
    ├── confidence_set_planning.py      # Algorithm A
    ├── bonus_based_planning.py         # Algorithm B
    ├── examples/
    │   ├── confidence_set_example.yaml
    │   └── bonus_example.yaml
    └── README.md
```

## Dependency structure

```text
                    bellman_equations
                    ↙               ↘
        policy_optimization      optimistic_learning
        known P and r            estimated P and r
```

The Bellman modules contain local backups and fixed-policy evaluation. Complete
algorithms import those definitions instead of duplicating their mathematics.

## Bellman equations

- Deterministic and stochastic policy evaluation.
- Known-model Bellman optimality.
- Optimistic backup over reward and transition confidence sets.
- Empirical backup with an exploration bonus and remaining-return clipping.

## Policy optimization

- Backward dynamic programming computes an optimal deterministic policy in one
  backward pass.
- Natural Policy Gradient repeatedly evaluates a stochastic policy and applies
  a normalized exponential update.

## Optimistic learning

Episodes are pooled into visit counts, transition counts, and reward sums. The
estimator produces `P_hat`, `r_hat`, `C_P`, and `C_r`. Algorithm A plans over
the confidence sets; Algorithm B uses the empirical model and `H * beta_N`.

## Notation

- `s_ij`: state `i` at stage `j`.
- `a_ij`: list of actions available at `s_ij`.
- Python list index `h=0` represents mathematical stage `h=1`.

## Runnable examples

```bash
.venv/bin/python run_example.py
.venv/bin/python run_npg_example.py
.venv/bin/python run_estimation_example.py
.venv/bin/python run_optimistic_example.py
.venv/bin/python run_bonus_example.py
```

Default Hoeffding intervals are educational fixed-sample bounds, not a claim
of simultaneous validity under adaptive data collection.
