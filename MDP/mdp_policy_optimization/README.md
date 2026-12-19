# MDP Policy Optimization

This folder contains iterative policy-optimization methods for known
finite-horizon MDPs.

`natural_policy_gradient.py` implements tabular NPG. It begins with uniform,
stage-dependent action distributions, evaluates each stochastic policy by
backward Bellman recursion, and applies the normalized exponential update.

This differs from `backward_calculations`: Bellman optimal planning maximizes
over actions in one backward pass, whereas NPG approaches a good policy through
successive stochastic-policy updates.
