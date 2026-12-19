# Policy Optimization

This folder contains iterative policy-optimization methods for known
finite-horizon MDPs.

`natural_policy_gradient.py` implements tabular NPG. It begins with uniform,
stage-dependent action distributions, evaluates each stochastic policy by
backward Bellman recursion, and applies the normalized exponential update.

`backward_dynamic_programming.py` obtains an optimal deterministic policy in a
single backward pass. NPG approaches a good stochastic policy through repeated
updates. Both reuse operators from `MDP/bellman_equations`.
