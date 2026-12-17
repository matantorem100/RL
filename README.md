# Backward policy evaluation

This project implements finite-horizon **policy evaluation** with backward
dynamic programming. Given a known transition model, rewards, horizon, and a
fixed Markov policy, it computes

```text
V_h(s) = r(s, pi_h(s)) + sum_s' P(s' | s, pi_h(s)) V_{h+1}(s')
```

starting from the terminal values at stage `H + 1` and working back to stage
1. It evaluates the supplied policy; it does not search for an optimal policy.

The implementation uses only the Python standard library and supports Python
3.10 or newer.

## Run an example

From the repository root:

```bash
python3 -m backward_policy_evaluation examples/simple_chain.json
```

To see each Bellman backup as it happens:

```bash
python3 -m backward_policy_evaluation examples/risky_choice.json --trace
```

The trace goes to stderr, while the computed stage values remain valid JSON on
stdout. The `risky_choice.json` example includes both `risky` and `safe`
actions. Change the first policy action from `risky` to `safe` and rerun it to
compare their values.

## JSON configuration

Each list position represents one stage. Position `0` is mathematical stage 1.

```json
{
  "transitions": [
    {"state": {"action": {"next_state": 1.0}}}
  ],
  "rewards": [
    {"state": {"action": 5.0}}
  ],
  "policy": [
    {"state": "action"}
  ],
  "terminal_values": {
    "next_state": 0.0
  },
  "probability_tolerance": 1e-9
}
```

- `transitions`, `rewards`, and `policy` must have the same number of stages.
- Transition probabilities for each action selected by the policy must sum to
  1 and cannot be negative.
- `terminal_values` is optional. If omitted, all reached terminal states have
  value zero.
- `probability_tolerance` is optional and controls the sum-to-one check.

## Use it from Python

```python
from backward_policy_evaluation import backward_policy_evaluation

values = backward_policy_evaluation(
    transitions=[{"s": {"go": {"terminal": 1.0}}}],
    rewards=[{"s": {"go": 5.0}}],
    policy=[{"s": "go"}],
    trace=print,
)

print(values)  # [{"s": 5.0}, {"terminal": 0.0}]
```

The returned list contains `H + 1` dictionaries: one for each decision stage
and one for the terminal stage.

## Debug in PyCharm

Create a Python run/debug configuration with:

- **Module name:** `backward_policy_evaluation`
- **Parameters:** `examples/risky_choice.json --trace`
- **Working directory:** this repository root

A useful breakpoint is the backward loop in
`backward_policy_evaluation/evaluator.py`. Inspect `stage_index`, `state`,
`action`, `immediate_reward`, `distribution`, and `expected_next_value`.

## Run the tests

```bash
python3 -m unittest discover -s tests -v
```
