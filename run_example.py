"""Edit this file to create and run a finite-horizon example."""

from backward_policy_evaluation import backward_policy_evaluation


# Set this to False if you only want the final result.
DEBUG = True

# transitions[h][state][action] is a probability distribution over next states.
transitions = [
    {
        "start": {
            "risky": {"success": 0.5, "failure": 0.5},
            "safe": {"steady": 1.0},
        }
    },
    {
        "success": {"finish": {"terminal": 1.0}},
        "failure": {"finish": {"terminal": 1.0}},
        "steady": {"finish": {"terminal": 1.0}},
    },
]

# rewards[h][state][action] is the immediate reward.
rewards = [
    {"start": {"risky": 0.0, "safe": 1.0}},
    {
        "success": {"finish": 12.0},
        "failure": {"finish": -5.0},
        "steady": {"finish": 4.0},
    },
]

# This is the fixed policy being evaluated.
# Change "risky" to "safe" to evaluate the other first-stage action.
policy = [
    {"start": "risky"},
    {
        "success": "finish",
        "failure": "finish",
        "steady": "finish",
    },
]

terminal_states = ["terminal"]

values = backward_policy_evaluation(
    transitions=transitions,
    rewards=rewards,
    policy=policy,
    terminal_states=terminal_states,
    debug=DEBUG,
)

print("\nValues:")
for stage, stage_values in enumerate(values, start=1):
    print(f"stage {stage}: {stage_values}")
