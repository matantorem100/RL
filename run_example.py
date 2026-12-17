"""Load the YAML example and run backward policy evaluation."""

from pathlib import Path

import yaml

from backward_policy_evaluation import backward_policy_evaluation


example_file = Path(__file__).with_name("example.yaml")
with example_file.open(encoding="utf-8") as file:
    example = yaml.safe_load(file)

values = backward_policy_evaluation(
    transitions=example["transitions"],
    rewards=example["rewards"],
    policy=example["policy"],
    terminal_states=example["terminal_states"],
    debug=example["debug"],
)

print("\nValues:")
for stage, stage_values in enumerate(values, start=1):
    print(f"stage {stage}: {stage_values}")
