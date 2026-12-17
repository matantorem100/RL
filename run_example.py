"""Load the YAML example and run backward policy evaluation."""

from pathlib import Path

import yaml

from backward_policy_evaluation import backward_policy_evaluation


example_file = Path(__file__).with_name("example.yaml")
with example_file.open(encoding="utf-8") as file:
    example = yaml.safe_load(file)

values = backward_policy_evaluation(
    P=example["P"],
    r=example["r"],
    pi=example["pi"],
    S_terminal=example["S_terminal"],
    debug=example["debug"],
)

print("\nV^pi:")
for h, V_h in enumerate(values, start=1):
    print(f"V_{h}: {V_h}")
