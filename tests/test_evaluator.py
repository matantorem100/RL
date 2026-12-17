import unittest

from backward_policy_evaluation import backward_policy_evaluation


class BackwardPolicyEvaluationTests(unittest.TestCase):
    def test_deterministic_chain(self) -> None:
        transitions = [
            {"start": {"continue": {"middle": 1.0}}},
            {"middle": {"continue": {"end": 1.0}}},
            {"end": {"finish": {"terminal": 1.0}}},
        ]
        rewards = [
            {"start": {"continue": 1.0}},
            {"middle": {"continue": 2.0}},
            {"end": {"finish": 3.0}},
        ]
        policy = [
            {"start": "continue"},
            {"middle": "continue"},
            {"end": "finish"},
        ]

        values = backward_policy_evaluation(transitions, rewards, policy)

        self.assertEqual(
            values,
            [
                {"start": 6.0},
                {"middle": 5.0},
                {"end": 3.0},
                {"terminal": 0.0},
            ],
        )

    def test_stochastic_transition(self) -> None:
        transitions = [
            {"start": {"gamble": {"good": 0.25, "bad": 0.75}}},
            {
                "good": {"cash_out": {"terminal": 1.0}},
                "bad": {"cash_out": {"terminal": 1.0}},
            },
        ]
        rewards = [
            {"start": {"gamble": 2.0}},
            {
                "good": {"cash_out": 10.0},
                "bad": {"cash_out": -2.0},
            },
        ]
        policy = [
            {"start": "gamble"},
            {"good": "cash_out", "bad": "cash_out"},
        ]

        values = backward_policy_evaluation(transitions, rewards, policy)

        self.assertEqual(values[1], {"good": 10.0, "bad": -2.0})
        self.assertAlmostEqual(values[0]["start"], 3.0)

    def test_nonzero_terminal_value(self) -> None:
        values = backward_policy_evaluation(
            transitions=[{"state": {"act": {"terminal": 1.0}}}],
            rewards=[{"state": {"act": 1.0}}],
            policy=[{"state": "act"}],
            terminal_values={"terminal": 4.0},
        )

        self.assertEqual(values, [{"state": 5.0}, {"terminal": 4.0}])

    def test_rejects_probabilities_that_do_not_sum_to_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "probabilities sum to 0.8"):
            backward_policy_evaluation(
                transitions=[{"state": {"act": {"terminal": 0.8}}}],
                rewards=[{"state": {"act": 0.0}}],
                policy=[{"state": "act"}],
            )

    def test_rejects_unavailable_next_stage_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "values are unavailable"):
            backward_policy_evaluation(
                transitions=[
                    {"first": {"act": {"missing": 1.0}}},
                    {"second": {"act": {"terminal": 1.0}}},
                ],
                rewards=[
                    {"first": {"act": 0.0}},
                    {"second": {"act": 0.0}},
                ],
                policy=[{"first": "act"}, {"second": "act"}],
            )

    def test_emits_one_trace_line_per_backup(self) -> None:
        trace_lines: list[str] = []

        backward_policy_evaluation(
            transitions=[{"state": {"act": {"terminal": 1.0}}}],
            rewards=[{"state": {"act": 7.0}}],
            policy=[{"state": "act"}],
            trace=trace_lines.append,
        )

        self.assertEqual(len(trace_lines), 1)
        self.assertIn("V('state')", trace_lines[0])
        self.assertIn("= 7", trace_lines[0])


if __name__ == "__main__":
    unittest.main()
