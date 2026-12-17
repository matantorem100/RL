import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from backward_policy_evaluation.cli import main


class CommandLineTests(unittest.TestCase):
    def test_runs_json_example(self) -> None:
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            exit_code = main(["examples/simple_chain.json"])

        result = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(result["stage_values"][0]["values"], {"start": 6.0})
        self.assertEqual(result["stage_values"][-1]["stage"], 4)

    def test_trace_is_written_to_stderr(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):
            exit_code = main(["examples/risky_choice.json", "--trace"])

        self.assertEqual(exit_code, 0)
        self.assertIn("[trace] stage 1", stderr.getvalue())
        self.assertAlmostEqual(
            json.loads(stdout.getvalue())["stage_values"][0]["values"]["start"],
            3.5,
        )


if __name__ == "__main__":
    unittest.main()
