import unittest
from unittest.mock import patch

from agent import app, read_request
from simulation import simulate


class SweepTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(read_request("2400 MHz patch on FR-4"), read_request("2.4 GHz FR4 patch"))

    def test_bad_inputs(self):
        for prompt in [
            "patch on FR4",
            "2.4 GHz patch",
            "-2 GHz FR4 patch",
            "8 GHz FR4 patch",
            "2,4 GHz FR4 patch",
            "2 or 3 GHz patch on FR4",
            "2.4 GHz dipole on FR4",
        ]:
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                read_request(prompt)

    def test_minimum_is_not_target(self):
        setup = read_request("FR4 patch 2.4 GHz")
        v = simulate(setup)
        self.assertAlmostEqual(v["best_ghz"], 2.448)
        self.assertAlmostEqual(v["s11_min_db"], -20.83, places=2)
        self.assertFalse(v["target_pass"])
        self.assertTrue(simulate(setup, offset_pct=0)["target_pass"])

    @patch("agent.chat")
    def test_tool_protocol(self, mock):
        request = "FR4 patch 2.4 GHz"
        call = {"name": "run_sweep", "arguments": read_request(request).model_dump()}
        mock.side_effect = [
            {"role": "assistant", "tool_calls": [{"function": call}]},
            {"content": "Example"},
        ]
        state = app.invoke({"request": request, "llm": True})
        self.assertEqual(state["commentary"], "Example")
        self.assertEqual(mock.call_args.args[0][-2]["role"], "tool")

    @patch("agent.chat")
    def test_wrong_model_frequency(self, mock):
        mock.return_value = {
            "tool_calls": [
                {
                    "function": {
                        "name": "run_sweep",
                        "arguments": read_request("FR4 patch 5 GHz").model_dump(),
                    }
                }
            ]
        }
        with self.assertRaises(ValueError):
            app.invoke({"request": "2.4 GHz patch on FR4", "llm": True})
