"""Dependency-light sweep tests: no Drake or qsim required."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, filename, dependencies):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
    return module


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.free = types.SimpleNamespace(
            NQ=12, CFG=dict(mpc_steps=2, w_posture=0.1,
                            w_posture_terminal_scale=2.0))
        self.sweep = load_module("sweep_test", "sweep_free_refs.py", {"run_free": self.free})

    def test_ball_moves_without_moving_hand(self):
        initial = np.arange(19, dtype=float)
        cases = list(self.sweep.physical_cases(
            initial, [0.1, 0.5], [0.2, 1.0], [[0, 0, 0], [0, 0, 0.01]]))
        self.assertEqual(len(cases), 8)
        moved = cases[1][-1]
        np.testing.assert_array_equal(moved[:16], initial[:16])
        np.testing.assert_allclose(moved[16:], initial[16:] + [0, 0, 0.01])
        np.testing.assert_array_equal(initial, np.arange(19))

    def test_stage_sweep_holds_terminal_fixed(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["sweep", "--w-posture", "0", "0.5",
                                        "--dry-run"]), contextlib.redirect_stdout(output):
            self.sweep.main()
        self.assertIn("2 MPC runs", output.getvalue())
        self.assertEqual(output.getvalue().count("w_posture_terminal=0.2"), 2)

    def test_reject_mixed_axes_and_random_references(self):
        for flags in (["--w-posture", "0.5", "--ball-offset", "0", "0", "0.01"],
                      ["--w-posture-terminal", "1", "--seeds", "2"],
                      ["--ball-offset", "0", "0", "0.01", "--amplitudes", "0.02"]):
            with self.subTest(flags=flags), patch.object(sys, "argv", ["sweep", *flags]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                self.sweep.main()
            self.assertEqual(error.exception.code, 2)

    def test_default_reference_sweep_unchanged(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["sweep", "--dry-run"]), \
                contextlib.redirect_stdout(output):
            self.sweep.main()
        self.assertIn("9 MPC runs", output.getvalue())

    def test_saved_conditions_and_state(self):
        initial = np.zeros(19)
        self.free.setup = lambda: ({}, None, initial)
        self.free.make_problem = lambda files: (None, (-np.ones(12), np.ones(12)))
        self.free.run_mpc = lambda files, x0, **kwargs: {"x": x0[None, :]}
        self.sweep.metrics = lambda *args: {}
        self.sweep.plot_case = lambda *args: None
        original = self.free.CFG.copy()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "sweep"
            with patch.object(sys, "argv", ["sweep", "--output", str(target),
                                            "--ball-offset", "0", "0", "0.01"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.sweep.main()
            with np.load(next(target.glob("*.npz"))) as saved:
                self.assertEqual(saved["x0"][18], 0.01)
                self.assertEqual(saved["w_posture_terminal"], 0.2)
                self.assertEqual(json.loads(str(saved["config_json"]))["w_posture"], 0.1)
                np.testing.assert_array_equal(saved["q_r_ref"], initial[:12])
                np.testing.assert_array_equal(saved["reference_offset"], np.zeros(12))
            self.assertEqual(len(json.loads((target / "config.json").read_text())["conditions"]), 1)
        self.assertEqual(self.free.CFG, original)

    def test_absolute_terminal_weight_and_legacy_fallback(self):
        module = load_module("mpc_test", "mpc.py", {
            "ccp": types.ModuleType("ccp"), "scene": types.SimpleNamespace(NU=12)})
        cfg = dict(w_obj=1.0, w_posture=0.5, w_u=1.0, w_posture_terminal_scale=3)
        x = np.r_[np.ones(12), 0.0]
        args = (np.zeros(12), np.zeros((2, 1)))
        legacy = module.make_costs(cfg, *args)(x, None, 1, terminal=True)[0]
        self.assertEqual(legacy, 18)
        cfg.update(w_posture=0.0, w_posture_terminal=2.0)
        absolute = module.make_costs(cfg, *args)(x, None, 1, terminal=True)[0]
        self.assertEqual(absolute, 24)


if __name__ == "__main__":
    unittest.main()
