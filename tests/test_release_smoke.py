"""Offline release checks using synthetic images and responses."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from twi.config import CONFIG_DIR, load_all, load_yaml, model_config
from twi.rl.credit import routed_advantages, token_spans
from twi.rl.reward import reward_config_for_variant, score_detailed


REPO = Path(__file__).resolve().parents[1]


class ReleaseSmokeTests(unittest.TestCase):
    def test_current_and_legacy_variant_names(self):
        config = load_yaml(CONFIG_DIR / "rl.yaml")
        for current, legacy in (
            ("medtrace", "fgrl"),
            ("medtrace_next", "fgrl_m3mf"),
        ):
            with self.subTest(current=current):
                self.assertEqual(
                    reward_config_for_variant(config, current),
                    reward_config_for_variant(config, legacy),
                )
        models = load_all(CONFIG_DIR)
        self.assertEqual(model_config(models, "medtrace")["base_url"],
                         model_config(models, "rl-fgrl")["base_url"])
        self.assertEqual(model_config(models, "rl-fgrl")["served_name"], "rl-fgrl")
        self.assertEqual(set(config["variants"]), {"medtrace", "medtrace_next"})
        with self.assertRaises(ValueError):
            reward_config_for_variant(config, "medtrace_unknown")

    def test_equal_answers_can_earn_different_observation_credit(self):
        config = reward_config_for_variant(load_yaml(CONFIG_DIR / "rl.yaml"), "medtrace")
        pieces = [
            ["<obs img=1>circle</obs>", "<obs img=2>square</obs>", "<answer>A</answer>"],
            ["<obs img=1>circle</obs>", "<obs img=2>circle</obs>", "<answer>A</answer>"],
        ]
        truth = {"frames": ["circle", "square"], "label_set": ["circle", "square"]}
        extra = {"truth_json": json.dumps(truth), "n_images": 2, "options": {"A": "yes", "B": "no"}}
        results, terms = score_detailed(
            ["\n".join(item) for item in pieces], ["A", "A"], [extra, extra], config,
        )
        self.assertEqual([record["acc"] for record in results], [1.0, 1.0])
        self.assertEqual([record["frame_acc"] for record in results], [1.0, 0.5])
        advantages = routed_advantages(
            terms, [token_spans(item) for item in pieces], ["sample", "sample"], [3, 3], whiten=False,
        )
        np.testing.assert_allclose(advantages, [[0, config.w_frame, 0], [0, -config.w_frame, 0]])

    def test_medframeqa_cli_runs_offline_with_mock_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (16, 16), "blue").save(root / "frame.png")
            fixture = [{
                "question_id": "synthetic-1", "question": "What colour is the frame?",
                "options": ["blue", "red"], "correct_answer": "A", "image_path": ["frame.png"],
            }]
            (root / "fixture.json").write_text(json.dumps(fixture), encoding="utf-8")
            env = dict(MEDFRAMEQA_ROOT=str(root), MEDFRAMEQA_REPO=str(root / "unused"),
                       TWI_CONFIG_DIR=str(CONFIG_DIR), TWI_RUNS=str(root / "runs"))
            script = REPO / "scripts/run.py"
            argv = [str(script), "--bench", "medframeqa", "--model", "mock", "--method", "obs_answer",
                    "--concurrency", "1", "--allow-fallback-prompts"]
            with patch.dict(os.environ, env), patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path[:]):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    runpy.run_path(str(script), run_name="__main__")
            run = root / "runs/medframeqa/mock/obs_answer.jsonl"
            record = json.loads(run.read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "success", record)
            self.assertEqual(record["pred_answer"], "A")
            self.assertTrue(record["trace"]["format_ok"])


if __name__ == "__main__":
    unittest.main()
