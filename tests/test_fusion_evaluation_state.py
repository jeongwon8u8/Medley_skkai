"""Failure-injection tests for resumable validation and OOF publication."""

import importlib
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/stage4/cross_attention"))
evaluation = importlib.import_module("run_fusions")
state = importlib.import_module("evaluation_state")


class EvaluationStateTests(unittest.TestCase):
    def test_git_rejects_modified_deleted_and_untracked_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)

            def git(*args):
                return subprocess.run(["git", *args], cwd=root, check=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            git("init")
            source = root / "source.py"
            source.write_text("pass\n")
            git("add", "source.py")
            git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "test")
            original = state.code_identity(root, ("source.py",))
            self.assertEqual(original["code_sha256"]["source.py"], state.sha256(source))
            for mutation in (
                lambda: source.write_text("raise ValueError\n"),
                source.unlink,
                lambda: (root / "untracked").touch(),
            ):
                mutation()
                with self.assertRaisesRegex(ValueError, "clean"):
                    state.code_identity(root, ("source.py",))
                git("restore", "source.py")
            (root / "untracked").unlink()
            self.assertEqual(state.code_identity(root, ("source.py",)), original)

    def test_identity_rejects_code_input_and_git_changes(self):
        identity = {"git_commit": "ref", "code_sha256": {"file.py": "source"}}
        inputs = {"cache": ["input"]}
        locked = {**identity, "source_sha256": inputs}
        evaluation.verify_identity(locked, identity, inputs)
        for modified, files, error in [
            ({**identity, "code_sha256": {"file.py": "changed"}}, inputs, "Source SHA-256"),
            (identity, {"cache": ["changed"]}, "Input SHA-256"),
            ({**identity, "git_commit": "different"}, inputs, "Git commit"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                evaluation.verify_identity(locked, modified, files)

    def test_validation_resume_only_reuses_verified_complete_units(self):
        plan = {"folds": [1, 2, 3], "budget": {"seed": 7}, "clinical_encoder": "age_sex",
                "candidates": [{"channels": 7, "method": "gmu"}], "git_commit": "ref",
                "code_sha256": {"x": "source"}, "source_sha256": {"x": ["data"]}}
        with TemporaryDirectory() as temp:
            out = Path(temp)
            calls = []

            def fit(method, config, x, train, val, y, folder):
                fold = config["fold"]
                calls.append(fold)
                (folder / "checkpoint.pt").write_bytes(b"fixture")
                if calls == [1, 2]:
                    raise RuntimeError("interrupted")
                summary = {"validation": {"mae": 1.0}, "trainable_parameters": 5}
                state.save_json(folder / "validation.json", summary)
                return summary

            with patch.object(evaluation, "inputs", return_value=(None, (None, None, None), None, None)), patch.object(
                evaluation, "train_candidate", side_effect=fit
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    evaluation.validate_run(None, out, plan, "cpu")
                self.assertTrue((out / "fold1/7ch/gmu/complete.json").exists())
                self.assertFalse((out / "fold2/7ch/gmu").exists())
                self.assertFalse((out / "validation_lock.json").exists())
                with self.assertRaisesRegex(ValueError, "Validation plan"):
                    evaluation.validate_run(None, out, {**plan, "budget": {"seed": 1}}, "cpu", resume=True)
                evaluation.validate_run(None, out, plan, "cpu", resume=True)
                self.assertEqual(calls, [1, 2, 2, 3])
                self.assertTrue((out / "validation_lock.json").exists())
                (out / "fold1/7ch/gmu/validation.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "Artifact SHA-256"):
                    evaluation.validate_run(None, out, plan, "cpu", resume=True)
                self.assertEqual(calls, [1, 2, 2, 3])

    def test_checkpoint_weight_is_selected_on_validation_and_fixed_in_test(self):
        model = evaluation.make_model("prediction_weighted",
                                      {**evaluation.BUDGET, "channels": 7}, "cpu")
        with torch.no_grad():
            model.eeg_head.weight.zero_()
            model.eeg_head.bias.fill_(1)
            model.clinical_head.weight.zero_()
            model.clinical_head.bias.zero_()
            eeg, clinical = torch.zeros(3, 7, 128), torch.zeros(3, 2)
            y = torch.tensor([0.35, 0.35, 0.0])
            _, _ = evaluation.predict(model, (eeg, clinical, y), [0, 1],
                                      "prediction_weighted", calibrate=True, y=y)
            self.assertAlmostEqual(float(model.eeg_weight), 0.35)
            config = {**evaluation.BUDGET, "channels": 7}
            checkpoint = {"method": "prediction_weighted", "config": config,
                          "state_dict": model.state_dict(), "eeg_weight": float(model.eeg_weight)}
            data = ({7: eeg.numpy()}, clinical.numpy(), y.numpy(),
                    {1: (np.array([0]), np.array([1]), np.array([2]))}, None)
            _, predicted, _ = evaluation.evaluate_checkpoint(data, 1, checkpoint, "cpu")
            np.testing.assert_allclose(predicted, [0.35])


if __name__ == "__main__":
    unittest.main()
