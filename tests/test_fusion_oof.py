"""No patient data is used by these evaluation protocol tests."""

import hashlib
import importlib
import json
from itertools import product
from pathlib import Path
import sys
import torch
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/stage4/cross_attention"))
evaluation = importlib.import_module("run_fusions")
stats = importlib.import_module("oof_stats")


class OOFTests(unittest.TestCase):
    def test_patient_order_and_no_duplicate_or_missing_rows(self):
        assemble = evaluation.assemble_oof
        np.testing.assert_array_equal(assemble([([2, 0], [3, 1]), ([1], [2])], 3), [1, 2, 3])
        for bad in [
            [([0], [1]), ([0, 1, 2], [1, 2, 3])],
            [([0, 0, 2], [1, 1, 3])], [([0, 1], [1, 2])],
            [([0, 1, 3], [1, 2, 3])], [([0, 1, 2], [1, np.nan, 3])],
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                assemble(bad, 3)

    def test_comparison_runs_every_locked_fold_and_separates_channels(self):
        target = np.arange(10, dtype=float)
        cohort = np.array(["pd_eeg"] * 5 + ["iowa"] * 5)
        folds = {i: (None, None, np.array([i-1, i+4])) for i in range(1, 6)}
        study = (None, None, target, folds, cohort)
        candidates = [{"channels": c, "method": m} for c in (7, 20) for m in ("gmu", "film")]
        plan = {"candidates": candidates, "folds": list(folds), "clinical_encoder": "age_sex",
                "budget": {"seed": 7}, "git_commit": "fixture", "source_sha256": {}}
        manifest = {**plan, "checkpoint_sha256": {}}
        with TemporaryDirectory() as temp:
            out = Path(temp)
            for c in candidates:
                for fold in folds:
                    relative = f"fold{fold}/{c['channels']}ch/{c['method']}/checkpoint.pt"
                    path = out / relative
                    path.parent.mkdir(parents=True)
                    torch.save({"method": c["method"],
                                "config": {"channels": c["channels"], "fold": fold,
                                           "seed": 7, "clinical_encoder": "age_sex"}}, path)
                    manifest["checkpoint_sha256"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            subjects = [{"subject_uid": f"fixture{i}"} for i in range(10)]
            def fake_predict(study, fold, checkpoint, device):
                rows = folds[fold][2]
                return rows, target[rows] + (checkpoint["method"] == "film"), {}

            completed_calls = []
            interrupted = False

            def interrupt_once(study, fold, checkpoint, device):
                nonlocal interrupted
                key = (fold, checkpoint["config"]["channels"], checkpoint["method"])
                if len(completed_calls) == 2 and not interrupted:
                    interrupted = True
                    raise RuntimeError("simulated OOF interruption")
                completed_calls.append(key)
                return fake_predict(study, fold, checkpoint, device)

            with patch.object(evaluation, "read_table", return_value=subjects), patch.object(
                evaluation, "evaluate_checkpoint", side_effect=interrupt_once
            ) as predict:
                corrupt = out / "fold5/20ch/film/checkpoint.pt"
                original = corrupt.read_bytes()
                corrupt.write_bytes(original + b"tamper")
                with self.assertRaisesRegex(ValueError, "Checkpoint SHA-256"):
                    evaluation.compare_oof(study, out, out, plan, manifest, "cpu")
                self.assertEqual(predict.call_count, 0)
                corrupt.write_bytes(original)
                with self.assertRaisesRegex(RuntimeError, "simulated OOF interruption"):
                    evaluation.compare_oof(study, out, out, plan, manifest, "cpu")
                self.assertEqual(predict.call_count, 3)
                self.assertFalse((out / "model_oof_test").exists())
                self.assertEqual(len(list((out / ".oof_progress").rglob("complete.json"))), 2)
                with self.assertRaisesRegex(FileExistsError, "use --resume"):
                    evaluation.compare_oof(study, out, out, plan, manifest, "cpu")
                with patch.object(stats, "summarize", side_effect=RuntimeError("report failure")):
                    with self.assertRaisesRegex(RuntimeError, "report failure"):
                        evaluation.compare_oof(study, out, out, plan, manifest, "cpu", resume=True)
                self.assertFalse((out / "model_oof_test").exists())
                self.assertEqual(len(list((out / ".oof_progress").rglob("complete.json"))), 20)
                evaluation.compare_oof(study, out, out, plan, manifest, "cpu", resume=True)
                self.assertEqual(len(completed_calls), 20)
                self.assertEqual(len(set(completed_calls)), 20)
                self.assertEqual(predict.call_count, 21)
                with self.assertRaises(FileExistsError):
                    evaluation.compare_oof(study, out, out, plan, manifest, "cpu")
                self.assertEqual(predict.call_count, 21)
            report = json.loads((out / "model_oof_test/report.json").read_text())
            for channel in ("7ch", "20ch"):
                group = report["channels"][channel]["all"]
                self.assertEqual(set(group["models"]), {"gmu", "film"})
                self.assertEqual(group["paired"][0]["mae_difference"], -1)
                lines = (out / f"model_oof_test/{channel}_gmu.csv").read_text().splitlines()
                self.assertEqual([line.split(",")[0] for line in lines[1:]],
                                 [row["subject_uid"] for row in subjects])

    def test_wilcoxon_including_zero_and_tied_ranks(self):
        self.assertEqual(stats.wilcoxon([0, 0])["p"], 1.0)
        self.assertEqual(stats.wilcoxon([1, 2, 3])["p"], 0.25)
        ranks = np.array([1.5, 1.5, 3.0, 4.0])
        observed = abs(np.dot(ranks, [1, -1, 1, 1]))
        exact = np.mean([abs(np.dot(ranks, signs)) >= observed
                         for signs in product((-1, 1), repeat=4)])
        result = stats.wilcoxon([1, -1, 2, 3, 0])
        self.assertEqual(result["n_nonzero"], 4)
        self.assertEqual(result["p"], exact)

    def test_holm_and_bootstrap(self):
        np.testing.assert_allclose(stats.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
        self.assertEqual(stats.bootstrap_mean([2, 2, 2]), [2, 2])
        self.assertEqual(stats.bootstrap_mean([1, 2, 3], seed=21),
                         stats.bootstrap_mean([1, 2, 3], seed=21))

    def test_aligned_cohort_metrics_and_paired_difference(self):
        target = np.array([10, 12, 18, 20], dtype=float)
        cohort = ["pd_eeg", "pd_eeg", "iowa", "iowa"]
        predicted = {"a": target + 1, "b": target + 3}
        result = stats.summarize(target, cohort, predicted, draws=100)
        for key, count in (("all", 4), ("pd_eeg", 2), ("iowa", 2)):
            self.assertEqual(result[key]["models"]["a"]["n"], count)
            self.assertEqual(result[key]["models"]["a"]["mae"], 1)
            pair = result[key]["paired"][0]
            self.assertEqual(pair["mae_difference"], -2)
            self.assertEqual(pair["bootstrap_ci95"], [-2, -2])
        with self.assertRaises(ValueError):
            stats.summarize(target, cohort, {"a": target[:-1]})


if __name__ == "__main__":
    unittest.main()
