import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.summarize_random_split_sweep import _holm_adjust, summarize
from scripts.plot_random_split_sweep import plot_results


class RandomSplitSummaryTests(unittest.TestCase):
    def test_holm_adjustment_is_monotonic_in_ranked_p_values(self) -> None:
        adjusted = _holm_adjust(np.array([0.01, 0.04, 0.03]))
        self.assertTrue(np.allclose(adjusted, [0.03, 0.06, 0.06]))

    def test_writes_metrics_and_validation_test_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            prediction_dir = root / "predictions" / "split_seed_42" / "preds"
            prediction_dir.mkdir(parents=True)
            for split in ("val", "test"):
                rows = []
                for race in ("white", "black", "asian"):
                    for label in (0, 1):
                        for index in range(10):
                            rows.append(
                                {
                                    "filename": f"{race}_{label}_{index}.npz",
                                    "label": label,
                                    "race": race,
                                    "prob": 0.2 if label == 0 else 0.8,
                                }
                            )
                pd.DataFrame(rows).to_csv(
                    prediction_dir / f"late_rnflt+tab_seed0_{split}.csv", index=False
                )

            metrics_path, gaps_path = summarize(
                root / "predictions",
                root / "output",
                n_boot=20,
            )
            metrics = pd.read_csv(metrics_path)
            gaps = pd.read_csv(gaps_path)
            split_summary = pd.read_csv(
                root / "output" / "random_split_fusion_split_summary.csv"
            )
            race_gaps = pd.read_csv(
                root / "output" / "random_split_fusion_race_gaps.csv"
            )
            summary = pd.read_csv(root / "output" / "random_split_fusion_summary.csv")

            self.assertEqual(len(metrics), 8)
            self.assertEqual(len(gaps), 4)
            self.assertEqual(len(split_summary), 4)
            self.assertEqual(len(race_gaps), 2)
            self.assertEqual(len(summary), 4)
            self.assertTrue(np.allclose(gaps["Test_minus_Validation_AUROC"], 0))
            self.assertTrue(
                (metrics["AUROC_CI_95_Lower"] <= metrics["AUROC_CI_95_Upper"]).all()
            )
            self.assertTrue(np.allclose(gaps["Gap_p_bootstrap"], 1))
            self.assertTrue(gaps["Gap_significant_holm_0p05"].isin([True, False]).all())
            figures = plot_results(root / "output", root / "output" / "figures")
            self.assertEqual(len(figures), 10)
            self.assertTrue(all(path.stat().st_size > 0 for path in figures))


if __name__ == "__main__":
    unittest.main()
