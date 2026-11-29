import unittest

import numpy as np
import pandas as pd

from evaluation.mlp_3d_cnn_fusion import RESULT_COLUMNS, _summarize_metrics


class FusionSummaryTests(unittest.TestCase):
    def test_summary_rows_match_csv_schema_and_group_counts(self) -> None:
        labels = np.tile(np.array([0, 1] * 5), 3)
        races = np.repeat(np.array(["white", "black", "asian"]), 10)
        probabilities = np.where(labels == 1, 0.75, 0.25)

        metrics, rows = _summarize_metrics(
            labels,
            probabilities,
            races,
            "Validation",
            seed=42,
        )
        summary = pd.DataFrame(rows, columns=RESULT_COLUMNS)

        self.assertEqual(list(summary.columns), RESULT_COLUMNS)
        self.assertEqual(summary.shape, (4, 9))
        self.assertEqual(summary["race"].tolist(), ["White", "Black", "Asian", "Overall"])
        self.assertEqual(summary["n"].tolist(), [10, 10, 10, 30])
        self.assertEqual(summary["glaucoma_cases"].tolist(), [5, 5, 5, 15])
        self.assertTrue((summary["AUROC_CI_95_Lower"] <= summary["AUROC_CI_95_Upper"]).all())
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["ece"], 0.25)


if __name__ == "__main__":
    unittest.main()
