import unittest

import pandas as pd

from src.data.splitting import SPLIT_COUNTS, create_random_split


class RandomSplitTests(unittest.TestCase):
    @staticmethod
    def metadata() -> pd.DataFrame:
        rows = []
        for race in ("white", "black", "asian"):
            for label in (0, 1):
                for index in range(550):
                    rows.append(
                        {
                            "filename": f"{race}_{label}_{index}.npz",
                            "label": label,
                            "race": race,
                        }
                    )
        return pd.DataFrame(rows)

    def test_seeded_split_is_reproducible_stratified_and_sized(self) -> None:
        metadata = self.metadata()
        first = create_random_split(metadata, seed=42)
        repeated = create_random_split(metadata, seed=42)
        another = create_random_split(metadata, seed=43)

        pd.testing.assert_frame_equal(first, repeated)
        self.assertFalse(first["split"].equals(another["split"]))
        self.assertEqual(first["split"].value_counts().to_dict(), SPLIT_COUNTS)
        self.assertEqual(first["filename"].nunique(), len(metadata))
        counts = first.groupby(["split", "race", "label"]).size()
        self.assertEqual(counts.groupby(level=0).nunique().max(), 1)

    def test_rejects_duplicate_patient_ids(self) -> None:
        metadata = self.metadata()
        metadata.loc[1, "filename"] = metadata.loc[0, "filename"]
        with self.assertRaisesRegex(ValueError, "duplicate filenames"):
            create_random_split(metadata, seed=42)


if __name__ == "__main__":
    unittest.main()
