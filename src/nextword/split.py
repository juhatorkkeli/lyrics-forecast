import random
from dataclasses import dataclass

VALIDATION_SHARE = 0.02
TEST_SHARE = 0.02


@dataclass(frozen=True)
class DatasetSplit:
    seed: int
    train_ids: list[str]
    validation_ids: list[str]
    test_ids: list[str]

    @property
    def counts(self) -> dict:
        return {
            "train": len(self.train_ids),
            "validation": len(self.validation_ids),
            "test": len(self.test_ids),
        }

    def to_json(self) -> dict:
        return {
            "seed": self.seed,
            "counts": self.counts,
            "train_ids": self.train_ids,
            "validation_ids": self.validation_ids,
            "test_ids": self.test_ids,
        }


def make_split(ids: list[str], seed: int) -> DatasetSplit:
    if len(ids) < 3:
        raise ValueError("need at least 3 songs to split")
    ordered = sorted(ids)  # sorting first makes the result independent of input order
    random.Random(seed).shuffle(ordered)
    n_val = max(1, round(len(ordered) * VALIDATION_SHARE))
    n_test = max(1, round(len(ordered) * TEST_SHARE))
    return DatasetSplit(
        seed=seed,
        validation_ids=ordered[:n_val],
        test_ids=ordered[n_val : n_val + n_test],
        train_ids=ordered[n_val + n_test :],
    )
