"""Leave-one-subject-out cross-validation helpers."""

from __future__ import annotations

from typing import Iterator

import numpy as np


def loso_splits(dog_ids: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    unique = np.unique(dog_ids)
    for held_out in unique:
        test_mask = dog_ids == held_out
        train_mask = ~test_mask
        yield train_mask, test_mask, str(held_out)
