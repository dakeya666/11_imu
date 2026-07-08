"""Hierarchical cascade: Stage1 dynamic/static, Stage2 static 3-class."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

from shared.src.data.base_preprocess import extract_handcrafted_features_batch


@dataclass
class HierarchicalConfig:
    dynamic_class_id: int = 3
    static_class_ids: tuple[int, ...] = (0, 1, 2)
    stage1_names: tuple[str, ...] = ("static", "dynamic")
    stage2_names: tuple[str, ...] = ("standing", "sitting", "lying down")


def flat_to_stage1(y_flat: np.ndarray, cfg: HierarchicalConfig) -> np.ndarray:
    return np.where(y_flat == cfg.dynamic_class_id, 1, 0).astype(np.int64)


def end_to_end_predict(
    stage1_pred: np.ndarray,
    stage2_pred: np.ndarray,
    cfg: HierarchicalConfig,
) -> np.ndarray:
    out = np.full(len(stage1_pred), cfg.dynamic_class_id, dtype=np.int64)
    static_mask = stage1_pred == 0
    if static_mask.any():
        static_ids = np.array(cfg.static_class_ids, dtype=np.int64)
        out[static_mask] = static_ids[stage2_pred[static_mask]]
    return out


def _sklearn_class_weight(y: np.ndarray, mode: str | None) -> str | dict | None:
    if mode != "balanced":
        return None
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


class HierarchicalRF:
    def __init__(
        self,
        cfg: HierarchicalConfig,
        n_estimators: int = 200,
        class_weight: str | None = None,
    ):
        self.cfg = cfg
        self.n_estimators = n_estimators
        self.class_weight = class_weight
        self.stage1: RandomForestClassifier | None = None
        self.stage2: RandomForestClassifier | None = None

    def fit(self, X: np.ndarray, y_flat: np.ndarray) -> None:
        feats = extract_handcrafted_features_batch(X)
        y1 = flat_to_stage1(y_flat, self.cfg)
        self.stage1 = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=42,
            n_jobs=-1,
            class_weight=_sklearn_class_weight(y1, self.class_weight),
        )
        self.stage1.fit(feats, y1)

        static_mask = y1 == 0
        if static_mask.sum() == 0:
            self.stage2 = None
            return

        remap = {old: i for i, old in enumerate(self.cfg.static_class_ids)}
        y2 = np.array([remap[int(v)] for v in y_flat[static_mask]], dtype=np.int64)
        self.stage2 = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=42,
            n_jobs=-1,
            class_weight=_sklearn_class_weight(y2, self.class_weight),
        )
        self.stage2.fit(feats[static_mask], y2)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feats = extract_handcrafted_features_batch(X)
        s1 = self.stage1.predict(feats)
        s2 = np.zeros(len(X), dtype=np.int64)
        static_mask = s1 == 0
        if self.stage2 is not None and static_mask.any():
            s2[static_mask] = self.stage2.predict(feats[static_mask])
        flat = end_to_end_predict(s1, s2, self.cfg)
        return s1, s2, flat
