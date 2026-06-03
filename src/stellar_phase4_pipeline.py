#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stellar Class Phase 1-4 Pipeline
================================

Local CPU pipeline for Kaggle Playground Series S6E6: Predicting Stellar Class.

What this script does:
1. Heavy feature engineering
2. 10-fold OOF training for LightGBM, CatBoost, XGBoost
3. Fold-level resume
4. OOF/test/submission/metrics/feature importance saving
5. Simple average blend from available model predictions

Expected folder:
stellar-class/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── src/
│   └── stellar_phase4_pipeline.py
└── outputs/

Run:
python src/stellar_phase4_pipeline.py --data-dir data --output-dir outputs --n-folds 10 --models lgbm cat xgb
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd


from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder


# ============================================================
# Config
# ============================================================

@dataclass
class Config:
    data_dir: Path
    output_dir: Path
    n_folds: int = 10
    seed: int = 42
    models: Tuple[str, ...] = ("lgbm", "cat", "xgb")
    target_col: str = "class"
    id_col: str = "id"


    # FE
    force_fe: bool = False

    # training
    force_train: bool = False
    debug_max_rows: Optional[int] = None
    early_stopping_rounds: int = 300
    log_every: int = 100

    # model sizes: production-ish but still CPU-feasible
    lgbm_estimators: int = 12000
    cat_iterations: int = 10000
    xgb_estimators: int = 9000

    def to_jsonable(self) -> Dict[str, Any]:
        d = asdict(self)
        d["data_dir"] = str(self.data_dir)
        d["output_dir"] = str(self.output_dir)
        d["models"] = list(self.models)
        return d


# ============================================================
# Utility
# ============================================================

def setup_dirs(cfg: Config) -> Dict[str, Path]:
    dirs = {
        "reports": cfg.output_dir / "reports",
        "processed": cfg.output_dir / "processed",
        "folds": cfg.output_dir / "folds",
        "fold_preds": cfg.output_dir / "fold_preds",
        "oof": cfg.output_dir / "oof",
        "test_preds": cfg.output_dir / "test_preds",
        "submissions": cfg.output_dir / "submissions",
        "metrics": cfg.output_dir / "metrics",
        "feature_importance": cfg.output_dir / "feature_importance",
        "models": cfg.output_dir / "models",
        "logs": cfg.output_dir / "logs",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def setup_logger(log_dir: Path) -> logging.Logger:
    logger = logging.getLogger("stellar_phase4")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    log_path = log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info(f"Log file: {log_path}")
    return logger


def load_status(output_dir: Path) -> Dict[str, Any]:
    path = output_dir / "status.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_status(output_dir: Path, status: Dict[str, Any]) -> None:
    path = output_dir / "status.json"
    path.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")


def mark_status(cfg: Config, status: Dict[str, Any], key: str, value: Any = True) -> None:
    status[key] = value
    status[f"{key}_time"] = datetime.now().isoformat(timespec="seconds")
    save_status(cfg.output_dir, status)


def timer(logger: logging.Logger, msg: str):
    class _Timer:
        def __enter__(self_inner):
            self_inner.t0 = time.time()
            logger.info(f"START: {msg}")
            return self_inner

        def __exit__(self_inner, exc_type, exc, tb):
            sec = time.time() - self_inner.t0
            if exc_type:
                logger.error(f"FAILED after {sec:.1f}s: {msg}")
            else:
                logger.info(f"DONE after {sec:.1f}s: {msg}")
    return _Timer()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def iqr_bounds(s: pd.Series) -> Tuple[float, float, float, float, float]:
    x = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    q1 = float(x.quantile(0.25))
    q3 = float(x.quantile(0.75))
    iqr = q3 - q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def downcast_numeric(df: pd.DataFrame, logger: Optional[logging.Logger] = None) -> pd.DataFrame:
    before = df.memory_usage(deep=True).sum() / 1024**2
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="float")
        elif pd.api.types.is_integer_dtype(df[c]) and c != "id":
            df[c] = pd.to_numeric(df[c], downcast="integer")
    after = df.memory_usage(deep=True).sum() / 1024**2
    if logger:
        logger.info(f"Memory downcast: {before:.1f} MB -> {after:.1f} MB")
    return df


def is_categorical_like(s: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
    )


def detect_categorical_feature_cols(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: Optional[List[str]] = None,
) -> List[str]:
    requested = set(cat_cols or [])
    detected: List[str] = []
    for c in feature_cols:
        train_has_cat_dtype = c in train_df.columns and is_categorical_like(train_df[c])
        test_has_cat_dtype = c in test_df.columns and is_categorical_like(test_df[c])
        if c in requested or train_has_cat_dtype or test_has_cat_dtype:
            detected.append(c)
    return detected


def coerce_non_categorical_numeric(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    categorical_set = set(categorical_cols)
    for c in X_train.columns:
        if c in categorical_set:
            continue
        if pd.api.types.is_bool_dtype(X_train[c]):
            X_train[c] = X_train[c].astype("int8")
            X_test[c] = X_test[c].astype("int8")
        elif not pd.api.types.is_numeric_dtype(X_train[c]):
            X_train[c] = pd.to_numeric(X_train[c], errors="coerce")
            X_test[c] = pd.to_numeric(X_test[c], errors="coerce")
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    return X_train, X_test


# ============================================================
# Feature engineering
# ============================================================

def safe_div(a: pd.Series, b: pd.Series, eps: float = 1e-6) -> pd.Series:
    return a.astype(float) / (b.astype(float).replace(0, np.nan) + eps)


def add_qcut_bin(df: pd.DataFrame, col: str, q: int = 10, prefix: Optional[str] = None) -> str:
    name = prefix or f"{col}_bin_q{q}"
    try:
        df[name] = pd.qcut(df[col], q=q, duplicates="drop").astype(str)
    except Exception:
        df[name] = "BIN_ERROR"
    df[name] = df[name].replace("nan", "MISSING").fillna("MISSING").astype(str)
    return name


def add_uniform_bin(df: pd.DataFrame, col: str, bins: int = 10, prefix: Optional[str] = None) -> str:
    name = prefix or f"{col}_bin_u{bins}"
    try:
        df[name] = pd.cut(df[col], bins=bins, duplicates="drop").astype(str)
    except Exception:
        df[name] = "BIN_ERROR"
    df[name] = df[name].replace("nan", "MISSING").fillna("MISSING").astype(str)
    return name


def create_heavy_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cfg: Config,
    dirs: Dict[str, Path],
    status: Dict[str, Any],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    train_fe_path = dirs["processed"] / "train_fe.parquet"
    test_fe_path = dirs["processed"] / "test_fe.parquet"
    meta_path = dirs["processed"] / "feature_metadata.json"

    if train_fe_path.exists() and test_fe_path.exists() and meta_path.exists() and not cfg.force_fe:
        logger.info("Feature files already exist. Loading processed features. Use --force-fe to rebuild.")
        train_fe = pd.read_parquet(train_fe_path)
        test_fe = pd.read_parquet(test_fe_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        feature_cols = meta["feature_cols"]
        cat_cols = detect_categorical_feature_cols(train_fe, test_fe, feature_cols, meta.get("cat_cols", []))
        if cat_cols != meta.get("cat_cols", []):
            logger.warning(
                f"Categorical feature metadata repaired: {len(meta.get('cat_cols', []))} -> {len(cat_cols)} columns."
            )
            meta["cat_cols"] = cat_cols
            meta["n_categorical"] = len(cat_cols)
            write_json(meta_path, meta)
            pd.DataFrame({"feature": feature_cols, "is_categorical": [c in cat_cols for c in feature_cols]}).to_csv(
                dirs["processed"] / "feature_list.csv", index=False
            )
        return train_fe, test_fe, feature_cols, cat_cols

    with timer(logger, "Heavy feature engineering"):
        target = cfg.target_col
        id_col = cfg.id_col

        train_tmp = train.copy()
        test_tmp = test.copy()
        train_tmp["__is_train"] = 1
        test_tmp["__is_train"] = 0
        if target not in test_tmp.columns:
            test_tmp[target] = np.nan

        combined = pd.concat([train_tmp, test_tmp], axis=0, ignore_index=True)
        logger.info(f"Combined shape before FE: {combined.shape}")

        # Original columns
        original_numeric = [
            c for c in train.columns
            if c not in [target, id_col] and pd.api.types.is_numeric_dtype(train[c])
        ]
        original_categorical = [
            c for c in train.columns
            if c not in [target, id_col] and not pd.api.types.is_numeric_dtype(train[c])
        ]

        band_cols = [c for c in ["u", "g", "r", "i", "z"] if c in combined.columns]
        logger.info(f"Band columns detected: {band_cols}")

        # Photometric/color features
        if len(band_cols) >= 2:
            logger.info("Adding color index pairwise difference/ratio features.")
            for a, b in combinations(band_cols, 2):
                combined[f"{a}_minus_{b}"] = combined[a].astype(float) - combined[b].astype(float)
                combined[f"{a}_minus_{b}_abs"] = combined[f"{a}_minus_{b}"].abs()
                combined[f"{a}_over_{b}"] = safe_div(combined[a], combined[b])
                combined[f"{b}_over_{a}"] = safe_div(combined[b], combined[a])

            # Consecutive color slopes and curvatures
            consecutive = []
            for a, b in zip(band_cols[:-1], band_cols[1:]):
                cname = f"color_{a}_{b}"
                combined[cname] = combined[a].astype(float) - combined[b].astype(float)
                consecutive.append(cname)

            for a, b in zip(consecutive[:-1], consecutive[1:]):
                combined[f"curvature_{a}_minus_{b}"] = combined[a] - combined[b]

            if consecutive:
                color_arr = combined[consecutive].replace([np.inf, -np.inf], np.nan)
                combined["color_mean"] = color_arr.mean(axis=1)
                combined["color_std"] = color_arr.std(axis=1)
                combined["color_min"] = color_arr.min(axis=1)
                combined["color_max"] = color_arr.max(axis=1)
                combined["color_range"] = combined["color_max"] - combined["color_min"]

        # Magnitude aggregate features
        if band_cols:
            logger.info("Adding magnitude aggregate features.")
            band_df = combined[band_cols].astype(float).replace([np.inf, -np.inf], np.nan)
            combined["mag_mean"] = band_df.mean(axis=1)
            combined["mag_std"] = band_df.std(axis=1)
            combined["mag_min"] = band_df.min(axis=1)
            combined["mag_max"] = band_df.max(axis=1)
            combined["mag_range"] = combined["mag_max"] - combined["mag_min"]
            combined["mag_median"] = band_df.median(axis=1)
            combined["mag_q25"] = band_df.quantile(0.25, axis=1)
            combined["mag_q75"] = band_df.quantile(0.75, axis=1)
            combined["mag_iqr"] = combined["mag_q75"] - combined["mag_q25"]
            combined["mag_skew"] = band_df.skew(axis=1)
            combined["mag_kurtosis"] = band_df.kurt(axis=1)

            arr = band_df.to_numpy()
            arr_min = np.where(np.isnan(arr), np.inf, arr)
            arr_max = np.where(np.isnan(arr), -np.inf, arr)
            argmin = np.argmin(arr_min, axis=1)
            argmax = np.argmax(arr_max, axis=1)
            combined["brightest_band"] = [band_cols[i] for i in argmin]  # smaller magnitude = brighter
            combined["darkest_band"] = [band_cols[i] for i in argmax]
            combined["brightest_band_idx"] = argmin.astype(np.int16)
            combined["darkest_band_idx"] = argmax.astype(np.int16)
            combined["bright_dark_band_distance"] = (combined["darkest_band_idx"] - combined["brightest_band_idx"]).abs()

            # Relative values from mean/min
            for b in band_cols:
                combined[f"{b}_minus_mag_mean"] = combined[b].astype(float) - combined["mag_mean"]
                combined[f"{b}_minus_mag_min"] = combined[b].astype(float) - combined["mag_min"]
                combined[f"{b}_minus_mag_max"] = combined[b].astype(float) - combined["mag_max"]

        # Redshift features
        if "redshift" in combined.columns:
            logger.info("Adding redshift features.")
            rz = pd.to_numeric(combined["redshift"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            rz_min = float(rz.min(skipna=True))
            rz_shifted = rz - rz_min + 1e-6
            combined["redshift_shifted"] = rz_shifted
            combined["redshift_log1p_shifted"] = np.log1p(rz_shifted)
            combined["redshift_sqrt_shifted"] = np.sqrt(np.maximum(rz_shifted, 0))
            combined["redshift_squared"] = rz ** 2
            combined["redshift_cubed"] = rz ** 3
            combined["redshift_abs"] = rz.abs()
            combined["is_redshift_negative"] = (rz < 0).astype(np.int8)
            combined["is_redshift_near_zero_001"] = (rz.abs() <= 0.01).astype(np.int8)

            q95 = rz.quantile(0.95)
            q99 = rz.quantile(0.99)
            combined["is_redshift_high_q95"] = (rz >= q95).astype(np.int8)
            combined["is_redshift_high_q99"] = (rz >= q99).astype(np.int8)
            combined["redshift_rank_pct"] = rz.rank(pct=True)

            add_qcut_bin(combined, "redshift", q=10, prefix="redshift_bin_q10")
            add_uniform_bin(combined, "redshift", bins=10, prefix="redshift_bin_u10")

            interaction_cols = []
            for c in ["mag_mean", "mag_std", "mag_range", "color_u_g", "color_g_r", "color_r_i", "color_i_z"]:
                if c in combined.columns:
                    interaction_cols.append(c)
            for c in interaction_cols:
                combined[f"redshift_x_{c}"] = rz * pd.to_numeric(combined[c], errors="coerce")
                combined[f"redshift_div_{c}"] = safe_div(rz, pd.to_numeric(combined[c], errors="coerce"))

        # Sky position features
        if "alpha" in combined.columns:
            logger.info("Adding alpha sky-position features.")
            alpha = pd.to_numeric(combined["alpha"], errors="coerce")
            alpha_rad = np.deg2rad(alpha)
            combined["alpha_sin"] = np.sin(alpha_rad)
            combined["alpha_cos"] = np.cos(alpha_rad)
            combined["alpha_bin_12"] = (np.floor(alpha / 30.0).clip(0, 11)).fillna(-1).astype(int).astype(str)
            combined["alpha_bin_36"] = (np.floor(alpha / 10.0).clip(0, 35)).fillna(-1).astype(int).astype(str)
            add_qcut_bin(combined, "alpha", q=20, prefix="alpha_bin_q20")

        if "delta" in combined.columns:
            logger.info("Adding delta sky-position features.")
            delta = pd.to_numeric(combined["delta"], errors="coerce")
            delta_rad = np.deg2rad(delta)
            combined["delta_sin"] = np.sin(delta_rad)
            combined["delta_cos"] = np.cos(delta_rad)
            add_qcut_bin(combined, "delta", q=20, prefix="delta_bin_q20")
            add_uniform_bin(combined, "delta", bins=20, prefix="delta_bin_u20")

        if "alpha_bin_12" in combined.columns and "delta_bin_q20" in combined.columns:
            combined["sky_region_12x20"] = combined["alpha_bin_12"].astype(str) + "__" + combined["delta_bin_q20"].astype(str)
        if "alpha_bin_36" in combined.columns and "delta_bin_u20" in combined.columns:
            combined["sky_region_36x20"] = combined["alpha_bin_36"].astype(str) + "__" + combined["delta_bin_u20"].astype(str)

        # Bins for important continuous FE
        logger.info("Adding qcut bins for important engineered variables.")
        for col in [
            "mag_mean", "mag_std", "mag_range",
            "color_u_g", "color_g_r", "color_r_i", "color_i_z",
            "u_minus_g", "g_minus_r", "r_minus_i", "i_minus_z",
        ]:
            if col in combined.columns:
                add_qcut_bin(combined, col, q=10, prefix=f"{col}_bin_q10")

        # IQR outlier flags and clipped versions for original numeric columns
        logger.info("Adding IQR outlier flags, clipped values, and rank percentiles.")
        train_part_mask = combined["__is_train"] == 1
        for col in original_numeric:
            s_train = pd.to_numeric(combined.loc[train_part_mask, col], errors="coerce")
            q1, q3, iqr, lower, upper = iqr_bounds(s_train)
            if np.isfinite(lower) and np.isfinite(upper):
                v = pd.to_numeric(combined[col], errors="coerce")
                combined[f"{col}_iqr_outlier"] = ((v < lower) | (v > upper)).astype(np.int8)
                q005 = float(s_train.quantile(0.005))
                q995 = float(s_train.quantile(0.995))
                combined[f"{col}_clip_005_995"] = v.clip(q005, q995)
                combined[f"{col}_rank_pct"] = v.rank(pct=True)

        # Spectral/category interactions
        if "spectral_type" in combined.columns:
            logger.info("Adding spectral_type interaction categorical features.")
            combined["spectral_type"] = combined["spectral_type"].astype("object").where(combined["spectral_type"].notna(), "MISSING").astype(str)
            for col in [
                "redshift_bin_q10", "redshift_bin_u10",
                "mag_range_bin_q10", "mag_mean_bin_q10",
                "color_u_g_bin_q10", "color_g_r_bin_q10", "color_r_i_bin_q10", "color_i_z_bin_q10",
                "brightest_band", "darkest_band",
            ]:
                if col in combined.columns:
                    combined[f"spectral_type_x_{col}"] = combined["spectral_type"].astype(str) + "__" + combined[col].astype(str)

        # All categorical columns after FE
        cat_cols = [
            c for c in combined.columns
            if c not in [target] and (
                is_categorical_like(combined[c])
            )
        ]

        # Fill categorical and add frequency encoding
        logger.info(f"Categorical columns after FE: {len(cat_cols)}")
        for c in cat_cols:
            combined[c] = combined[c].astype("object").where(combined[c].notna(), "MISSING").astype(str)
            vc_norm = combined[c].value_counts(normalize=True, dropna=False)
            combined[f"{c}_freq"] = combined[c].map(vc_norm).astype("float32")

        # Replace inf in numeric
        combined = combined.replace([np.inf, -np.inf], np.nan)

        train_fe = combined[combined["__is_train"] == 1].drop(columns=["__is_train"]).reset_index(drop=True)
        test_fe = combined[combined["__is_train"] == 0].drop(columns=["__is_train", target]).reset_index(drop=True)

        # Feature columns
        exclude = {target}
        if id_col in train_fe.columns:
            exclude.add(id_col)
        feature_cols = [c for c in train_fe.columns if c not in exclude]
        cat_cols = [c for c in cat_cols if c in feature_cols]

        logger.info(f"Train FE shape: {train_fe.shape}")
        logger.info(f"Test FE shape: {test_fe.shape}")
        logger.info(f"Feature count: {len(feature_cols)}")
        logger.info(f"Categorical feature count: {len(cat_cols)}")

        train_fe = downcast_numeric(train_fe, logger)
        test_fe = downcast_numeric(test_fe, logger)

        # Save
        logger.info("Saving processed feature files.")
        train_fe.to_parquet(train_fe_path, index=False)
        test_fe.to_parquet(test_fe_path, index=False)
        meta = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "feature_cols": feature_cols,
            "cat_cols": cat_cols,
            "original_numeric": original_numeric,
            "original_categorical": original_categorical,
            "band_cols": band_cols,
            "n_features": len(feature_cols),
            "n_categorical": len(cat_cols),
        }
        write_json(meta_path, meta)

        pd.DataFrame({"feature": feature_cols, "is_categorical": [c in cat_cols for c in feature_cols]}).to_csv(
            dirs["processed"] / "feature_list.csv", index=False
        )

        mark_status(cfg, status, "FE_DONE", True)
        return train_fe, test_fe, feature_cols, cat_cols


# ============================================================
# Folds / metrics / saving
# ============================================================

def make_or_load_folds(
    train_fe: pd.DataFrame,
    y: np.ndarray,
    cfg: Config,
    dirs: Dict[str, Path],
    logger: logging.Logger,
) -> pd.DataFrame:
    fold_path = dirs["folds"] / f"stratified_{cfg.n_folds}fold_seed{cfg.seed}.csv"
    if fold_path.exists():
        logger.info(f"Loading existing folds: {fold_path}")
        folds = pd.read_csv(fold_path)
        return folds

    logger.info(f"Creating StratifiedKFold: n_splits={cfg.n_folds}, seed={cfg.seed}")
    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    folds = pd.DataFrame({cfg.id_col: train_fe[cfg.id_col].values if cfg.id_col in train_fe.columns else np.arange(len(train_fe))})
    folds["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(train_fe, y)):
        folds.loc[val_idx, "fold"] = fold
    folds.to_csv(fold_path, index=False)
    logger.info(f"Saved folds: {fold_path}")
    return folds


def evaluate_oof(
    y_true: np.ndarray,
    proba: np.ndarray,
    label_encoder: LabelEncoder,
) -> Dict[str, Any]:
    pred = np.argmax(proba, axis=1)
    labels = list(range(len(label_encoder.classes_)))
    class_names = [str(x) for x in label_encoder.classes_]

    bal = balanced_accuracy_score(y_true, pred)
    acc = accuracy_score(y_true, pred)
    recalls = recall_score(y_true, pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=labels)
    report = classification_report(
        y_true,
        pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "balanced_accuracy": float(bal),
        "accuracy": float(acc),
        "per_class_recall": {class_names[i]: float(recalls[i]) for i in range(len(class_names))},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def save_metrics_and_confusion(
    metrics: Dict[str, Any],
    label_encoder: LabelEncoder,
    model_name: str,
    dirs: Dict[str, Path],
) -> None:
    path = dirs["metrics"] / f"{model_name}_metrics.json"
    write_json(path, metrics)

    cm = pd.DataFrame(
        metrics["confusion_matrix"],
        index=[f"true_{c}" for c in label_encoder.classes_],
        columns=[f"pred_{c}" for c in label_encoder.classes_],
    )
    cm.to_csv(dirs["metrics"] / f"{model_name}_confusion_matrix.csv")

    recalls = pd.DataFrame([
        {"class": k, "recall": v} for k, v in metrics["per_class_recall"].items()
    ])
    recalls.to_csv(dirs["metrics"] / f"{model_name}_per_class_recall.csv", index=False)


def save_oof_and_test(
    model_name: str,
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    y: np.ndarray,
    oof_probs: np.ndarray,
    test_probs: np.ndarray,
    label_encoder: LabelEncoder,
    cfg: Config,
    dirs: Dict[str, Path],
    logger: logging.Logger,
) -> None:
    class_names = [str(x) for x in label_encoder.classes_]
    id_train = train_fe[cfg.id_col].values if cfg.id_col in train_fe.columns else np.arange(len(train_fe))
    id_test = test_fe[cfg.id_col].values if cfg.id_col in test_fe.columns else np.arange(len(test_fe))

    oof_df = pd.DataFrame({cfg.id_col: id_train})
    oof_df["true_label"] = label_encoder.inverse_transform(y)
    for i, cls in enumerate(class_names):
        oof_df[f"pred_{cls}"] = oof_probs[:, i]
    oof_df["pred_label"] = label_encoder.inverse_transform(np.argmax(oof_probs, axis=1))
    oof_df.to_csv(dirs["oof"] / f"{model_name}_oof.csv", index=False)
    np.save(dirs["oof"] / f"{model_name}_oof_probs.npy", oof_probs)

    test_df = pd.DataFrame({cfg.id_col: id_test})
    for i, cls in enumerate(class_names):
        test_df[f"pred_{cls}"] = test_probs[:, i]
    test_df["pred_label"] = label_encoder.inverse_transform(np.argmax(test_probs, axis=1))
    test_df.to_csv(dirs["test_preds"] / f"{model_name}_test_predictions.csv", index=False)
    np.save(dirs["test_preds"] / f"{model_name}_test_probs.npy", test_probs)

    # Submission. In debug mode test_fe can be shorter than sample_submission.csv.
    sample_path = cfg.data_dir / "sample_submission.csv"
    pred_labels = label_encoder.inverse_transform(np.argmax(test_probs, axis=1))
    if sample_path.exists():
        sub = pd.read_csv(sample_path)
        if len(sub) != len(test_fe):
            logger.warning(
                f"sample_submission length ({len(sub)}) does not match test predictions ({len(test_fe)}). "
                "Creating a submission from the current test ids."
            )
            sub = pd.DataFrame({cfg.id_col: id_test})
        elif cfg.id_col not in sub.columns:
            sub[cfg.id_col] = id_test
    else:
        sub = pd.DataFrame({cfg.id_col: id_test})
    sub[cfg.target_col] = pred_labels
    sub[[cfg.id_col, cfg.target_col]].to_csv(dirs["submissions"] / f"submission_{model_name}.csv", index=False)
    logger.info(f"Saved submission: {dirs['submissions'] / f'submission_{model_name}.csv'}")


def save_feature_importance(
    rows: List[Dict[str, Any]],
    model_name: str,
    dirs: Dict[str, Path],
) -> None:
    if not rows:
        return
    fi = pd.DataFrame(rows)
    fi.to_csv(dirs["feature_importance"] / f"{model_name}_feature_importance_by_fold.csv", index=False)
    avg = fi.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False)
    avg.to_csv(dirs["feature_importance"] / f"{model_name}_feature_importance_mean.csv", index=False)


# ============================================================
# Model data preparation
# ============================================================

def prepare_lgbm_data(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    X_train = train_fe[feature_cols].copy()
    X_test = test_fe[feature_cols].copy()
    model_cat = detect_categorical_feature_cols(X_train, X_test, feature_cols, cat_cols)

    for c in model_cat:
        all_vals = pd.concat([X_train[c], X_test[c]], axis=0, ignore_index=True)
        all_vals = all_vals.astype("object").where(all_vals.notna(), "MISSING").astype(str)
        categories = sorted(pd.unique(all_vals).tolist())
        X_train[c] = pd.Categorical(
            X_train[c].astype("object").where(X_train[c].notna(), "MISSING").astype(str),
            categories=categories,
        )
        X_test[c] = pd.Categorical(
            X_test[c].astype("object").where(X_test[c].notna(), "MISSING").astype(str),
            categories=categories,
        )

    X_train, X_test = coerce_non_categorical_numeric(X_train, X_test, model_cat)
    bad_cols = [
        f"{c}: {X_train[c].dtype}"
        for c in X_train.columns
        if not (
            pd.api.types.is_numeric_dtype(X_train[c])
            or isinstance(X_train[c].dtype, pd.CategoricalDtype)
        )
    ]
    if bad_cols:
        raise ValueError("LGBM input still has unsupported dtypes: " + ", ".join(bad_cols))

    logger.info(f"LGBM prepared: X_train={X_train.shape}, categorical={len(model_cat)}")
    return X_train, X_test, model_cat


def prepare_cat_data(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[int]]:
    X_train = train_fe[feature_cols].copy()
    X_test = test_fe[feature_cols].copy()
    model_cat = detect_categorical_feature_cols(X_train, X_test, feature_cols, cat_cols)
    for c in model_cat:
        X_train[c] = X_train[c].astype("object").where(X_train[c].notna(), "MISSING").astype(str)
        X_test[c] = X_test[c].astype("object").where(X_test[c].notna(), "MISSING").astype(str)
    X_train, X_test = coerce_non_categorical_numeric(X_train, X_test, model_cat)
    cat_indices = [X_train.columns.get_loc(c) for c in model_cat if c in X_train.columns]
    logger.info(f"CatBoost prepared: X_train={X_train.shape}, categorical={len(cat_indices)}")
    return X_train, X_test, cat_indices


def prepare_xgb_data(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_train = train_fe[feature_cols].copy()
    X_test = test_fe[feature_cols].copy()
    model_cat = detect_categorical_feature_cols(X_train, X_test, feature_cols, cat_cols)
    for c in model_cat:
        both = pd.concat([X_train[c], X_test[c]], axis=0, ignore_index=True)
        both = both.astype("object").where(both.notna(), "MISSING").astype(str)
        codes, _ = pd.factorize(both, sort=True)
        X_train[c] = codes[:len(X_train)].astype("int32")
        X_test[c] = codes[len(X_train):].astype("int32")

    X_train, X_test = coerce_non_categorical_numeric(X_train, X_test, [])
    logger.info(f"XGBoost prepared: X_train={X_train.shape}, categorical encoded={len(model_cat)}")
    return X_train, X_test


# ============================================================
# Model training
# ============================================================

def train_lgbm_fold(
    X_tr, y_tr, X_val, y_val,
    categorical_features: List[str],
    cfg: Config,
    fold: int,
    logger: logging.Logger,
):
    try:
        from lightgbm import LGBMClassifier, early_stopping, log_evaluation
    except ImportError as e:
        raise ImportError("lightgbm is not installed. Run: pip install lightgbm") from e

    model = LGBMClassifier(
        objective="multiclass",
        num_class=len(np.unique(y_tr)),
        n_estimators=cfg.lgbm_estimators,
        learning_rate=0.03,
        num_leaves=128,
        max_depth=-1,
        min_child_samples=30,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=cfg.seed + fold,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        categorical_feature=categorical_features,
        callbacks=[
            early_stopping(cfg.early_stopping_rounds, verbose=True),
            log_evaluation(cfg.log_every),
        ],
    )
    return model


def train_cat_fold(
    X_tr, y_tr, X_val, y_val,
    cat_indices: List[int],
    cfg: Config,
    fold: int,
    logger: logging.Logger,
):
    try:
        from catboost import CatBoostClassifier
    except ImportError as e:
        raise ImportError("catboost is not installed. Run: pip install catboost") from e

    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=cfg.cat_iterations,
        learning_rate=0.035,
        depth=8,
        l2_leaf_reg=5.0,
        random_seed=cfg.seed + fold,
        auto_class_weights="Balanced",
        thread_count=-1,
        task_type="CPU",
        od_type="Iter",
        od_wait=cfg.early_stopping_rounds,
        verbose=cfg.log_every,
        allow_writing_files=False,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=(X_val, y_val),
        cat_features=cat_indices,
        use_best_model=True,
    )
    return model


def train_xgb_fold(
    X_tr, y_tr, X_val, y_val,
    n_classes: int,
    cfg: Config,
    fold: int,
    logger: logging.Logger,
):
    try:
        from xgboost import XGBClassifier
    except ImportError as e:
        raise ImportError("xgboost is not installed. Run: pip install xgboost") from e

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=cfg.xgb_estimators,
        learning_rate=0.03,
        max_depth=7,
        min_child_weight=2.0,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.0,
        tree_method="hist",
        random_state=cfg.seed + fold,
        n_jobs=-1,
        eval_metric="mlogloss",
        early_stopping_rounds=cfg.early_stopping_rounds,
    )

    try:
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=cfg.log_every,
        )
    except TypeError:
        # For older xgboost versions
        model.set_params(early_stopping_rounds=None)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=cfg.log_every,
            early_stopping_rounds=cfg.early_stopping_rounds,
        )
    return model


def run_model_cv(
    model_key: str,
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    y: np.ndarray,
    label_encoder: LabelEncoder,
    folds_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    cfg: Config,
    dirs: Dict[str, Path],
    status: Dict[str, Any],
    logger: logging.Logger,
) -> None:
    model_key = model_key.lower()
    model_name = f"{model_key}_heavy_{cfg.n_folds}fold_seed{cfg.seed}"

    done_key = f"MODEL_DONE_{model_name}"
    if status.get(done_key) and not cfg.force_train:
        logger.info(f"{model_name} already done. Use --force-train to rerun.")
        return

    with timer(logger, f"Train model CV: {model_name}"):
        n_classes = len(label_encoder.classes_)
        n_train = len(train_fe)
        n_test = len(test_fe)

        fold_dir = dirs["fold_preds"] / model_name
        fold_dir.mkdir(parents=True, exist_ok=True)

        oof_probs = np.zeros((n_train, n_classes), dtype=np.float32)
        test_probs_sum = np.zeros((n_test, n_classes), dtype=np.float64)
        fold_metrics_rows = []
        fi_rows = []

        # Prepare data once per model
        if model_key == "lgbm":
            X_train, X_test, model_cat = prepare_lgbm_data(train_fe, test_fe, feature_cols, cat_cols, logger)
        elif model_key == "cat":
            X_train, X_test, model_cat = prepare_cat_data(train_fe, test_fe, feature_cols, cat_cols, logger)
        elif model_key == "xgb":
            X_train, X_test = prepare_xgb_data(train_fe, test_fe, feature_cols, cat_cols, logger)
            model_cat = []
        else:
            raise ValueError(f"Unknown model: {model_key}")

        # Align fold array
        fold_arr = folds_df["fold"].values
        if len(fold_arr) != n_train:
            raise ValueError("Fold file length does not match train length.")

        for fold in range(cfg.n_folds):
            valid_path = fold_dir / f"fold_{fold}_valid_probs.npy"
            test_path = fold_dir / f"fold_{fold}_test_probs.npy"
            idx_path = fold_dir / f"fold_{fold}_valid_idx.npy"
            metric_path = fold_dir / f"fold_{fold}_metrics.json"
            fi_path = fold_dir / f"fold_{fold}_feature_importance.csv"

            val_idx = np.where(fold_arr == fold)[0]
            tr_idx = np.where(fold_arr != fold)[0]

            if valid_path.exists() and test_path.exists() and idx_path.exists() and metric_path.exists() and not cfg.force_train:
                logger.info(f"[{model_name}] Fold {fold}: existing predictions found. Loading and skipping training.")
                loaded_idx = np.load(idx_path)
                if not np.array_equal(loaded_idx, val_idx):
                    logger.warning(f"[{model_name}] Fold {fold}: idx mismatch. Retraining fold.")
                else:
                    valid_probs = np.load(valid_path)
                    test_probs = np.load(test_path)
                    oof_probs[val_idx] = valid_probs
                    test_probs_sum += test_probs
                    fold_metrics_rows.append(json.loads(metric_path.read_text(encoding="utf-8")))
                    if fi_path.exists():
                        try:
                            fi_old = pd.read_csv(fi_path)
                            fi_rows.extend(fi_old.to_dict("records"))
                        except Exception:
                            pass
                    continue

            logger.info(f"[{model_name}] Fold {fold+1}/{cfg.n_folds}: train_size={len(tr_idx)}, valid_size={len(val_idx)}")
            X_tr = X_train.iloc[tr_idx]
            y_tr = y[tr_idx]
            X_val = X_train.iloc[val_idx]
            y_val = y[val_idx]

            t0 = time.time()
            if model_key == "lgbm":
                model = train_lgbm_fold(X_tr, y_tr, X_val, y_val, model_cat, cfg, fold, logger)
                valid_probs = model.predict_proba(X_val)
                test_probs = model.predict_proba(X_test)
                importances = getattr(model, "feature_importances_", None)
                if importances is not None:
                    fi = pd.DataFrame({"feature": feature_cols, "importance": importances, "fold": fold})
                    fi.to_csv(fi_path, index=False)
                    fi_rows.extend(fi.to_dict("records"))

            elif model_key == "cat":
                model = train_cat_fold(X_tr, y_tr, X_val, y_val, model_cat, cfg, fold, logger)
                valid_probs = model.predict_proba(X_val)
                test_probs = model.predict_proba(X_test)
                try:
                    importances = model.get_feature_importance()
                    fi = pd.DataFrame({"feature": feature_cols, "importance": importances, "fold": fold})
                    fi.to_csv(fi_path, index=False)
                    fi_rows.extend(fi.to_dict("records"))
                except Exception as e:
                    logger.warning(f"CatBoost feature importance failed: {e}")

            elif model_key == "xgb":
                model = train_xgb_fold(X_tr, y_tr, X_val, y_val, n_classes, cfg, fold, logger)
                valid_probs = model.predict_proba(X_val)
                test_probs = model.predict_proba(X_test)
                importances = getattr(model, "feature_importances_", None)
                if importances is not None:
                    fi = pd.DataFrame({"feature": feature_cols, "importance": importances, "fold": fold})
                    fi.to_csv(fi_path, index=False)
                    fi_rows.extend(fi.to_dict("records"))

            # Save fold model if feasible
            try:
                import joblib
                joblib.dump(model, dirs["models"] / f"{model_name}_fold{fold}.joblib")
            except Exception as e:
                logger.warning(f"Model save failed for fold {fold}: {e}")

            valid_probs = np.asarray(valid_probs, dtype=np.float32)
            test_probs = np.asarray(test_probs, dtype=np.float32)
            oof_probs[val_idx] = valid_probs
            test_probs_sum += test_probs

            fold_metrics = evaluate_oof(y_val, valid_probs, label_encoder)
            fold_metrics["model_name"] = model_name
            fold_metrics["fold"] = fold
            fold_metrics["train_size"] = int(len(tr_idx))
            fold_metrics["valid_size"] = int(len(val_idx))
            fold_metrics["elapsed_seconds"] = float(time.time() - t0)

            write_json(metric_path, fold_metrics)
            np.save(valid_path, valid_probs)
            np.save(test_path, test_probs)
            np.save(idx_path, val_idx)

            fold_metrics_rows.append(fold_metrics)
            logger.info(
                f"[{model_name}] Fold {fold} score: "
                f"balanced_acc={fold_metrics['balanced_accuracy']:.6f}, "
                f"accuracy={fold_metrics['accuracy']:.6f}, "
                f"elapsed={fold_metrics['elapsed_seconds']:.1f}s"
            )

            # Save intermediate OOF after each fold
            interim_metrics = evaluate_oof(y[np.where(oof_probs.sum(axis=1) > 0)[0]], oof_probs[np.where(oof_probs.sum(axis=1) > 0)[0]], label_encoder)
            write_json(fold_dir / "interim_completed_folds_metrics.json", interim_metrics)

        # Final metrics
        test_probs = (test_probs_sum / cfg.n_folds).astype(np.float32)
        final_metrics = evaluate_oof(y, oof_probs, label_encoder)
        final_metrics["model_name"] = model_name
        final_metrics["n_folds"] = cfg.n_folds
        final_metrics["seed"] = cfg.seed
        final_metrics["feature_count"] = len(feature_cols)
        final_metrics["categorical_feature_count"] = len(cat_cols)
        final_metrics["fold_metrics"] = fold_metrics_rows

        logger.info(
            f"[{model_name}] FINAL OOF: "
            f"balanced_acc={final_metrics['balanced_accuracy']:.6f}, "
            f"accuracy={final_metrics['accuracy']:.6f}, "
            f"recall={final_metrics['per_class_recall']}"
        )

        save_metrics_and_confusion(final_metrics, label_encoder, model_name, dirs)
        save_oof_and_test(model_name, train_fe, test_fe, y, oof_probs, test_probs, label_encoder, cfg, dirs, logger)
        save_feature_importance(fi_rows, model_name, dirs)

        mark_status(cfg, status, done_key, True)


def make_simple_blend(
    model_keys: List[str],
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    y: np.ndarray,
    label_encoder: LabelEncoder,
    cfg: Config,
    dirs: Dict[str, Path],
    logger: logging.Logger,
) -> None:
    with timer(logger, "Simple average blend from available model predictions"):
        oof_list = []
        test_list = []
        names = []
        for key in model_keys:
            name = f"{key}_heavy_{cfg.n_folds}fold_seed{cfg.seed}"
            oof_path = dirs["oof"] / f"{name}_oof_probs.npy"
            test_path = dirs["test_preds"] / f"{name}_test_probs.npy"
            if oof_path.exists() and test_path.exists():
                oof_list.append(np.load(oof_path))
                test_list.append(np.load(test_path))
                names.append(name)
            else:
                logger.warning(f"Blend skip: missing predictions for {name}")

        if len(oof_list) < 2:
            logger.info("Blend skipped: fewer than 2 model predictions available.")
            return

        oof_blend = np.mean(oof_list, axis=0)
        test_blend = np.mean(test_list, axis=0)
        blend_name = f"blend_mean_{len(names)}models_{cfg.n_folds}fold_seed{cfg.seed}"

        metrics = evaluate_oof(y, oof_blend, label_encoder)
        metrics["model_name"] = blend_name
        metrics["members"] = names
        metrics["blend_type"] = "simple_mean"

        logger.info(
            f"[{blend_name}] OOF: balanced_acc={metrics['balanced_accuracy']:.6f}, "
            f"accuracy={metrics['accuracy']:.6f}, recall={metrics['per_class_recall']}"
        )

        save_metrics_and_confusion(metrics, label_encoder, blend_name, dirs)
        save_oof_and_test(blend_name, train_fe, test_fe, y, oof_blend, test_blend, label_encoder, cfg, dirs, logger)
        write_json(dirs["metrics"] / f"{blend_name}_members.json", {"members": names})


# ============================================================
# Main
# ============================================================

def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=["lgbm", "cat", "xgb"], choices=["lgbm", "cat", "xgb"])
    parser.add_argument("--target-col", type=str, default="class")
    parser.add_argument("--id-col", type=str, default="id")

    parser.add_argument("--force-fe", action="store_true")
    parser.add_argument("--force-train", action="store_true")

    parser.add_argument("--max-rows-debug", type=int, default=None)

    parser.add_argument("--lgbm-estimators", type=int, default=12000)
    parser.add_argument("--cat-iterations", type=int, default=10000)
    parser.add_argument("--xgb-estimators", type=int, default=9000)
    parser.add_argument("--early-stopping-rounds", type=int, default=300)
    parser.add_argument("--log-every", type=int, default=100)

    args = parser.parse_args()

    return Config(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        n_folds=args.n_folds,
        seed=args.seed,
        models=tuple(args.models),
        target_col=args.target_col,
        id_col=args.id_col,
        force_fe=args.force_fe,
        force_train=args.force_train,
        debug_max_rows=args.max_rows_debug,
        lgbm_estimators=args.lgbm_estimators,
        cat_iterations=args.cat_iterations,
        xgb_estimators=args.xgb_estimators,
        early_stopping_rounds=args.early_stopping_rounds,
        log_every=args.log_every,
    )


def main() -> None:
    cfg = parse_args()
    dirs = setup_dirs(cfg)
    logger = setup_logger(dirs["logs"])
    status = load_status(cfg.output_dir)

    logger.info("=" * 80)
    logger.info("Stellar Class Phase 1-4 Pipeline")
    logger.info("=" * 80)
    logger.info(json.dumps(cfg.to_jsonable(), indent=2, ensure_ascii=False))

    write_json(cfg.output_dir / "run_config.json", cfg.to_jsonable())

    with timer(logger, "Load data"):
        train_path = cfg.data_dir / "train.csv"
        test_path = cfg.data_dir / "test.csv"
        sample_path = cfg.data_dir / "sample_submission.csv"

        train = read_csv_required(train_path)
        test = read_csv_required(test_path)
        if sample_path.exists():
            logger.info(f"sample_submission found: {sample_path}")
        else:
            logger.warning("sample_submission.csv not found. Submission will be created from test id.")

        logger.info(f"Train shape: {train.shape}")
        logger.info(f"Test shape: {test.shape}")
        logger.info(f"Train columns: {list(train.columns)}")
        logger.info(f"Test columns: {list(test.columns)}")

        if cfg.debug_max_rows is not None:
            logger.warning(f"DEBUG MODE: using first {cfg.debug_max_rows} rows.")
            train = train.head(cfg.debug_max_rows).copy()
            test = test.head(max(1000, cfg.debug_max_rows // 3)).copy()

        if cfg.target_col not in train.columns:
            raise ValueError(f"Target column {cfg.target_col!r} not found in train.")
        if cfg.id_col not in train.columns:
            logger.warning(f"id column {cfg.id_col!r} not found in train. Synthetic sequential ids will be used.")
            train[cfg.id_col] = np.arange(len(train))
        if cfg.id_col not in test.columns:
            logger.warning(f"id column {cfg.id_col!r} not found in test. Synthetic sequential ids will be used.")
            test[cfg.id_col] = np.arange(len(test))

    # Features
    train_fe, test_fe, feature_cols, cat_cols = create_heavy_features(train, test, cfg, dirs, status, logger)

    # Label encoding
    le_path = dirs["processed"] / "label_encoder_classes.json"
    le = LabelEncoder()
    y = le.fit_transform(train_fe[cfg.target_col].astype(str).values)
    write_json(le_path, {"classes": [str(x) for x in le.classes_]})
    logger.info(f"Classes: {list(le.classes_)}")

    # Folds
    folds_df = make_or_load_folds(train_fe, y, cfg, dirs, logger)

    # Train models
    for model_key in cfg.models:
        run_model_cv(
            model_key=model_key,
            train_fe=train_fe,
            test_fe=test_fe,
            y=y,
            label_encoder=le,
            folds_df=folds_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            cfg=cfg,
            dirs=dirs,
            status=status,
            logger=logger,
        )

    # Simple blend
    make_simple_blend(
        model_keys=list(cfg.models),
        train_fe=train_fe,
        test_fe=test_fe,
        y=y,
        label_encoder=le,
        cfg=cfg,
        dirs=dirs,
        logger=logger,
    )

    logger.info("=" * 80)
    logger.info("ALL DONE")
    logger.info(f"Submissions: {dirs['submissions']}")
    logger.info(f"OOF: {dirs['oof']}")
    logger.info(f"Metrics: {dirs['metrics']}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

