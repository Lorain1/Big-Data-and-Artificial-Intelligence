#!/usr/bin/env python3
"""Fit the already-selected ROI HOG + Ridge pipeline and create submission.txt.

This script does not select models, tune parameters, use test labels, or emit any
additional predictions. It reuses registration and HOG functions from scripts
02/03 exactly, fits on all 57 labelled images, clips only to [0, 37] mm, and
performs strict submission checks.
"""
from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "train" / "images"
TEST_DIR = ROOT / "test" / "images"
LABEL_FILE = ROOT / "train" / "train.txt"
SAMPLE = ROOT / "sample_submission.txt"
OUT_DIR = ROOT / "outputs" / "final"
SUBMISSION = ROOT / "submission.txt"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


m02 = load_module("models02_submission", ROOT / "scripts" / "02_models.py")
m03 = load_module("final03_submission", ROOT / "scripts" / "03_final_model.py")


def parse_labels():
    rows = [line.split() for line in LABEL_FILE.read_text(encoding="utf-8").splitlines()]
    assert all(len(r) == 2 for r in rows)
    return {name: float(value) for name, value in rows}


def main():
    labels = parse_labels()
    train_paths = sorted(TRAIN_DIR.glob("*.jpg"), key=lambda p: int(p.stem))
    test_paths = sorted(TEST_DIR.glob("*.jpg"), key=lambda p: int(p.stem))
    assert len(train_paths) == 57, f"expected 57 train images, got {len(train_paths)}"
    assert len(test_paths) == 200, f"expected 200 test images, got {len(test_paths)}"
    expected_names = [f"{i}.jpg" for i in range(300, 500)]
    actual_names = [p.name for p in test_paths]
    assert actual_names == expected_names, "test images are not exactly 300.jpg..499.jpg"
    assert set(labels) == {p.name for p in train_paths}, "training label/image mismatch"

    # Reuse the exact stage-2 registration and stage-3 single-image HOG functions.
    train_rgb = [np.asarray(Image.open(p).convert("RGB")) for p in train_paths]
    y = np.asarray([labels[p.name] for p in train_paths], dtype=float)
    train_aligned, train_shifts = m02.register_images(train_rgb)
    X_train = m02.hog_features(train_aligned)

    ref_rgb = train_aligned[0]
    rx1, ry1, rx2, ry2 = m02.REGION
    import cv2
    ref_patch = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)[ry1:ry2, rx1:rx2]
    window = cv2.createHanningWindow((ref_patch.shape[1], ref_patch.shape[0]), cv2.CV_32F)
    tx1, ty1, tx2, ty2 = m02.TEMPLATE
    template = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)[ty1:ty2, tx1:tx2]

    X_test = []
    diagnostics = []
    for path in test_paths:
        with Image.open(path) as im:
            size = im.size
            rgb = np.asarray(im.convert("RGB"))
        assert size == (1920, 1080), f"unexpected test size for {path.name}: {size}"
        aligned, reg = m03.align_one(rgb, ref_patch, window)
        # single_hog is the exact 180x90 grayscale, 9-bin, 12x12-cell, 2x2-block HOG.
        X_test.append(m03.single_hog(aligned, cell=12))
        raw_dx, raw_dy, applied_dx, applied_dy, response, guarded = reg
        diagnostics.append({
            "filename": path.name,
            "registration_raw_dx": raw_dx,
            "registration_raw_dy": raw_dy,
            "registration_applied_dx": applied_dx,
            "registration_applied_dy": applied_dy,
            "registration_response": response,
            "registration_guarded": bool(guarded),
        })
    X_test = np.asarray(X_test, dtype=np.float32)

    # Exactly the existing candidate-alpha set from scripts/02_models.py.
    estimator = Pipeline([
        ("scale", StandardScaler()),
        ("reg", RidgeCV(alphas=m02.RIDGE_ALPHAS)),
    ])
    estimator.fit(X_train, y)
    alpha = float(estimator.named_steps["reg"].alpha_)
    raw = np.asarray(estimator.predict(X_test), dtype=float)
    assert raw.shape == (200,)
    assert np.isfinite(raw).all(), "raw predictions contain NaN/Inf"
    final = np.clip(raw, 0.0, 37.0)
    assert np.isfinite(final).all()
    changed = np.abs(final - raw) > 0

    pred_df = pd.DataFrame({
        "filename": actual_names,
        "raw_prediction_mm": raw,
        "final_prediction_mm": final,
    })
    pred_df = pred_df.merge(pd.DataFrame(diagnostics), on="filename", how="left", validate="one_to_one")
    pred_df.to_csv(OUT_DIR / "predictions_test.csv", index=False, float_format="%.9f")

    # Write the exact plain-text submission format, sorted 300 through 499.
    lines = [f"{name} {value:.6f}" for name, value in zip(actual_names, final)]
    SUBMISSION.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Strict read-back checks.
    parsed = SUBMISSION.read_text(encoding="utf-8").splitlines()
    token_re = re.compile(r"^\d+\.jpg -?\d+\.\d{6}$")
    parse_rows = []
    for line in parsed:
        parts = line.split(" ")
        assert len(parts) == 2 and token_re.match(line), f"invalid submission line: {line!r}"
        name, value = parts
        parse_rows.append((name, float(value)))
    parsed_names = [r[0] for r in parse_rows]
    parsed_values = np.asarray([r[1] for r in parse_rows], dtype=float)
    checks = {
        "line_count_200": len(parsed) == 200,
        "exact_expected_filenames": parsed_names == expected_names,
        "no_missing_filenames": len(set(expected_names) - set(parsed_names)) == 0,
        "no_duplicate_filenames": len(parsed_names) == len(set(parsed_names)),
        "no_extra_filenames": len(set(parsed_names) - set(expected_names)) == 0,
        "all_finite_raw": bool(np.isfinite(raw).all()),
        "all_finite_final": bool(np.isfinite(final).all()),
        "all_submission_values_finite": bool(np.isfinite(parsed_values).all()),
        "all_final_in_0_37": bool(((final >= 0) & (final <= 37)).all()),
        "all_submission_in_0_37": bool(((parsed_values >= 0) & (parsed_values <= 37)).all()),
        "six_decimal_format": all(token_re.match(line) for line in parsed),
        "readback_200_records": len(parse_rows) == 200,
        "readback_order_correct": parsed_names == expected_names,
    }
    assert all(checks.values()), checks

    bins = {
        "0_to_1_mm": int(np.sum((final >= 0) & (final < 1))),
        "1_to_3_mm": int(np.sum((final >= 1) & (final < 3))),
        "3_to_5_mm": int(np.sum((final >= 3) & (final < 5))),
        "5_to_7_5_mm": int(np.sum((final >= 5) & (final <= 7.5))),
        "above_7_5_mm": int(np.sum(final > 7.5)),
    }
    raw_below = int(np.sum(raw < 0)); raw_above = int(np.sum(raw > 37))
    stats = {
        "min": float(final.min()), "max": float(final.max()), "mean": float(final.mean()),
        "median": float(np.median(final)), "std": float(final.std(ddof=1)),
    }
    raw_stats = {
        "min": float(raw.min()), "max": float(raw.max()), "mean": float(raw.mean()),
        "median": float(np.median(raw)), "std": float(raw.std(ddof=1)),
    }
    check_lines = [
        "FINAL SUBMISSION READY",
        "",
        "Model configuration:",
        "ROI: x=900:1500, y=360:650",
        "Registration: scripts/02_models.py register_images + scripts/03_final_model.py align_one",
        "Input: grayscale ROI resized to 180x90",
        "HOG: orientations=9, pixels_per_cell=(12,12), cells_per_block=(2,2), block_norm=L2-Hys",
        "Scaler: StandardScaler",
        f"Regressor: RidgeCV, candidate alphas={m02.RIDGE_ALPHAS.tolist()}, selected alpha={alpha:.12g}",
        "Fit data: all 57 labelled training images",
        "Physical clipping: clip(prediction, 0, 37) only",
        "",
        "Dataset counts:",
        f"train_samples={len(train_paths)}",
        f"test_samples={len(test_paths)}",
        "",
        "Final prediction statistics (mm):",
        *(f"{k}={v:.9f}" for k, v in stats.items()),
        "",
        "Raw prediction statistics before physical clipping (mm):",
        *(f"{k}={v:.9f}" for k, v in raw_stats.items()),
        f"raw_below_0_mm={raw_below}",
        f"raw_above_37_mm={raw_above}",
        f"physical_clip_changed_count={int(changed.sum())}",
        "",
        "Final prediction bins:",
        *(f"{k}={v}" for k, v in bins.items()),
        "",
        "Submission checks:",
        *(f"{k}={str(v).upper()}" for k, v in checks.items()),
        "",
        f"submission_path={SUBMISSION}",
        f"predictions_csv_path={OUT_DIR / 'predictions_test.csv'}",
        f"registration_guarded_test_count={int(sum(d['registration_guarded'] for d in diagnostics))}",
    ]
    (OUT_DIR / "SUBMISSION_CHECK.txt").write_text("\n".join(check_lines) + "\n", encoding="utf-8")

    print("FINAL SUBMISSION READY")
    print("submission_path", SUBMISSION)
    print("rows", len(parsed), "checks_passed", all(checks.values()))
    print("final_stats", stats)
    print("raw_stats", raw_stats, "raw_clip_counts", raw_below, raw_above, "changed", int(changed.sum()))
    print("bins", bins)
    print("ridge_alpha", alpha)


if __name__ == "__main__":
    main()
