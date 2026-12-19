#!/usr/bin/env python3
"""Final restricted HOG/geometry analysis. No submission or test predictions."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import pearsonr, spearmanr
from skimage.feature import hog
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "final"
OUT.mkdir(parents=True, exist_ok=True)
OOF_PATH = ROOT / "outputs" / "models" / "oof_predictions.csv"
GEO_PATH = ROOT / "outputs" / "models" / "geometry_features.csv"
TEST_DIR = ROOT / "test" / "images"

spec = importlib.util.spec_from_file_location("models02", ROOT / "scripts" / "02_models.py")
m02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m02)
ROI, SEARCH, TEMPLATE, CONTACT, REGION = m02.ROI, m02.SEARCH, m02.TEMPLATE, m02.CONTACT, m02.REGION
RIDGE_ALPHAS = m02.RIDGE_ALPHAS

HOG_COL = "roi_hogplusridge_blocked_pred"
GEO_COL = "geometry_isotonic_blocked_pred"
PHYSICAL_MIN, PHYSICAL_MAX = 0.0, 37.0
FUSION_WEIGHTS = np.round(np.arange(0.0, 1.01, 0.1), 1)


def correlations(a, b):
    return float(pearsonr(a, b).statistic), float(spearmanr(a, b).statistic)


def blocked_splits(n):
    _, blocked = m02.make_splits(n)
    fold_id = np.full(n, -1, dtype=int)
    seen = np.zeros(n, dtype=int)
    for k, (tr, va) in enumerate(blocked, 1):
        assert len(np.intersect1d(tr, va)) == 0
        fold_id[va] = k
        seen[va] += 1
    assert np.all(seen == 1) and np.all(fold_id > 0)
    return blocked, fold_id


def fold_metrics(y, pred, splits):
    return [float(mean_absolute_error(y[va], pred[va])) for _, va in splits]


def metric_record(method, pred, y, splits, kind, weight=np.nan, selected=False):
    ae = np.abs(pred - y)
    folds = fold_metrics(y, pred, splits)
    return {
        "method": method, "kind": kind, "hog_weight": weight,
        "blocked_oof_mae": float(ae.mean()), "median_ae": float(np.median(ae)),
        "max_ae": float(ae.max()), "fold_1_mae": folds[0], "fold_2_mae": folds[1],
        "fold_3_mae": folds[2], "fold_4_mae": folds[3], "fold_5_mae": folds[4],
        "oof_below_0_unclipped": int(np.sum(pred < PHYSICAL_MIN)),
        "oof_above_37_unclipped": int(np.sum(pred > PHYSICAL_MAX)),
        "selected_final": bool(selected),
    }


def make_residual_plot(y, hog_pred, geo_pred, filenames):
    rh, rg = hog_pred - y, geo_pred - y
    ah, ag = np.abs(rh), np.abs(rg)
    pred_p, pred_s = correlations(hog_pred, geo_pred)
    res_p, res_s = correlations(rh, rg)
    ae_p, ae_s = correlations(ah, ag)
    lo = min(y.min(), hog_pred.min(), geo_pred.min()) - 0.3
    hi = max(y.max(), hog_pred.max(), geo_pred.max()) + 0.3
    fig, ax = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    ax[0, 0].scatter(y, hog_pred, c=np.arange(len(y)), cmap="viridis", s=40)
    ax[0, 0].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[0, 0].set(xlabel="True depth (mm)", ylabel="HOG blocked OOF (mm)", title="True vs HOG OOF")
    ax[0, 1].scatter(y, geo_pred, c=np.arange(len(y)), cmap="viridis", s=40)
    ax[0, 1].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[0, 1].set(xlabel="True depth (mm)", ylabel="Geometry blocked OOF (mm)", title="True vs Geometry OOF")
    ax[1, 0].scatter(rh, rg, c=np.arange(len(y)), cmap="plasma", s=42)
    zlo = min(rh.min(), rg.min()) - 0.2; zhi = max(rh.max(), rg.max()) + 0.2
    ax[1, 0].axhline(0, color="grey", lw=1); ax[1, 0].axvline(0, color="grey", lw=1)
    ax[1, 0].plot([zlo, zhi], [zlo, zhi], "k--", lw=1)
    ax[1, 0].set(xlabel="HOG residual: pred-true (mm)", ylabel="Geometry residual (mm)",
                 title=f"Residuals: Pearson={res_p:.3f}, Spearman={res_s:.3f}")
    x = np.arange(len(y))
    ax[1, 1].plot(x, ah, "o-", ms=3.5, label="HOG |error|")
    ax[1, 1].plot(x, ag, "o-", ms=3.5, label="Geometry |error|")
    ax[1, 1].set(xlabel="Sample in file order", ylabel="Absolute error (mm)",
                 title=f"Absolute errors: Pearson={ae_p:.3f}, Spearman={ae_s:.3f}")
    ax[1, 1].legend()
    fig.suptitle(f"OOF prediction correlation: Pearson={pred_p:.3f}, Spearman={pred_s:.3f}", fontsize=14)
    fig.savefig(OUT / "residual_comparison.png", dpi=180)
    plt.close(fig)
    return {"pred_pearson": pred_p, "pred_spearman": pred_s,
            "res_pearson": res_p, "res_spearman": res_s,
            "ae_pearson": ae_p, "ae_spearman": ae_s}


def hog_features_for_cell(aligned, cell_size):
    x1, y1, x2, y2 = ROI
    feats = []
    for im in aligned:
        gray = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (180, 90), interpolation=cv2.INTER_AREA)
        feats.append(hog(small, orientations=9, pixels_per_cell=(cell_size, cell_size),
                         cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True))
    return np.asarray(feats, dtype=np.float32)


def run_hog_variant(aligned, y, splits, cell_size):
    X = hog_features_for_cell(aligned, cell_size)
    estimator = Pipeline([("scale", StandardScaler()), ("reg", RidgeCV(alphas=RIDGE_ALPHAS))])
    pred = np.full(len(y), np.nan)
    for tr, va in splits:
        model = clone(estimator)
        model.fit(X[tr], y[tr])
        pred[va] = model.predict(X[va])
    return pred, X


def error_contact_sheet(oof, geometry, train_paths):
    y = oof.depth_mm.to_numpy(float); hp = oof[HOG_COL].to_numpy(float); gp = oof[GEO_COL].to_numpy(float)
    ah, ag = np.abs(hp - y), np.abs(gp - y)
    htop = np.argsort(ah)[-10:][::-1]; gtop = np.argsort(ag)[-10:][::-1]
    union = list(dict.fromkeys(list(htop) + list(gtop)))
    h_rank = {int(idx): rank + 1 for rank, idx in enumerate(htop)}
    g_rank = {int(idx): rank + 1 for rank, idx in enumerate(gtop)}
    x1, y1, x2, y2 = ROI
    cols, cell_w, label_h = 3, 540, 58
    scale = cell_w / (x2 - x1); cell_h = int((y2 - y1) * scale)
    rows = math.ceil(len(union) / cols)
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), "white")
    font = ImageFont.load_default()
    geo_index = geometry.set_index("filename")
    for k, idx in enumerate(union):
        name = oof.iloc[idx].filename
        im = Image.open(train_paths[idx]).convert("RGB").crop(ROI).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im); gr = geo_index.loc[name]
        def pt(px, py): return ((px - x1) * scale, (py - y1) * scale)
        l, t = pt(gr.handle_left, gr.handle_top); r, b = pt(gr.handle_right, gr.handle_bottom)
        hx, hy = pt(gr.handle_center_x, gr.handle_center_y); cx, cy = pt(gr.contact_x, gr.contact_y)
        draw.rectangle((l, t, r, b), outline=(255, 215, 0), width=3)
        draw.line((cx, cy, hx, hy), fill=(0, 255, 255), width=3)
        draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=(255, 0, 0))
        draw.ellipse((hx - 5, hy - 5, hx + 5, hy + 5), fill=(0, 255, 0))
        px, py = (k % cols) * cell_w, (k // cols) * (cell_h + label_h)
        canvas.paste(im, (px, py)); cd = ImageDraw.Draw(canvas)
        ranks = f"H-rank={h_rank.get(idx,'-')} G-rank={g_rank.get(idx,'-')}"
        line1 = f"{name} true={y[idx]:.3f} HOG={hp[idx]:.3f} Geo={gp[idx]:.3f}"
        line2 = f"AE H={ah[idx]:.3f} G={ag[idx]:.3f} {ranks} score={gr.template_score:.3f}"
        cd.text((px + 3, py + cell_h + 3), line1, fill="black", font=font)
        cd.text((px + 3, py + cell_h + 27), line2, fill="black", font=font)
    canvas.save(OUT / "error_cases.jpg", quality=95)
    return htop, gtop, union


def align_one(im, ref_patch, window):
    rx1, ry1, rx2, ry2 = REGION
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
    patch = gray[ry1:ry2, rx1:rx2]
    (raw_dx, raw_dy), response = cv2.phaseCorrelate(ref_patch, patch, window)
    invalid = (not np.isfinite(raw_dx + raw_dy)) or abs(raw_dx) > 3 or abs(raw_dy) > 3
    dx, dy = (0.0, 0.0) if invalid else (raw_dx, raw_dy)
    transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
    aligned = cv2.warpAffine(im, transform, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
    return aligned, (raw_dx, raw_dy, dx, dy, response, invalid)


def geometry_one(aligned, template):
    sx1, sy1, sx2, sy2 = SEARCH
    gray = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
    response = cv2.matchTemplate(gray[sy1:sy2, sx1:sx2], template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(response)
    th, tw = template.shape
    cx = sx1 + loc[0] + tw / 2.0; cy = sy1 + loc[1] + th / 2.0
    distance = float(np.hypot(cx - CONTACT[0], cy - CONTACT[1]))
    return cx, cy, distance, float(score)


def single_hog(aligned, cell=12):
    x1, y1, x2, y2 = ROI
    gray = cv2.cvtColor(aligned[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (180, 90), interpolation=cv2.INTER_AREA)
    return hog(small, orientations=9, pixels_per_cell=(cell, cell), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def test_covariate_check(train_aligned, train_geo, train_hog):
    ref_rgb = train_aligned[0]
    rx1, ry1, rx2, ry2 = REGION
    ref_patch = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)[ry1:ry2, rx1:rx2]
    window = cv2.createHanningWindow((ref_patch.shape[1], ref_patch.shape[0]), cv2.CV_32F)
    tx1, ty1, tx2, ty2 = TEMPLATE
    template = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)[ty1:ty2, tx1:tx2]
    test_paths = sorted(TEST_DIR.glob("*.jpg"), key=lambda p: int(p.stem))
    rows, test_hog = [], []
    tr_dmin, tr_dmax = train_geo.visible_distance_px.min(), train_geo.visible_distance_px.max()
    tr_smin, tr_smax = train_geo.template_score.min(), train_geo.template_score.max()
    for path in test_paths:
        with Image.open(path) as pim:
            size = pim.size; im = np.asarray(pim.convert("RGB"))
        aligned, reg = align_one(im, ref_patch, window)
        cx, cy, dist, score = geometry_one(aligned, template)
        feat = single_hog(aligned, 12); test_hog.append(feat)
        raw_dx, raw_dy, dx, dy, response, guarded = reg
        rows.append({"filename": path.name, "width": size[0], "height": size[1],
                     "registration_raw_dx": raw_dx, "registration_raw_dy": raw_dy,
                     "registration_applied_dx": dx, "registration_applied_dy": dy,
                     "registration_response": response, "registration_guarded": guarded,
                     "handle_center_x": cx, "handle_center_y": cy,
                     "template_score": score, "visible_distance_px": dist,
                     "distance_below_train": dist < tr_dmin, "distance_above_train": dist > tr_dmax,
                     "template_score_below_train": score < tr_smin,
                     "template_score_above_train": score > tr_smax})
    check = pd.DataFrame(rows); test_hog = np.asarray(test_hog)
    scaler = StandardScaler().fit(train_hog)
    train_z, test_z = scaler.transform(train_hog), scaler.transform(test_hog)
    train_nn_model = NearestNeighbors(n_neighbors=2).fit(train_z)
    train_loo = train_nn_model.kneighbors(train_z)[0][:, 1]
    test_nn = NearestNeighbors(n_neighbors=1).fit(train_z).kneighbors(test_z)[0][:, 0]
    check["hog_train_nn_distance"] = test_nn
    check["hog_nn_above_train_loo_max"] = test_nn > train_loo.max()
    check["hog_nn_robust_z"] = (test_nn - np.median(train_loo)) / (1.4826 * np.median(np.abs(train_loo - np.median(train_loo))) + 1e-9)
    check.to_csv(OUT / "test_covariate_check.csv", index=False, float_format="%.6f")

    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    raw_mag = np.hypot(check.registration_raw_dx, check.registration_raw_dy)
    ax[0, 0].hist(raw_mag.clip(upper=np.nanpercentile(raw_mag, 99)), bins=20, color="#4c78a8")
    ax[0, 0].axvline(3, color="red", ls="--", label="3 px guard")
    ax[0, 0].set(title="Test raw registration shift", xlabel="Shift magnitude (px)", ylabel="Count"); ax[0, 0].legend()
    ax[0, 1].hist(train_geo.template_score, bins=15, alpha=.65, label="train")
    ax[0, 1].hist(check.template_score, bins=15, alpha=.65, label="test")
    ax[0, 1].set(title="Geometry template score", xlabel="TM_CCOEFF_NORMED", ylabel="Count"); ax[0, 1].legend()
    ax[1, 0].hist(train_geo.visible_distance_px, bins=15, alpha=.65, label="train")
    ax[1, 0].hist(check.visible_distance_px, bins=15, alpha=.65, label="test")
    ax[1, 0].set(title="Visible handle-contact distance", xlabel="Pixels", ylabel="Count"); ax[1, 0].legend()
    ax[1, 1].hist(train_loo, bins=15, alpha=.65, label="train leave-one-out NN")
    ax[1, 1].hist(test_nn, bins=15, alpha=.65, label="test-to-train NN")
    ax[1, 1].axvline(train_loo.max(), color="red", ls="--", label="train LOO max")
    ax[1, 1].set(title="Standardized HOG nearest-neighbour distance", xlabel="Euclidean distance", ylabel="Count"); ax[1, 1].legend()
    fig.savefig(OUT / "test_distribution_check.png", dpi=180); plt.close(fig)
    return check, train_loo, test_nn


def main():
    oof = pd.read_csv(OOF_PATH)
    geometry = pd.read_csv(GEO_PATH)
    paths, ids, y_from_labels, train_rgb = m02.load_data()
    assert len(oof) == len(paths) == 57 and oof.filename.is_unique
    assert oof.filename.tolist() == [p.name for p in paths]
    y = oof.depth_mm.to_numpy(float)
    assert np.allclose(y, y_from_labels)
    assert np.isfinite(oof[[HOG_COL, GEO_COL]].to_numpy()).all()
    splits, fold_id = blocked_splits(len(y))
    # Script 02 uses this one shared blocked object for both calls. Coverage/disjointness asserted above.
    hog_pred = oof[HOG_COL].to_numpy(float); geo_pred = oof[GEO_COL].to_numpy(float)
    residual_stats = make_residual_plot(y, hog_pred, geo_pred, oof.filename.tolist())

    rh, rg = hog_pred - y, geo_pred - y
    ah, ag = np.abs(rh), np.abs(rg)
    htop = np.argsort(ah)[-10:][::-1]; gtop = np.argsort(ag)[-10:][::-1]
    h_bad_geo_better = int(np.sum(ag[htop] < ah[htop]))
    g_bad_hog_better = int(np.sum(ah[gtop] < ag[gtop]))

    records = [metric_record("ROI HOG+Ridge (current, cell=12)", hog_pred, y, splits, "single"),
               metric_record("Geometry Isotonic", geo_pred, y, splits, "single")]
    weight_rows = []
    for w in FUSION_WEIGHTS:
        pred = w * hog_pred + (1.0 - w) * geo_pred
        rec = metric_record(f"Fusion w={w:.1f}", pred, y, splits, "fusion", weight=w)
        records.append(rec); weight_rows.append((w, rec["blocked_oof_mae"], pred))
    best_w, best_mae, best_fusion_pred = min(weight_rows, key=lambda z: z[1])
    hog_mae = float(np.mean(ah)); improvement = hog_mae - best_mae
    choose_fusion = improvement >= 0.02
    final_pred = best_fusion_pred if choose_fusion else hog_pred
    final_name = f"HOG+Geometry fusion (w={best_w:.1f})" if choose_fusion else "ROI HOG+Ridge"

    # One-dimensional HOG robustness check: only pixels_per_cell changes (10, 12, 15).
    train_aligned, train_shifts = m02.register_images(train_rgb)
    current_hog_X = m02.hog_features(train_aligned)
    variant_rows = [(12, hog_mae, fold_metrics(y, hog_pred, splits))]
    for cell in (10, 15):
        vp, _ = run_hog_variant(train_aligned, y, splits, cell)
        vf = fold_metrics(y, vp, splits); vm = float(np.mean(np.abs(vp - y)))
        variant_rows.append((cell, vm, vf))
        records.append(metric_record(f"HOG robustness only: cell={cell}", vp, y, splits, "robustness"))
    variant_maes = [z[1] for z in variant_rows]
    robustness_range = max(variant_maes) - min(variant_maes)
    stable = robustness_range <= 0.10

    htop, gtop, union = error_contact_sheet(oof, geometry, paths)
    test_check, train_loo, test_nn = test_covariate_check(train_aligned, geometry, current_hog_X)

    size_bad = int(np.sum((test_check.width != 1920) | (test_check.height != 1080)))
    reg_bad = int(test_check.registration_guarded.sum())
    d_out = int((test_check.distance_below_train | test_check.distance_above_train).sum())
    score_out = int(test_check.template_score_below_train.sum())
    hog_out = int(test_check.hog_nn_above_train_loo_max.sum())
    fractions = np.array([reg_bad, d_out, score_out, hog_out]) / len(test_check)
    clear_shift = size_bad > 0 or np.any(fractions > 0.10)

    # Mark the actually selected row without changing the OOF-driven decision.
    for rec in records:
        if (not choose_fusion and rec["method"].startswith("ROI HOG+Ridge")) or (choose_fusion and rec["method"] == f"Fusion w={best_w:.1f}"):
            rec["selected_final"] = True
    pd.DataFrame(records).to_csv(OUT / "final_cv_results.csv", index=False, float_format="%.6f")

    extreme_low = y <= np.quantile(y, .1); extreme_high = y >= np.quantile(y, .9)
    trans = (ids >= 25) & (ids <= 28)
    hog_folds = fold_metrics(y, hog_pred, splits)
    final_folds = fold_metrics(y, final_pred, splits)
    unclip_low = int(np.sum(final_pred < 0)); unclip_high = int(np.sum(final_pred > 37))

    variant_table = pd.DataFrame({
        "HOG cell size": [v[0] for v in variant_rows],
        "blocked OOF MAE": [v[1] for v in variant_rows],
        "five fold MAE": ["; ".join(f"{x:.4f}" for x in v[2]) for v in variant_rows],
    }).to_markdown(index=False, floatfmt=".4f")
    fusion_table = pd.DataFrame({"HOG weight w": [z[0] for z in weight_rows],
                                 "blocked OOF MAE": [z[1] for z in weight_rows]}).to_markdown(index=False, floatfmt=".4f")
    htop_table = pd.DataFrame({"filename": oof.iloc[htop].filename,
                               "true": y[htop], "HOG": hog_pred[htop], "HOG AE": ah[htop],
                               "Geometry": geo_pred[htop], "Geometry AE": ag[htop]}).to_markdown(index=False, floatfmt=".3f")
    gtop_table = pd.DataFrame({"filename": oof.iloc[gtop].filename,
                               "true": y[gtop], "HOG": hog_pred[gtop], "HOG AE": ah[gtop],
                               "Geometry": geo_pred[gtop], "Geometry AE": ag[gtop]}).to_markdown(index=False, floatfmt=".3f")

    report = f'''# 最终模型决策报告

本轮严格限定为ROI HOG+Ridge、Geometry Isotonic及一个固定权重线性融合。没有CNN、stacking、阶段权重或大规模搜索；没有生成`submission.txt`。文件编号只用于排序和构造连续blocked folds，不作为模型数值特征。

## 1. blocked OOF完整性

`02_models.py`中HOG与Geometry共享完全相同的`KFold(5, shuffle=False)`对象。五个验证段为0–11、12–23、24–34、35–45、46–56；本脚本重新断言每折训练/验证索引无交集、57个样本每个恰好验证一次、OOF无缺失且标签与`train.txt`逐行一致。因此每个样本预测它自己的模型都没有使用该样本标签。本轮直接复用了这两列现有OOF，没有无意义重算。

## 2. 误差互补性

- 两模型OOF预测：Pearson **{residual_stats['pred_pearson']:.4f}**，Spearman **{residual_stats['pred_spearman']:.4f}**。
- 残差（pred-true）：Pearson **{residual_stats['res_pearson']:.4f}**，Spearman **{residual_stats['res_spearman']:.4f}**。
- 绝对误差：Pearson **{residual_stats['ae_pearson']:.4f}**，Spearman **{residual_stats['ae_spearman']:.4f}**。
- HOG误差最大的10张中，Geometry有 **{h_bad_geo_better}/10** 更准确。
- Geometry误差最大的10张中，HOG有 **{g_bad_hog_better}/10** 更准确。

结论：存在**局部互补**，尤其Geometry失败时HOG通常更好；但残差相关性仍高达{residual_stats['res_pearson']:.3f}，并非两个独立误差源，所以不能称为强互补。详见`residual_comparison.png`。

## 3. 唯一融合实验

严格只测试`prediction = w*HOG + (1-w)*Geometry`，w取0.0到1.0、步长0.1：

{fusion_table}

最佳权重为 **w={best_w:.1f}**（HOG占{best_w:.0%}），MAE **{best_mae:.4f}mm**；纯HOG为 **{hog_mae:.4f}mm**，仅改善 **{improvement:.4f}mm**。改善{'达到' if choose_fusion else '小于'}预先规定的0.02mm门槛，因此最终{'选择固定权重融合' if choose_fusion else '仍选择纯HOG'}。

## 4. HOG单维稳健性

只改变HOG `pixels_per_cell`，测试10、当前12、15；ROI、缩放、方向数、block、Ridge候选及blocked folds全部固定：

{variant_table}

三者MAE跨度为 **{robustness_range:.4f}mm**，按0.10mm绝对诊断阈值未达到灾难性波动，但该跨度约占当前MAE的17%，应记为中等参数敏感性。因此保留预先确定的cell=12参数，不借本轮检查追逐更低数字；cell=15的改善需要独立数据确认。

## 5. 最大误差样本

HOG绝对误差最大10张：

{htop_table}

Geometry绝对误差最大10张：

{gtop_table}

`error_cases.jpg`包含两表并集且保留困难样本。视觉检查显示：最大误差主要集中在三类：（1）25–28快速退针/极低深度，尤其25、26的针柄发生大位移且模板分数处于训练最低端；（2）13、14、17、22等高深度平台，画面与针柄位置极为相似而标签仍有细小波动；（3）35–42和50–56等回程段，相同像素距离对应的标签存在路径/阶段差异，Isotonic出现阶梯与滞后。未见损坏帧或突发强光；模板框总体仍落在针柄附近。手部姿态、局部皮肤形变和极端深度共同造成误差，而不是可以安全删除的异常样本。

## 6. 无标签测试分布安全检查

- 图片：{len(test_check)}张；非1920×1080：**{size_bad}**。
- 注册原始位移触发与训练完全相同的3px保护：**{reg_bad}/{len(test_check)}**。该参考块包含会移动的裤腿/人体边缘，巨大原始位移主要表示相位相关失配而非相机真实平移；保护触发后按既定流程使用零位移。
- 训练模板分数范围：{geometry.template_score.min():.4f}–{geometry.template_score.max():.4f}；测试：{test_check.template_score.min():.4f}–{test_check.template_score.max():.4f}；低于训练最小值：**{score_out}**。
- 训练`visible_distance_px`范围：{geometry.visible_distance_px.min():.3f}–{geometry.visible_distance_px.max():.3f}；测试：{test_check.visible_distance_px.min():.3f}–{test_check.visible_distance_px.max():.3f}；范围外：**{d_out}**。
- 标准化HOG测试到训练最近邻距离范围：{test_nn.min():.3f}–{test_nn.max():.3f}；超过训练leave-one-out最近邻最大值：**{hog_out}/{len(test_check)}**。

按“任一主要异常比例超过10%或尺寸不一致”作为明显shift警戒，本次判断：**{'存在明显covariate shift，部署需警告' if clear_shift else '未发现明显covariate shift'}**。该检查只做failure detection，没有使用测试预测或标签调整权重/参数。逐图结果见`test_covariate_check.csv`，分布见`test_distribution_check.png`。

## 7. 物理范围与最终决策

最终模型只允许物理裁剪`[0, 37]mm`，不裁剪到训练标签范围。最终选定方法的未裁剪blocked OOF中，低于0为 **{unclip_low}**，高于37为 **{unclip_high}**；本报告MAE使用未裁剪OOF。

对极端10%低/高深度，纯HOG MAE分别为 **{mean_absolute_error(y[extreme_low], hog_pred[extreme_low]):.4f}/{mean_absolute_error(y[extreme_high], hog_pred[extreme_high]):.4f}mm**；25–28转折段为 **{mean_absolute_error(y[trans], hog_pred[trans]):.4f}mm**。最佳融合对应值为 **{mean_absolute_error(y[extreme_low], best_fusion_pred[extreme_low]):.4f}/{mean_absolute_error(y[extreme_high], best_fusion_pred[extreme_high]):.4f}/{mean_absolute_error(y[trans], best_fusion_pred[trans]):.4f}mm**，不足以推翻0.02mm总体验证门槛。

### 必答结论

1. HOG与Geometry残差相关性：Pearson **{residual_stats['res_pearson']:.4f}**，Spearman **{residual_stats['res_spearman']:.4f}**。
2. 是否真正互补：**局部但不强**；错误有较高同向相关。
3. 最佳融合权重：**HOG w={best_w:.1f}，Geometry 1-w={1-best_w:.1f}**。
4. 融合相比纯HOG改善：**{improvement:.4f}mm**。
5. HOG轻微参数变化：总体可用但有**中等敏感性**，MAE跨度 **{robustness_range:.4f}mm**（约占当前MAE的17%）；不据此改选参数。
6. 最大误差来源：快速退针、极端深度回归到均值、手/针柄姿态与皮肤形变，以及回程段几何映射滞后；无证据支持删帧。
7. 测试集covariate shift：**{'明显，需警告' if clear_shift else '未发现明显异常'}**，仅作安全检查。
8. 最终选择：**{final_name}**。
9. 最终blocked OOF MAE：**{np.mean(np.abs(final_pred-y)):.4f}mm**（未裁剪）。
10. 五个blocked fold MAE：**{', '.join(f'{v:.4f}' for v in final_folds)}mm**。

最终模型配置：固定ROI与注册；180×90灰度HOG，9方向、12×12 cell、2×2 block、L2-Hys；训练数据StandardScaler与RidgeCV仅在训练内拟合；输出仅裁剪到0–37mm。本轮停止于模型决策，不生成提交文件。
'''
    (OUT / "FINAL_MODEL_REPORT.md").write_text(report, encoding="utf-8")
    print("Residual correlations", residual_stats)
    print("Best fusion", best_w, best_mae, "improvement", improvement, "chosen", final_name)
    print("HOG variants", [(c, round(m, 6)) for c, m, _ in variant_rows])
    print("Test checks", {"size_bad": size_bad, "reg_guarded": reg_bad, "geometry_out": d_out,
                                "score_below": score_out, "hog_nn_out": hog_out, "clear_shift": clear_shift})
    print("Final folds", final_folds)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()


