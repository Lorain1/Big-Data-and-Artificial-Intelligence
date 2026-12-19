#!/usr/bin/env python3
"""Interpretable small-sample models for needle insertion depth.

No test predictions are produced. Filename is used only to sort frames and form
contiguous folds / sequence neighbours; it is never a numeric model feature.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import pearsonr, spearmanr
from skimage.feature import hog
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "train" / "images"
LABEL_FILE = ROOT / "train" / "train.txt"
OUT = ROOT / "outputs" / "models"
OUT.mkdir(parents=True, exist_ok=True)

# Fixed, manually verified coordinates in original 1920x1080 pixels.
ROI = (900, 360, 1500, 650)          # needle + handle + contact + nearby hand
SEARCH = (950, 390, 1450, 610)       # handle template search window
TEMPLATE = (1070, 440, 1170, 525)    # handle/needle-seat patch in frame 0
CONTACT = (1000.0, 520.0)            # stable skin puncture anchor (semi-manual)
REGION = (0, 0, 900, 300)            # static background for translation registration
RIDGE_ALPHAS = np.array([0.1, 1.0, 10.0, 100.0])


def load_data():
    label_rows = [line.split() for line in LABEL_FILE.read_text(encoding="utf-8").splitlines()]
    labels = {name: float(value) for name, value in label_rows}
    paths = sorted(TRAIN_DIR.glob("*.jpg"), key=lambda p: int(p.stem))
    ids = np.array([int(p.stem) for p in paths], dtype=int)
    y = np.array([labels[p.name] for p in paths], dtype=float)
    rgb = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    return paths, ids, y, rgb


def register_images(rgb):
    """Translation-only registration to frame 0 using a static background patch."""
    x1, y1, x2, y2 = REGION
    ref = cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY).astype(np.float32)[y1:y2, x1:x2]
    win = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F)
    aligned, shifts = [], []
    for im in rgb:
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        patch = gray[y1:y2, x1:x2]
        (dx, dy), response = cv2.phaseCorrelate(ref, patch, win)
        # The audit found subpixel shifts. Guard against any phase-correlation failure.
        if not np.isfinite(dx + dy) or abs(dx) > 3 or abs(dy) > 3:
            dx = dy = 0.0
        transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
        warped = cv2.warpAffine(im, transform, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
        aligned.append(warped)
        shifts.append((dx, dy, response))
    return aligned, np.asarray(shifts, dtype=float)


def match_geometry(aligned):
    """Find the needle handle using fixed-reference template matching.

    The shaft axis is inferred from the detected handle centre to the stable skin
    puncture anchor. This is intentionally semi-automatic and is not presented as
    a fully reliable independent contact-point detector.
    """
    tx1, ty1, tx2, ty2 = TEMPLATE
    sx1, sy1, sx2, sy2 = SEARCH
    reference_gray = cv2.cvtColor(aligned[0], cv2.COLOR_RGB2GRAY)
    template = reference_gray[ty1:ty2, tx1:tx2]
    th, tw = template.shape
    rows = []
    for im in aligned:
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        search = gray[sy1:sy2, sx1:sx2]
        response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(response)
        left, top = sx1 + loc[0], sy1 + loc[1]
        cx, cy = left + tw / 2.0, top + th / 2.0
        dx, dy = cx - CONTACT[0], cy - CONTACT[1]
        distance = float(np.hypot(dx, dy))
        angle = float(np.degrees(np.arctan2(dy, dx)))
        rows.append((left, top, left + tw, top + th, cx, cy, CONTACT[0], CONTACT[1],
                     distance, angle, score))
    columns = ["handle_left", "handle_top", "handle_right", "handle_bottom",
               "handle_center_x", "handle_center_y", "contact_x", "contact_y",
               "visible_distance_px", "axis_angle_deg", "template_score"]
    return pd.DataFrame(rows, columns=columns), template


def make_roi_figure(image):
    im = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    boxes = [
        (ROI, (0, 255, 0), "MODEL ROI (900,360)-(1500,650)"),
        (SEARCH, (255, 180, 0), "handle search"),
        (TEMPLATE, (0, 180, 255), "frame-0 template"),
        (REGION, (255, 0, 255), "registration patch"),
    ]
    for box, color, text in boxes:
        draw.rectangle(box, outline=color, width=6)
        x1, y1, _, _ = box
        draw.rectangle((x1, max(0, y1 - 24), x1 + 310, y1), fill=(0, 0, 0))
        draw.text((x1 + 3, max(0, y1 - 20)), text, fill=color, font=font)
    cx, cy = CONTACT
    draw.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(255, 0, 0))
    draw.text((cx + 12, cy - 10), "fixed contact anchor (1000,520)", fill=(255, 0, 0), font=font)
    im.thumbnail((1280, 720), Image.Resampling.LANCZOS)
    im.save(OUT / "roi_definition.jpg", quality=95)


def geometry_contact_sheet(aligned, geo, paths, y):
    x1, y1, x2, y2 = ROI
    cols, cell_w = 5, 360
    scale = cell_w / (x2 - x1)
    cell_h = int((y2 - y1) * scale)
    label_h = 34
    rows = math.ceil(len(aligned) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), "white")
    font = ImageFont.load_default()
    for i, (imarr, row) in enumerate(zip(aligned, geo.itertuples(index=False))):
        im = Image.fromarray(imarr).crop(ROI).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im)
        def point(px, py): return ((px - x1) * scale, (py - y1) * scale)
        hx, hy = point(row.handle_center_x, row.handle_center_y)
        cx, cy = point(row.contact_x, row.contact_y)
        l, t = point(row.handle_left, row.handle_top)
        r, b = point(row.handle_right, row.handle_bottom)
        draw.rectangle((l, t, r, b), outline=(255, 215, 0), width=2)
        draw.line((cx, cy, hx, hy), fill=(0, 255, 255), width=3)
        draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=(255, 0, 0))
        draw.ellipse((hx - 4, hy - 4, hx + 4, hy + 4), fill=(0, 255, 0))
        px, py = (i % cols) * cell_w, (i // cols) * (cell_h + label_h)
        sheet.paste(im, (px, py))
        sd = ImageDraw.Draw(sheet)
        sd.text((px + 3, py + cell_h + 3),
                f"{paths[i].name} y={y[i]:.3f} d={row.visible_distance_px:.1f}px m={row.template_score:.2f}",
                fill="black", font=font)
    sheet.save(OUT / "geometry_detection.jpg", quality=95)


def pixel_features(aligned):
    x1, y1, x2, y2 = ROI
    result = []
    for im in aligned:
        gray = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (96, 48), interpolation=cv2.INTER_AREA)
        result.append(small.astype(np.float32) / 255.0)
    return np.asarray(result)


def hog_features(aligned):
    x1, y1, x2, y2 = ROI
    result = []
    for im in aligned:
        gray = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (180, 90), interpolation=cv2.INTER_AREA)
        result.append(hog(small, orientations=9, pixels_per_cell=(12, 12),
                          cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True))
    return np.asarray(result, dtype=np.float32)


def difference_features(aligned):
    """Image-only statistics against fixed reference frame 0 inside the model ROI."""
    x1, y1, x2, y2 = ROI
    grays = [cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY).astype(np.float32) for im in aligned]
    ref = grays[0]
    rows = []
    yy, xx = np.mgrid[0:ref.shape[0], 0:ref.shape[1]]
    for g in grays:
        d = np.abs(g - ref)
        total = d.sum() + 1e-6
        edge_d = np.abs(cv2.Laplacian(g, cv2.CV_32F) - cv2.Laplacian(ref, cv2.CV_32F))
        q = np.percentile(d, [50, 75, 90, 95, 99])
        rows.append([d.mean(), d.std(), d.max(), *q,
                     np.mean(d > 3), np.mean(d > 7), np.mean(d > 15), np.mean(d > 30),
                     (d * xx).sum() / total, (d * yy).sum() / total,
                     edge_d.mean(), edge_d.std()])
    names = ["diff_mean", "diff_std", "diff_max", "diff_q50", "diff_q75", "diff_q90",
             "diff_q95", "diff_q99", "frac_gt3", "frac_gt7", "frac_gt15", "frac_gt30",
             "diff_centroid_x", "diff_centroid_y", "edge_diff_mean", "edge_diff_std"]
    return np.asarray(rows, dtype=np.float32), names


def make_splits(n):
    indices = np.arange(n)
    shuffled = list(KFold(5, shuffle=True, random_state=20260922).split(indices))
    blocked = list(KFold(5, shuffle=False).split(indices))
    return shuffled, blocked


def predict_estimator(estimator, X, y, splits):
    pred = np.full(len(y), np.nan)
    fold_mae = []
    for train_idx, val_idx in splits:
        model = clone(estimator)
        model.fit(X[train_idx], y[train_idx])
        fold_pred = model.predict(X[val_idx])
        pred[val_idx] = fold_pred
        fold_mae.append(mean_absolute_error(y[val_idx], fold_pred))
    return pred, fold_mae


def predict_baseline(y, splits, statistic):
    pred = np.full(len(y), np.nan); fold_mae = []
    for train_idx, val_idx in splits:
        value = float(np.mean(y[train_idx]) if statistic == "mean" else np.median(y[train_idx]))
        pred[val_idx] = value
        fold_mae.append(mean_absolute_error(y[val_idx], pred[val_idx]))
    return pred, fold_mae


def predict_isotonic(x, y, splits):
    pred = np.full(len(y), np.nan); fold_mae = []
    for train_idx, val_idx in splits:
        model = IsotonicRegression(increasing="auto", out_of_bounds="clip")
        model.fit(x[train_idx], y[train_idx])
        pred[val_idx] = model.predict(x[val_idx])
        fold_mae.append(mean_absolute_error(y[val_idx], pred[val_idx]))
    return pred, fold_mae


def sequence_smooth(pred, ids):
    """Three-frame [0.25, 0.5, 0.25] smoothing using order only, never ID values."""
    out = pred.copy()
    for i in range(len(pred)):
        values, weights = [pred[i]], [0.5]
        if i > 0 and ids[i] == ids[i - 1] + 1:
            values.append(pred[i - 1]); weights.append(0.25)
        if i + 1 < len(pred) and ids[i + 1] == ids[i] + 1:
            values.append(pred[i + 1]); weights.append(0.25)
        out[i] = np.average(values, weights=weights)
    return out


def metrics_row(method, spred, bpred, sfolds, bfolds, y):
    ae = np.abs(y - bpred)
    return {
        "Method": method,
        "Shuffled CV MAE": float(np.mean(sfolds)),
        "Blocked CV MAE": float(np.mean(bfolds)),
        "OOF MAE": float(np.mean(ae)),
        "Median AE": float(np.median(ae)),
        "Max AE": float(np.max(ae)),
        "Shuffled fold MAE": "; ".join(f"{v:.4f}" for v in sfolds),
        "Blocked fold MAE": "; ".join(f"{v:.4f}" for v in bfolds),
    }


def main():
    paths, ids, y, rgb = load_data()
    aligned, shifts = register_images(rgb)
    geo, _ = match_geometry(aligned)
    geo.insert(0, "filename", [p.name for p in paths])
    geo.insert(1, "depth_mm", y)
    geo.to_csv(OUT / "geometry_features.csv", index=False, float_format="%.6f")
    make_roi_figure(aligned[27])
    geometry_contact_sheet(aligned, geo.drop(columns=["filename", "depth_mm"]), paths, y)

    # Candidate feature correlations are descriptive only, not feature selection via CV labels.
    corr_rows = []
    for name in ["visible_distance_px", "handle_center_x", "handle_center_y", "axis_angle_deg", "template_score"]:
        values = geo[name].to_numpy(float)
        corr_rows.append((name, pearsonr(values, y).statistic, spearmanr(values, y).statistic))
    pd.DataFrame(corr_rows, columns=["feature", "pearson", "spearman"]).to_csv(
        OUT / "geometry_feature_correlations.csv", index=False, float_format="%.6f")

    pix = pixel_features(aligned)
    Xpix = pix.reshape(len(pix), -1)
    Xhog = hog_features(aligned)
    Xdiff, diff_names = difference_features(aligned)
    Xgeo = geo[["visible_distance_px"]].to_numpy(float)
    shuffled, blocked = make_splits(len(y))

    models = {
        "Geometry Linear": (LinearRegression(), Xgeo, "estimator"),
        "Geometry Huber": (Pipeline([("scale", StandardScaler()),
                                      ("reg", HuberRegressor(epsilon=1.35, alpha=0.01, max_iter=2000))]), Xgeo, "estimator"),
        "Geometry Isotonic": (None, Xgeo[:, 0], "isotonic"),
        "ROI pixels PCA+Ridge": (Pipeline([("scale", StandardScaler()),
                                            ("pca", PCA(n_components=12, random_state=20260922)),
                                            ("reg", RidgeCV(alphas=RIDGE_ALPHAS))]), Xpix, "estimator"),
        "ROI HOG+Ridge": (Pipeline([("scale", StandardScaler()),
                                     ("reg", RidgeCV(alphas=RIDGE_ALPHAS))]), Xhog, "estimator"),
        "ROI reference-diff stats+Ridge": (Pipeline([("scale", StandardScaler()),
                                                      ("reg", RidgeCV(alphas=RIDGE_ALPHAS))]), Xdiff, "estimator"),
    }

    all_predictions = {}
    comparison = []
    for method, statistic in [("Baseline mean", "mean"), ("Baseline median", "median")]:
        sp, sf = predict_baseline(y, shuffled, statistic)
        bp, bf = predict_baseline(y, blocked, statistic)
        all_predictions[method] = (sp, bp)
        comparison.append(metrics_row(method, sp, bp, sf, bf, y))

    for method, (est, X, kind) in models.items():
        if kind == "isotonic":
            sp, sf = predict_isotonic(X, y, shuffled); bp, bf = predict_isotonic(X, y, blocked)
        else:
            sp, sf = predict_estimator(est, X, y, shuffled); bp, bf = predict_estimator(est, X, y, blocked)
        all_predictions[method] = (sp, bp)
        comparison.append(metrics_row(method, sp, bp, sf, bf, y))

    # Auxiliary sequence experiment on the primary 1-D geometric model only.
    base_sp, base_bp = all_predictions["Geometry Linear"]
    seq_sp = sequence_smooth(base_sp, ids); seq_bp = sequence_smooth(base_bp, ids)
    sf = [mean_absolute_error(y[v], seq_sp[v]) for _, v in shuffled]
    bf = [mean_absolute_error(y[v], seq_bp[v]) for _, v in blocked]
    seq_name = "Geometry Linear + sequence smoothing"
    all_predictions[seq_name] = (seq_sp, seq_bp)
    comparison.append(metrics_row(seq_name, seq_sp, seq_bp, sf, bf, y))

    comp = pd.DataFrame(comparison).sort_values("Blocked CV MAE", ignore_index=True)
    comp.to_csv(OUT / "model_comparison.csv", index=False, float_format="%.6f")

    oof = pd.DataFrame({"filename": [p.name for p in paths], "depth_mm": y})
    for method, (sp, bp) in all_predictions.items():
        slug = method.lower().replace("+", "plus").replace(" ", "_").replace("-", "_")
        oof[f"{slug}_shuffled_pred"] = sp
        oof[f"{slug}_blocked_pred"] = bp
        oof[f"{slug}_blocked_abs_error"] = np.abs(y - bp)
    oof.to_csv(OUT / "oof_predictions.csv", index=False, float_format="%.6f")

    # Diagnostics for the rapid 25-28 transition.
    transition = np.where((ids >= 25) & (ids <= 28))[0]
    trans_rows = []
    for method, (_, bp) in all_predictions.items():
        trans_rows.append((method, mean_absolute_error(y[transition], bp[transition]),
                           ", ".join(f"{ids[i]}:{bp[i]:.2f}" for i in transition)))
    trans = pd.DataFrame(trans_rows, columns=["method", "MAE on frames 25-28", "blocked predictions"])

    best_single = comp[~comp["Method"].str.contains("sequence")].iloc[0]
    seq_row = comp[comp["Method"] == seq_name].iloc[0]
    geom_corr = pd.DataFrame(corr_rows, columns=["feature", "pearson", "spearman"])
    top_corr = geom_corr.iloc[np.argmax(np.abs(geom_corr["spearman"].to_numpy()))]
    mean_row = comp[comp["Method"] == "Baseline mean"].iloc[0]
    pca_row = comp[comp["Method"] == "ROI pixels PCA+Ridge"].iloc[0]
    shuffled_gap = float(best_single["Blocked CV MAE"] - best_single["Shuffled CV MAE"])

    # Select two next-round candidates: best geometry/calibration family + best appearance family,
    # excluding sequence if it did not improve blocked CV.
    geo_candidates = comp[comp["Method"].str.startswith("Geometry") & ~comp["Method"].str.contains("sequence")]
    appearance_candidates = comp[comp["Method"].str.startswith("ROI")]
    pick1 = geo_candidates.iloc[0]["Method"]
    pick2 = appearance_candidates.iloc[0]["Method"]
    geom_linear_blocked = float(comp[comp["Method"] == "Geometry Linear"].iloc[0]["Blocked CV MAE"])
    seq_gain = geom_linear_blocked - float(seq_row["Blocked CV MAE"])
    seq_improves = seq_gain >= max(0.05, 0.05 * geom_linear_blocked)

    table_cols = ["Method", "Shuffled CV MAE", "Blocked CV MAE", "OOF MAE", "Median AE", "Max AE"]
    table = comp[table_cols].copy()
    for c in table_cols[1:]: table[c] = table[c].map(lambda v: f"{v:.4f}")
    md_table = table.to_markdown(index=False)
    corr_table = geom_corr.assign(pearson=lambda d: d.pearson.map(lambda v: f"{v:.4f}"),
                                  spearman=lambda d: d.spearman.map(lambda v: f"{v:.4f}")).to_markdown(index=False)
    trans_table = trans.to_markdown(index=False)

    report = f'''# 针刺深度小样本模型报告

本轮只使用57张训练图建立少量可解释候选模型，没有读取测试标签、没有微调/训练CNN，也没有生成测试集提交。文件编号仅用于排序、连续分块和识别相邻帧，从未作为数值模型特征。

## 1. ROI与注册

固定模型ROI（原图坐标，左闭右开）：**x=900:1500, y=360:650**，尺寸600×290。它覆盖针轴、针柄/针座、皮肤接触区及操作者手部与针连接处，基本排除左侧裤腿、下方床铺及大部分背景。示意图见 `roi_definition.jpg`。

注册使用静态背景块 x=0:900, y=0:300，对齐到训练帧0，仅估计平移；估计位移幅值中位数为 **{np.median(np.linalg.norm(shifts[:, :2], axis=1)):.4f}px**，最大值 **{np.max(np.linalg.norm(shifts[:, :2], axis=1)):.4f}px**。这再次支持固定机位，但仍保留注册步骤。

## 2. 几何检测

帧0中 x=1070:1170, y=440:525 的针柄/针座纹理作为固定模板，在 x=950:1450, y=390:610 内匹配；皮肤接触锚点半自动固定为 **(1000, 520)**。从锚点到匹配针柄中心的线定义针轴及“可见投影距离”。`geometry_detection.jpg` 对57张图全部叠加：黄色框=模板匹配，绿色点=针柄中心，红点=固定接触锚点，青线=推断针轴。

这不是伪装成全自动接触点检测：接触点细小、被皮肤/针遮挡，逐帧Canny/Hough会被橙色导线、衣物和手指边缘干扰。受约束Hough最长线的Pearson仅约0.33，因此未将其包装成可靠针轴长度。模板匹配分数范围 **{geo.template_score.min():.3f}–{geo.template_score.max():.3f}**，57张均得到检测。

候选几何量与真实深度相关性：

{corr_table}

最高单调相关量是 **{top_corr['feature']}**（Pearson={top_corr['pearson']:.4f}, Spearman={top_corr['spearman']:.4f}）。距离与深度呈强负相关：针刺越深，针柄越靠近固定接触点，外露投影距离越短。针总长37mm只提供物理方向约束；由于透视、针柄模板中心偏移和接触点固定，本轮没有强行用37mm做像素/mm硬换算，而是在训练fold内校准。

## 3. 特征与模型

- Baseline mean/median：每个fold只用该fold训练标签计算。
- Geometry Linear / Huber / Isotonic：只用单一 `visible_distance_px`，不使用编号。
- ROI pixels PCA+Ridge：注册ROI灰度缩放到96×48；`StandardScaler -> PCA(12) -> RidgeCV` 全部在外层训练fold内部拟合。
- ROI HOG+Ridge：注册ROI缩放到180×90提取固定HOG；Scaler和RidgeCV在fold内部拟合。
- ROI reference-diff stats+Ridge：相对固定参考帧0的ROI差分分位数、阈值面积、质心和边缘差；Scaler/RidgeCV在fold内部拟合。
- Sequence smoothing：只对Geometry Linear OOF预测按前后帧做[0.25,0.5,0.25]平滑；编号只决定邻接关系。

Ridge只在预设的 {RIDGE_ALPHAS.tolist()} 四个alpha中选择，没有大规模搜索。未运行ResNet，因为几何关系已经很强，且本轮重点是验证几何/固定机位方法。

## 4. 验证设计

同时使用固定随机种子的shuffled 5-fold，以及按编号排序、每个连续片段整体作为验证集的blocked 5-fold。报告中的OOF、Median AE、Max AE均指更保守的blocked OOF汇总；每fold精确值在 `model_comparison.csv`。

最佳单图方法 **{best_single['Method']}**：shuffled MAE {best_single['Shuffled CV MAE']:.4f}，blocked MAE {best_single['Blocked CV MAE']:.4f}，差值 {shuffled_gap:+.4f}mm。若blocked显著变差，意味着随机CV让近重复/相邻视频帧跨越训练与验证，产生乐观估计；模型可能识别了阶段外观而非跨阶段稳定物理规律。

## 5. 重点诊断回答

1. **相关性最高的几何量**：`{top_corr['feature']}`，数值见上表。实际最有物理意义的是针柄中心到固定皮肤接触锚点的可见投影距离。
2. **是否能看到深度增加对应像素规律？** 能。联系表和检测图显示：深度增加时针柄向接触点靠近、外露针轴投影缩短；其Pearson/Spearman均为强负相关。
3. **25–28快速变化能否捕捉？** blocked OOF结果如下。该段真实深度从5.36降至0.73mm，模板检测轨迹同步拉长；各模型预测列如表，不能只凭整体MAE掩盖转折误差。

{trans_table}

4. **ROI PCA/Ridge是否明显优于均值/中位数？** blocked MAE：PCA/Ridge={pca_row['Blocked CV MAE']:.4f}，mean baseline={mean_row['Blocked CV MAE']:.4f}。是否“明显”以该真实差值判断，不因shuffled结果好看而下结论。
5. **shuffled与blocked差多少？** 最佳单图方法差 {shuffled_gap:+.4f}mm；所有方法见末表。
6. **差异大的含义**：同一视频相邻帧高度相似，随机拆分造成近邻帧泄漏式乐观；blocked更接近跨连续片段、跨阶段泛化。
7. **单图还是sequence-assisted更可靠？** Geometry Linear的sequence辅助blocked MAE为 {seq_row['Blocked CV MAE']:.4f}。相对其单图版本，序列辅助{'有明确改善，可保留为辅助候选' if seq_improves else '没有明确改善，因此不进入最终候选'}。单图几何不依赖测试帧完整顺序，部署约束更少。

## 6. 最值得进入下一轮的两个方法

1. **{pick1}**：保留强物理解释性，重点改进针柄模板/接触点鲁棒性并做跨序列验证。
2. **{pick2}**：作为互补的固定ROI外观方法，用blocked CV约束其时序过拟合风险。

不继续增加模型；下一轮应集中验证这两条路线的跨视频/跨阶段稳定性。

## 7. 模型结果汇总

{md_table}

说明：`Shuffled CV MAE`和`Blocked CV MAE`为五个fold MAE的算术平均；`OOF MAE`为blocked OOF逐样本汇总，因fold大小不完全相同而可能略有差异。
'''
    (OUT / "MODEL_REPORT.md").write_text(report, encoding="utf-8")
    print("ROI", ROI)
    print("Top geometry correlations:")
    print(geom_corr.to_string(index=False))
    print("\nModel comparison:")
    print(comp[table_cols].to_string(index=False))
    print("\nWrote outputs to", OUT)


if __name__ == "__main__":
    main()


