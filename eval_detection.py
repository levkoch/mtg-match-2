"""
eval_detection.py

Revised harness for comparing card detectors.

* Corners are canonicalised once (order_quad) and compared over the 4 cyclic shifts,
  so label order no longer matters and there is no greedy matching.
* IoU is exact (cv2.intersectConvexConvex), not a 1000x1000 raster.
* Failures count as IoU 0 instead of being dropped from the mean.
* Reports rates (IoU >= .90 / .95), median and p90 normalised corner error, and
  "oracle@K" (is the right quad ANYWHERE in the top K?) to separate
  "generator missed it" from "scorer ranked it badly".
* Fixed tune / held-out split.  Optional Optuna tuning only ever sees the tune split.
* No imshow in the loop: worst-K overlays are written to disk, one CDF plot for all detectors.
* Each image is read once and fed to every detector.

Usage
-----
    python eval_detection.py --labels data/generations.json --images data/generations
    python eval_detection.py ... --detectors legacy_border_tuned,new_full,new_no_refine
    python eval_detection.py ... --group-by background        # any scalar key stored next to "corners"
    python eval_detection.py ... --tune 60                    # needs `pip install optuna`
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from detect import DEFAULT, Config, detect_candidates, order_quad, quad_iou

# a detector takes (decoded BGR image, path) and returns ranked [(quad (4,2), score), ...]
Detector = Callable[[np.ndarray, str], list[tuple[np.ndarray, float]]]


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def corner_error(pred, true) -> tuple[float, float]:
    """Mean corner distance (px) over the best cyclic alignment, and that / true diagonal."""
    p, t = order_quad(pred), order_quad(true)
    px = min(float(np.linalg.norm(np.roll(p, k, axis=0) - t, axis=1).mean()) for k in range(4))
    diag = float(np.linalg.norm(t[2] - t[0]) + np.linalg.norm(t[3] - t[1])) / 2
    return px, px / max(diag, 1e-6)


def summarize(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    iou = np.array([r["iou"] for r in rows])
    orc = np.array([r["iou_oracle"] for r in rows])
    err = np.array([r["corner_err_norm"] for r in rows])  # inf for failures
    return {
        "n": len(rows),
        "detected": float(np.mean([r["detected"] for r in rows])),
        "mean_iou": float(iou.mean()),  # failures are 0, they count against you
        "median_iou": float(np.median(iou)),
        "iou>=.90": float((iou >= 0.90).mean()),
        "iou>=.95": float((iou >= 0.95).mean()),
        "oracle>=.90": float((orc >= 0.90).mean()),
        "err_med": float(np.median(err)),
        "err_p90": float(np.percentile(err, 90, method="higher")),
        "ms_med": float(np.median([r["ms"] for r in rows])),
    }


def print_table(title: str, summaries: dict[str, dict[str, float]]) -> None:
    cols = ["n", "detected", "mean_iou", "median_iou", "iou>=.90", "iou>=.95", "oracle>=.90", "err_med", "err_p90", "ms_med"]
    w = max([len(k) for k in summaries] + [8])
    print(f"\n=== {title} ===")
    print(f"{'detector':<{w}} " + " ".join(f"{c:>11}" for c in cols))
    for name, s in summaries.items():
        if not s:
            continue
        cells = []
        for c in cols:
            v = s[c]
            cells.append(f"{int(v):>11d}" if c == "n" else f"{v:>11.3f}" if np.isfinite(v) else f"{'inf':>11}")
        print(f"{name:<{w}} " + " ".join(cells))
    print("(err_* = mean corner error / card diagonal; IoU of failures = 0, error of failures = inf)")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_labels(labels_path: str, image_dir: str, ext: str, holdout: float, seed: int, limit: Optional[int]):
    with open(labels_path) as fp:
        raw = json.load(fp)
    labels, missing = {}, 0
    for name, group in raw.items():
        path = Path(image_dir) / f"{name}{ext}"
        if not path.exists():
            missing += 1
            continue
        meta = {k: v for k, v in group.items() if k != "corners" and isinstance(v, (str, int, float, bool))}
        labels[name] = {"corners": group["corners"], "path": str(path), "meta": meta}
    if missing:
        print(f"warning: {missing} labelled images not found, skipped")
    names = sorted(labels)
    rng = np.random.RandomState(seed)
    rng.shuffle(names)
    if limit:
        names = names[:limit]
    n_hold = int(round(len(names) * holdout))
    for i, n in enumerate(names):
        labels[n]["split"] = "heldout" if i < n_hold else "tune"
    return {n: labels[n] for n in names}


# --------------------------------------------------------------------------- #
# detector registry
# --------------------------------------------------------------------------- #
def _new(cfg: Config) -> Detector:
    def run(img, path):
        return [(c.quad, c.score) for c in detect_candidates(img, cfg) if c.score >= cfg.min_score]

    return run


def _legacy(fn, *args, **kwargs) -> Detector:
    """Wrap an old (path, ...) -> (quad, img) detector. Old ones read from disk themselves."""

    def run(img, path):
        try:
            quad, _ = fn(path, *args, **kwargs)
        except Exception:
            return []
        return [] if quad is None else [(np.asarray(quad, np.float32), 1.0)]

    return run


ABLATIONS: dict[str, Config] = {
    "new_full": DEFAULT,
    "new_no_refine": replace(DEFAULT, refine=False),
    "new_dark_only": replace(DEFAULT, use_adaptive=False, use_inner=False),
    "new_adaptive_only": replace(DEFAULT, use_dark=False, use_inner=False),
    "new_inner_only": replace(DEFAULT, use_dark=False, use_adaptive=False),
    "new_no_border_score": replace(DEFAULT, score_border=False),
}


def build_detectors() -> dict[str, Detector]:
    reg: dict[str, Detector] = {}
    try:  # old detectors are optional: only if extract.py is importable
        from detect import (
            detect_card_edges_with_border,
            detect_card_edges_with_border_hsearch,
            detect_card_edges_with_sides,
            detect_card_edges_with_sides_hsearch,
        )

        reg["legacy_border"] = _legacy(detect_card_edges_with_border, False, False)
        reg["legacy_border_tuned"] = _legacy(
            detect_card_edges_with_border_hsearch,
            black_threshold=30, blur_kernel=(3, 3), close_iterations=1, open_iterations=2,
        )
        reg["legacy_sides"] = _legacy(detect_card_edges_with_sides)
        reg["legacy_sides_tuned"] = _legacy(
            detect_card_edges_with_sides_hsearch,
            thresh_c=5, kernel_size=(5, 5), size_thresh=5000, approx_epsilon=0.01,
        )
    except ImportError:
        print("note: extract.py not importable, skipping legacy detectors")
    for name, cfg in ABLATIONS.items():
        reg[name] = _new(cfg)
    return reg


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run_eval(labels: dict, detectors: dict[str, Detector], topk: int = 5) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {d: [] for d in detectors}
    for i, (name, rec) in enumerate(labels.items()):
        img = cv2.imread(rec["path"])  # read once, shared by every detector
        if img is None:
            print(f"warning: could not read {rec['path']}")
            continue
        true = np.asarray(rec["corners"], np.float32)
        for dname, fn in detectors.items():
            t0 = time.perf_counter()
            try:
                dets = fn(img, rec["path"])
            except Exception as e:  # one bad image must not kill the run
                print(f"  [{dname}] {name}: {e!r}")
                dets = []
            ms = (time.perf_counter() - t0) * 1000
            dets = dets[:topk]
            ious = [quad_iou(q, true) for q, _ in dets]
            err_px, err_norm = corner_error(dets[0][0], true) if dets else (float("inf"), float("inf"))
            rows[dname].append(
                {
                    "image": name,
                    "split": rec["split"],
                    "detected": bool(dets),
                    "iou": ious[0] if ious else 0.0,
                    "iou_oracle": max(ious) if ious else 0.0,
                    "corner_err_px": err_px,
                    "corner_err_norm": err_norm,
                    "score": dets[0][1] if dets else 0.0,
                    "ms": ms,
                    "quads": [q.tolist() for q, _ in dets],
                    **rec["meta"],
                }
            )
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(labels)} images")
    return rows


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def breakdown(rows_by_det: dict[str, list[dict]], key: str, split: str) -> None:
    groups = sorted({str(r[key]) for rows in rows_by_det.values() for r in rows if key in r})
    if not groups:
        print(f"\n(no '{key}' field found in labels, skipping breakdown)")
        return
    w = max(len(d) for d in rows_by_det)
    print(f"\n=== IoU>=.90 rate by '{key}' ({split}) ===")
    print(f"{'detector':<{w}} " + " ".join(f"{g:>12}" for g in groups))
    for d, rows in rows_by_det.items():
        cells = []
        for g in groups:
            sel = [r for r in rows if str(r.get(key)) == g and r["split"] == split]
            cells.append(f"{np.mean([r['iou'] >= 0.9 for r in sel]):>7.2f} ({len(sel):>3})" if sel else f"{'-':>12}")
        print(f"{d:<{w}} " + " ".join(f"{c:>12}" for c in cells))


def plot_cdf(rows_by_det: dict[str, list[dict]], split: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for d, rows in rows_by_det.items():
        v = np.sort([r["iou"] for r in rows if r["split"] == split])
        if len(v):
            ax.plot(v, 1 - np.arange(len(v)) / len(v), label=d)
    ax.set_xlabel("IoU with ground truth (failures = 0)")
    ax.set_ylabel("fraction of images with IoU >= x")
    ax.set_title(f"IoU survival curve ({split})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def dump_worst(rows_by_det, labels, out_dir: Path, k: int, split: str) -> None:
    """Overlays of the K worst images per detector: truth red, best guess green, other candidates yellow."""
    for d, rows in rows_by_det.items():
        worst = sorted((r for r in rows if r["split"] == split), key=lambda r: r["iou"])[:k]
        dd = out_dir / "worst" / d
        dd.mkdir(parents=True, exist_ok=True)
        for rank, r in enumerate(worst):
            img = cv2.imread(labels[r["image"]]["path"])
            if img is None:
                continue
            true = np.asarray(labels[r["image"]]["corners"], np.float32)
            thick = max(2, img.shape[1] // 400)
            cv2.polylines(img, [order_quad(true).astype(np.int32)], True, (0, 0, 255), thick)
            for j, q in enumerate(r["quads"]):
                colour, th = ((0, 220, 0), thick) if j == 0 else ((0, 220, 220), max(1, thick // 2))
                cv2.polylines(img, [order_quad(q).astype(np.int32)], True, colour, th)
            s = 1000 / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dd / f"{rank:02d}_iou{r['iou']:.2f}_{r['image']}.jpg"), img)


# --------------------------------------------------------------------------- #
# optional: tune the new detector's config on the TUNE split only
# --------------------------------------------------------------------------- #
def tune(labels: dict, n_trials: int, n_images: int, seed: int) -> Config:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    names = [n for n, r in labels.items() if r["split"] == "tune"]
    names = names[:n_images]
    if not names:
        raise SystemExit("no tune-split images (holdout too large?)")
    imgs = {n: cv2.imread(labels[n]["path"]) for n in names}  # decode once
    trues = {n: np.asarray(labels[n]["corners"], np.float32) for n in names}
    print(f"tuning on {len(names)} images, {n_trials} trials (held-out split untouched)")

    def objective(trial: "optuna.Trial") -> float:
        cfg = replace(
            DEFAULT,
            dark_thresholds=(trial.suggest_int("t_lo", 25, 60), trial.suggest_int("t_hi", 61, 120)),
            close_iters=trial.suggest_int("close_iters", 1, 4),
            open_iters=trial.suggest_int("open_iters", 0, 2),
            dark_hi=trial.suggest_int("dark_hi", 80, 140),
            aspect_sigma=trial.suggest_float("aspect_sigma", 0.10, 0.40),
            area_pow=trial.suggest_float("area_pow", 0.0, 0.5),
            tex_weight=trial.suggest_float("tex_weight", 0.0, 0.5),
        )
        ious = []
        for n in names:
            cands = [c for c in detect_candidates(imgs[n], cfg) if c.score >= cfg.min_score]
            ious.append(quad_iou(cands[0].quad, trues[n]) if cands else 0.0)  # failures = 0
        return 1.0 - float(np.mean(ious))

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    p = study.best_params
    print(f"best tune-split mean IoU: {1 - study.best_value:.4f}\nbest params: {p}")
    return replace(
        DEFAULT,
        dark_thresholds=(p["t_lo"], p["t_hi"]),
        close_iters=p["close_iters"], open_iters=p["open_iters"], dark_hi=p["dark_hi"],
        aspect_sigma=p["aspect_sigma"], area_pow=p["area_pow"], tex_weight=p["tex_weight"],
    )


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="./data/generations.json")
    ap.add_argument("--images", default="./data/generations")
    ap.add_argument("--ext", default=".png")
    ap.add_argument("--out", default="./eval_out")
    ap.add_argument("--detectors", default="all", help="comma-separated names, or 'all'")
    ap.add_argument("--holdout", type=float, default=0.3, help="fraction reserved as held-out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="only use the first N images (after shuffle)")
    ap.add_argument("--group-by", default=None, help="label key for a per-condition breakdown")
    ap.add_argument("--worst", type=int, default=12, help="dump this many worst overlays per detector (0 = off)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--tune", type=int, default=0, help="Optuna trials on the tune split (0 = off)")
    ap.add_argument("--tune-images", type=int, default=150)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(args.labels, args.images, args.ext, args.holdout, args.seed, args.limit)
    print(f"{len(labels)} images: "
          f"{sum(r['split'] == 'tune' for r in labels.values())} tune / "
          f"{sum(r['split'] == 'heldout' for r in labels.values())} held-out")

    reg = build_detectors()
    if args.tune:
        reg["new_tuned"] = _new(tune(labels, args.tune, args.tune_images, args.seed))
    if args.detectors != "all":
        wanted = [d.strip() for d in args.detectors.split(",")]
        unknown = [d for d in wanted if d not in reg]
        if unknown:
            raise SystemExit(f"unknown detectors {unknown}; available: {sorted(reg)}")
        reg = {d: reg[d] for d in wanted}

    rows = run_eval(labels, reg, args.topk)

    splits = [s for s in ("heldout", "tune") if any(r["split"] == s for rr in rows.values() for r in rr)]
    for s in splits:
        print_table(f"{s} split", {d: summarize([r for r in rr if r["split"] == s]) for d, rr in rows.items()})
    report_split = "heldout" if "heldout" in splits else splits[0]
    if args.group_by:
        breakdown(rows, args.group_by, report_split)

    plot_cdf(rows, report_split, out / "cdf_iou.png")
    if args.worst:
        dump_worst(rows, labels, out, args.worst, report_split)
    with open(out / "per_image.json", "w") as fp:
        json.dump(rows, fp)
    print(f"\nwrote {out}/cdf_iou.png, per_image.json" + (", worst/<detector>/*.jpg" if args.worst else ""))


if __name__ == "__main__":
    main()
