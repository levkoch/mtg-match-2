"""
detect.py

Candidate-scoring detector for black-bordered MTG cards (draft).

Idea: instead of "threshold -> take the biggest contour", generate MANY candidate
quads from several cheap generators, then rank them with a scorer that actually
checks what a black-bordered card looks like (dark strip on all four sides,
plausible aspect ratio / angles, textured interior). The best few get their
corners refined by fitting lines to the contour and intersecting them.

Every piece is switchable through `Config`, so each idea can be ablated.

Public API
----------
detect_candidates(image_or_path, cfg) -> list[Candidate]   # best first, original px coords
detect_quad(image_or_path, cfg)       -> (4, 2) float32 | None   # TL, TR, BR, BL
warp_card(image, quad)                -> upright-ish 630x880 crop
detect_card_edges(path, a, b)     -> (quad, image)     # drop-in for the DETECTOR alias
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

CARD_W_MM, CARD_H_MM = 63.0, 88.0
ASPECT = CARD_W_MM / CARD_H_MM  # 0.716

# canonical card used for scoring: 4 px per mm
_PPM = 4
_CAN_W, _CAN_H = int(CARD_W_MM * _PPM), int(CARD_H_MM * _PPM)  # 252 x 352


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    # working resolution: everything below is tuned for this long side (px)
    work_size: int = 1000

    # --- candidate generators ---------------------------------------------
    use_dark: bool = True  # outer contour of a "dark pixels" mask (several thresholds)
    use_adaptive: bool = True  # adaptive-threshold contours (like the old `sides` detector)
    use_inner: bool = True  # inner edge of the black border (holes), expanded outward
    add_min_area_rect: bool = True  # also propose the minAreaRect of each contour
    dark_thresholds: tuple[int, ...] = (45, 70, 100)  # on V = max(B, G, R)
    use_otsu: bool = True
    otsu_max: int = 140  # ignore Otsu masks whose threshold is brighter than this
    dark_percentile: Optional[float] = 18.0  # relative threshold: darkest N% of pixels
    close_iters: int = 2
    open_iters: int = 1
    adaptive_block: int = 5
    adaptive_c: int = 5
    min_area_frac: float = 0.03  # of the working image
    max_area_frac: float = 0.995
    max_contours_per_mask: int = 6
    eps_sweep: tuple[float, float, int] = (0.01, 0.10, 19)  # approxPolyDP epsilons
    inner_border_mm: float = 3.0  # assumed border width for the inner-edge generator

    # --- scoring ------------------------------------------------------------
    score_border: bool = True  # turn off to see how much the border check matters
    dark_lo: int = 50  # V <= lo counts as fully "black"
    dark_hi: int = 110  # V >= hi counts as not black (soft ramp in between)
    strip_mm: tuple[float, float] = (0.75, 2.5)  # where inside the edge we look for black
    corner_skip_mm: float = 4.0  # ignore rounded corners when sampling strips
    min_angle: float = 55.0  # corner angle limits (degrees) -- allows some perspective
    max_angle: float = 125.0
    aspect_sigma: float = 0.20  # std of log(aspect / 0.716)
    tex_std: float = 30.0  # interior std (V) that counts as "textured"
    tex_weight: float = 0.25
    area_pow: float = 0.15  # mild preference for bigger candidates
    dedupe_iou: float = 0.90
    min_score: float = 0.20  # detect_quad returns None below this

    # --- refinement ---------------------------------------------------------
    refine: bool = True
    refine_top_k: int = 5
    refine_tol: float = 0.02  # inlier distance as a fraction of the card diagonal


DEFAULT = Config()


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def order_quad(pts) -> np.ndarray:
    """Order 4 points clockwise (image coords) starting at top-left (min x+y)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def portrait_quad(pts) -> np.ndarray:
    """Like order_quad, but rolled so edge 0->1 is the short side of the card."""
    q = order_quad(pts)
    w = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])
    h = np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])
    return np.roll(q, 1, axis=0) if w > h else q


def quad_iou(a, b) -> float:
    """Exact IoU of two convex quads. No canvas size, no clipping."""
    a, b = order_quad(a), order_quad(b)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def contour_to_quad(contour: np.ndarray, cfg: Config) -> Optional[np.ndarray]:
    """Convex hull first (papers over glare notches), then sweep epsilon until 4 points."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    lo, hi, n = cfg.eps_sweep
    for eps in np.linspace(lo, hi, n):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_quad(approx.reshape(4, 2))
        if len(approx) < 4:
            break
    return None


def _expand_quad(q: np.ndarray, border_mm: float) -> np.ndarray:
    """Grow a quad that hugs the INNER edge of the border out to the card's outer edge."""
    q = portrait_quad(q)
    u = ((q[1] - q[0]) + (q[2] - q[3])) / 2  # width vector
    v = ((q[3] - q[0]) + (q[2] - q[1])) / 2  # height vector
    a = border_mm / (CARD_W_MM - 2 * border_mm)
    b = border_mm / (CARD_H_MM - 2 * border_mm)
    return np.array(
        [q[0] - a * u - b * v, q[1] + a * u - b * v, q[2] + a * u + b * v, q[3] - a * u + b * v],
        np.float32,
    )


def _refine_quad(quad: np.ndarray, pts: np.ndarray, cfg: Config) -> Optional[np.ndarray]:
    """Fit a robust line to the contour points along each side, intersect adjacent lines.

    Recovers the true (sharp) corner that rounded corners / approxPolyDP cut off.
    """
    q = order_quad(quad)
    for tol_scale in (1.0, 0.5):  # second pass with a tighter inlier band
        tol = cfg.refine_tol * tol_scale * np.linalg.norm(q[2] - q[0])
        lines = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            d = b - a
            length = float(np.linalg.norm(d))
            if length < 1:
                return None
            t = d / length
            n = np.array([-t[1], t[0]], np.float32)
            rel = pts - a
            proj, dist = rel @ t, rel @ n
            # skip the ends of each side: that's where the rounded corners are
            m = (np.abs(dist) < tol) & (proj > 0.12 * length) & (proj < 0.88 * length)
            if m.sum() < 8:
                return None
            vx, vy, x0, y0 = cv2.fitLine(
                pts[m].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
            ).ravel()
            lines.append((np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)))
        new = []
        for i in range(4):  # corner i joins edge i-1 and edge i
            p1, d1 = lines[i - 1]
            p2, d2 = lines[i]
            A = np.array([d1, -d2]).T
            if abs(np.linalg.det(A)) < 1e-3:  # near-parallel
                return None
            s, _ = np.linalg.solve(A, p2 - p1)
            new.append(p1 + s * d1)
        q = order_quad(np.array(new, np.float32))
    return q


# --------------------------------------------------------------------------- #
# candidate generators
# --------------------------------------------------------------------------- #
@dataclass
class _Raw:
    quad: np.ndarray
    source: str
    pts: Optional[np.ndarray] = None  # contour points, for refinement
    ref_area: Optional[float] = None  # hull area, for the "fit" term


def _dark_masks(V: np.ndarray, cfg: Config) -> list[tuple[str, np.ndarray]]:
    """'Is this pixel black?' under several lighting assumptions."""
    Vb = cv2.GaussianBlur(V, (3, 3), 0)
    masks = [(f"dark{t}", (Vb < t).astype(np.uint8) * 255) for t in cfg.dark_thresholds]
    if cfg.use_otsu:
        t, m = cv2.threshold(Vb, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        if t <= cfg.otsu_max:
            masks.append(("otsu", m))
    if cfg.dark_percentile is not None:
        t = min(float(np.percentile(Vb, cfg.dark_percentile)), 120.0)
        masks.append(("pctl", (Vb <= t).astype(np.uint8) * 255))
    k = max(3, int(round(cfg.work_size * 0.003)) | 1)
    kernel = np.ones((k, k), np.uint8)
    out = []
    for name, m in masks:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=cfg.close_iters)
        if cfg.open_iters:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=cfg.open_iters)
        out.append((name, m))
    return out


def _outer_candidates(mask, cfg, img_area, source, mode=cv2.RETR_EXTERNAL) -> list[_Raw]:
    cnts, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_NONE)
    keep = []
    for c in cnts:
        a = cv2.contourArea(c)
        if cfg.min_area_frac * img_area <= a <= cfg.max_area_frac * img_area:
            keep.append((a, c))
    keep.sort(key=lambda t: -t[0])
    raws = []
    for _, c in keep[: cfg.max_contours_per_mask]:
        pts = c.reshape(-1, 2).astype(np.float32)
        hull_area = float(cv2.contourArea(cv2.convexHull(c)))
        q = contour_to_quad(c, cfg)
        if q is not None:
            raws.append(_Raw(q, source, pts, hull_area))
        if cfg.add_min_area_rect:
            box = order_quad(cv2.boxPoints(cv2.minAreaRect(c)))
            raws.append(_Raw(box, source + "+rect", pts, hull_area))
    return raws


def _inner_candidates(mask, cfg, img_area, source) -> list[_Raw]:
    """Holes in the dark mask = the area inside the border. Expand outward by the border width."""
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    holes = []
    for c, h in zip(cnts, hier[0]):
        if h[3] == -1:  # not a hole
            continue
        a = cv2.contourArea(c)
        if 0.8 * cfg.min_area_frac * img_area <= a <= cfg.max_area_frac * img_area:
            holes.append((a, c))
    holes.sort(key=lambda t: -t[0])
    raws = []
    for _, c in holes[: cfg.max_contours_per_mask]:
        q = contour_to_quad(c, cfg)
        if q is not None:
            raws.append(_Raw(_expand_quad(q, cfg.inner_border_mm), source))
    return raws


def _adaptive_candidates(work, cfg, img_area) -> list[_Raw]:
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    th = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, cfg.adaptive_block, cfg.adaptive_c
    )
    k = np.ones((3, 3), np.uint8)
    th = cv2.erode(cv2.dilate(th, k), k)
    return _outer_candidates(th, cfg, img_area, "adaptive", cv2.RETR_TREE)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def _geom_score(quad: np.ndarray, cfg: Config) -> float:
    """0 for non-convex / wild angles, otherwise a bell curve on log(aspect / 0.716)."""
    q = portrait_quad(quad)
    ang = []
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cosang = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        ang.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    if min(ang) < cfg.min_angle or max(ang) > cfg.max_angle:
        return 0.0
    cross = []
    for i in range(4):
        a, b = q[(i + 1) % 4] - q[i], q[(i + 2) % 4] - q[(i + 1) % 4]
        cross.append(a[0] * b[1] - a[1] * b[0])
    if not (all(c > 0 for c in cross) or all(c < 0 for c in cross)):
        return 0.0
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    z = np.log(max(w, 1e-6) / max(h, 1e-6) / ASPECT) / cfg.aspect_sigma
    return float(np.exp(-0.5 * z * z))


def _warp_canonical(V: np.ndarray, quad: np.ndarray) -> np.ndarray:
    q = portrait_quad(quad)
    dst = np.float32([[0, 0], [_CAN_W - 1, 0], [_CAN_W - 1, _CAN_H - 1], [0, _CAN_H - 1]])
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(V, M, (_CAN_W, _CAN_H), flags=cv2.INTER_LINEAR, borderValue=255)


def _score(V, quad, ref_area, img_area, cfg: Config) -> tuple[float, dict[str, float]]:
    """Higher = more card-like. Product of independent checks so any one can veto."""
    parts: dict[str, float] = {}
    parts["geom"] = geom = _geom_score(quad, cfg)
    if geom == 0.0:
        return 0.0, parts

    qa = float(cv2.contourArea(order_quad(quad)))
    parts["area"] = area_prior = max(qa / img_area, 1e-6) ** cfg.area_pow
    parts["fit"] = fit = min(qa, ref_area) / max(qa, ref_area, 1e-6) if ref_area else 1.0

    can = _warp_canonical(V, quad).astype(np.float32)
    a, b = int(cfg.strip_mm[0] * _PPM), int(cfg.strip_mm[1] * _PPM)
    s = int(cfg.corner_skip_mm * _PPM)
    strips = [
        can[a:b, s : _CAN_W - s],
        can[_CAN_H - b : _CAN_H - a, s : _CAN_W - s],
        can[s : _CAN_H - s, a:b],
        can[s : _CAN_H - s, _CAN_W - b : _CAN_W - a],
    ]
    dark = [float(np.clip((cfg.dark_hi - st) / (cfg.dark_hi - cfg.dark_lo), 0, 1).mean()) for st in strips]
    # worst side matters most (a missing side = wrong quad), but one glared side shouldn't kill it
    parts["border"] = border = 0.5 * min(dark) + 0.5 * float(np.mean(dark))
    parts["tex"] = tex = min(1.0, float(can[s : _CAN_H - s, s : _CAN_W - s].std()) / cfg.tex_std)

    score = geom * fit * area_prior * ((1 - cfg.tex_weight) + cfg.tex_weight * tex)
    if cfg.score_border:
        score *= border
    return float(score), parts


# --------------------------------------------------------------------------- #
# main entry points
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    quad: np.ndarray  # (4, 2) float32, ordered TL, TR, BR, BL, original-image pixels
    score: float
    source: str
    parts: dict[str, float] = field(default_factory=dict)
    pts: Optional[np.ndarray] = field(default=None, repr=False)
    ref_area: Optional[float] = field(default=None, repr=False)


def _load(image: Union[np.ndarray, str, Path]) -> np.ndarray:
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            raise ValueError(f"Could not load image from path: {image}")
        return img
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image[:, :, :3]


def _dedupe(cands: list[Candidate], thr: float) -> list[Candidate]:
    kept: list[Candidate] = []
    for c in sorted(cands, key=lambda c: -c.score):
        if all(quad_iou(c.quad, k.quad) < thr for k in kept):
            kept.append(c)
    return kept


def detect_candidates(image: Union[np.ndarray, str, Path], cfg: Optional[Config] = None) -> list[Candidate]:
    """All plausible card quads, best first, in ORIGINAL image pixel coordinates."""
    cfg = cfg or DEFAULT
    img = _load(image)
    scale = cfg.work_size / max(img.shape[:2])
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    work = cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)
    img_area = work.shape[0] * work.shape[1]
    V = np.ascontiguousarray(work.max(axis=2))  # lighting-friendlier than gray

    raws: list[_Raw] = []
    if cfg.use_dark or cfg.use_inner:
        masks = _dark_masks(V, cfg)
        for name, m in masks:
            if cfg.use_dark:
                raws += _outer_candidates(m, cfg, img_area, name)
            if cfg.use_inner:
                raws += _inner_candidates(m, cfg, img_area, "inner-" + name)
    if cfg.use_adaptive:
        raws += _adaptive_candidates(work, cfg, img_area)

    cands = []
    for r in raws:
        sc, parts = _score(V, r.quad, r.ref_area, img_area, cfg)
        if sc > 0:
            cands.append(Candidate(r.quad, sc, r.source, parts, r.pts, r.ref_area))
    cands = _dedupe(cands, cfg.dedupe_iou)

    if cfg.refine:
        for i, c in enumerate(cands[: cfg.refine_top_k]):
            if c.pts is None:
                continue
            q2 = _refine_quad(c.quad, c.pts, cfg)
            if q2 is None:
                continue
            sc2, parts2 = _score(V, q2, None, img_area, cfg)
            # accept only if the border check doesn't get worse
            if sc2 > 0 and parts2["border"] >= c.parts["border"] - 0.01:
                cands[i] = Candidate(q2, sc2, c.source + "+refined", parts2, c.pts, c.ref_area)
        cands.sort(key=lambda c: -c.score)

    return [
        Candidate((c.quad / scale).astype(np.float32), c.score, c.source, c.parts) for c in cands
    ]


def detect_quad(image: Union[np.ndarray, str, Path], cfg: Optional[Config] = None) -> Optional[np.ndarray]:
    cfg = cfg or DEFAULT
    cands = detect_candidates(image, cfg)
    if not cands or cands[0].score < cfg.min_score:
        return None
    return cands[0].quad


def warp_card(image: np.ndarray, quad: np.ndarray, size: tuple[int, int] = (630, 880)) -> np.ndarray:
    """Perspective-correct crop (output is portrait, but may be rotated 180 degrees)."""
    w, h = size
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(portrait_quad(quad), dst)
    return cv2.warpPerspective(image, M, (w, h))


def detect_card_edges(image, cfg: Optional[Config] = None):
    """detects the card edges. returns quad | None."""
    return detect_quad(_load(image), cfg)
