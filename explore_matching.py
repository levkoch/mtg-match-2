#!/usr/bin/env python3
"""
Explore alternative ways of matching a detected card to a large database of
reference images (e.g. ~80k cards).

Every method is an "embedding + similarity" pipeline over cheap per-image
descriptors that are pre-computed once and cached to disk:

  baselines   current 16x16 average-hash (Hamming), current hash+histogram
              rerank, true DCT pHash, histogram only
  dense       full-dimensional descriptor, cosine similarity (accuracy ceiling)
  JL          Johnson-Lindenstrauss random projections to k dims
                gaussian / sparse (Achlioptas) / rademacher -> real vectors, dot product
                signbits (SimHash)                         -> k-bit codes, Hamming
  PCA         data-dependent projection (real vectors, or sign bits) for comparison
  two-stage   compact code shortlists N candidates, a richer method reranks them
  fusion      weighted sum of scores from several descriptors (e.g. art + full card)

Queries come from two places:
  --n-synthetic N   N database cards run through a capture simulation
                    (perspective jitter, blur, colour cast, glare, noise, JPEG)
  --real            your real-world eval images (detected + normalized with
                    CardMatcher, labels from real_world_labels.csv)

Run from the repo root, e.g.
  python explore_matching.py --n-synthetic 1000
  python explore_matching.py --real --n-synthetic 0
  python explore_matching.py --features lab_art --jl-dims 16 32 64 128 --seeds 3
  python explore_matching.py --list-methods
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

# =============================================================================
# 1. Per-image descriptors ("features"), computed once and cached
# =============================================================================

# Fractions of the normalized 488x680 card: (x0, y0, x1, y1)
REGIONS = {
    'full': (0.0, 0.0, 1.0, 1.0),
    'inner': (0.05, 0.04, 0.95, 0.96),   # trims the black border (robust to corner error)
    'art': (0.08, 0.115, 0.92, 0.55),    # art box of a typical modern frame; tune for old frames
}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str = 'pixels'          # 'pixels' | 'dct' | 'hist'
    region: str = 'full'
    size: tuple = (24, 32)        # (w, h) of the downsampled grid
    color: str = 'lab'            # 'lab' | 'gray' (pixels only)
    clahe: bool = True            # same CLAHE + blur preprocessing as the current pipeline
    dct_keep: int = 8
    bins: tuple = (16, 4, 4)      # HSV histogram bins

    @property
    def channels(self) -> int:
        return 3 if (self.kind == 'pixels' and self.color == 'lab') else 1

    @property
    def dim(self) -> int:
        if self.kind == 'pixels':
            return self.size[0] * self.size[1] * self.channels
        if self.kind == 'dct':
            return self.dct_keep * self.dct_keep - 1
        return int(np.prod(self.bins))

    @property
    def dtype(self):
        return np.uint8 if self.kind == 'pixels' else np.float32


FEATURES: dict[str, FeatureSpec] = {s.name: s for s in [
    FeatureSpec('gray16', size=(16, 16), color='gray'),          # what the current pHash uses
    FeatureSpec('dct', kind='dct', size=(32, 32), color='gray'),  # true pHash input
    FeatureSpec('hsv_hist', kind='hist', clahe=False),            # current colour histogram
    FeatureSpec('lab_full', region='full', size=(24, 32)),
    FeatureSpec('lab_inner', region='inner', size=(24, 32)),
    FeatureSpec('lab_art', region='art', size=(32, 24)),
    FeatureSpec('gray_art', region='art', size=(48, 32), color='gray'),
]}

BASELINE_FEATURES = ['gray16', 'dct', 'hsv_hist']


def preprocess(img: np.ndarray) -> np.ndarray:
    """Same preprocessing as CardMatcher.preprocess_card_image."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.GaussianBlur(out, (3, 3), 0)


def extract(img: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """img: BGR normalized card (any size, ideally 488x680). Returns a 1-D descriptor."""
    if spec.kind == 'hist':
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, list(spec.bins),
                         [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
        return h / max(float(np.linalg.norm(h)), 1e-9)

    proc = preprocess(img) if spec.clahe else img
    H, W = proc.shape[:2]
    x0, y0, x1, y1 = REGIONS[spec.region]
    crop = proc[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]

    if spec.kind == 'dct':
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, spec.size, interpolation=cv2.INTER_AREA).astype(np.float32)
        d = cv2.dct(g)[:spec.dct_keep, :spec.dct_keep].flatten()
        return d[1:].astype(np.float32)  # drop DC term

    small = cv2.resize(crop, spec.size, interpolation=cv2.INTER_AREA)
    if spec.color == 'lab':
        small = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    else:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return small.reshape(-1).astype(np.uint8)


# -----------------------------------------------------------------------------
# Capture simulation for synthetic queries
# -----------------------------------------------------------------------------

def augment(img: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    """Roughly simulate: imperfect corner detection, low resolution, white balance,
    exposure, shadow, glare, sensor noise and JPEG. s=0 -> identity, s=1 -> moderate."""
    h, w = img.shape[:2]

    # imperfect corners -> slight perspective distortion after normalization
    j = 0.02 * s
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = src + (rng.uniform(-j, j, (4, 2)) * np.float32([w, h])).astype(np.float32)
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                              borderMode=cv2.BORDER_REPLICATE)

    # resolution loss + blur
    f = 1 + rng.uniform(0, 2.0 * s)
    if f > 1.05:
        sm = cv2.resize(out, (max(8, int(w / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    sig = rng.uniform(0, 1.5 * s)
    if sig > 0.1:
        out = cv2.GaussianBlur(out, (0, 0), sig)

    out = out.astype(np.float32)

    # white balance, contrast, brightness, gamma
    out = out * (1 + rng.uniform(-0.15 * s, 0.15 * s, 3)) * (1 + rng.uniform(-0.3 * s, 0.3 * s))
    out = out + rng.uniform(-35 * s, 35 * s)
    gamma = 1 + rng.uniform(-0.3 * s, 0.3 * s)
    out = 255.0 * np.power(np.clip(out, 0, 255) / 255.0, gamma)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # directional shadow
    ang = rng.uniform(0, 2 * np.pi)
    ramp = xx * np.cos(ang) + yy * np.sin(ang)
    ramp = (ramp - ramp.min()) / max(float(ramp.max() - ramp.min()), 1e-6)
    out *= (1 - rng.uniform(0, 0.4 * s) * ramp)[..., None]

    # glare blob
    if rng.random() < 0.5 * min(1.0, s):
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        rx, ry = rng.uniform(0.1, 0.4) * w, rng.uniform(0.05, 0.3) * h
        blob = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        out += blob[..., None] * rng.uniform(60, 160) * s

    out += rng.normal(0, 6 * s, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)

    q = int(np.clip(95 - rng.uniform(0, 55 * s), 30, 95))
    ok, buf = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


# -----------------------------------------------------------------------------
# Multiprocessing workers (top-level so they pickle on spawn platforms)
# -----------------------------------------------------------------------------

def _init_worker():
    cv2.setNumThreads(1)


def _db_worker(task):
    path, names = task
    img = cv2.imread(path)
    if img is None:
        return None
    return [extract(img, FEATURES[n]) for n in names]


def _synth_worker(task):
    path, seed, strength, names = task
    img = cv2.imread(path)
    if img is None:
        return None
    img = augment(img, np.random.default_rng(seed), strength)
    return [extract(img, FEATURES[n]) for n in names]


def _progress(i, n, label):
    step = max(1, n // 20)
    if (i + 1) % step == 0 or i + 1 == n:
        print(f'  {label}: {i + 1}/{n}', flush=True)


# =============================================================================
# 2. Database + query containers
# =============================================================================

class DBStore:
    def __init__(self, database_path, image_dir, limit=None):
        with open(database_path, 'r') as f:
            raw = json.load(f)
        self.keys = list(raw)[:limit] if limit else list(raw)
        self.meta = [
            (raw[k]['name'], str(raw[k]['set_code']).lower(), str(raw[k]['collector_num']))
            for k in self.keys
        ]
        del raw
        self.N = len(self.keys)
        self.image_dir = Path(image_dir)
        names = [m[0] for m in self.meta]
        _, self.name_ids = np.unique(names, return_inverse=True)
        order = np.argsort(self.name_ids, kind='stable')
        bounds = np.flatnonzero(np.diff(self.name_ids[order])) + 1
        self.name_groups = np.split(order, bounds)   # index == name_id
        self.feats: dict[str, np.ndarray] = {}
        self.keys_hash = hashlib.md5('\n'.join(self.keys).encode()).hexdigest()[:10]

    def image_path(self, i: int) -> str:
        return str(self.image_dir / f'{self.keys[i]}.png')

    def cache_path(self, cache_dir: Path, spec: FeatureSpec) -> Path:
        h = hashlib.md5((repr(spec) + self.keys_hash).encode()).hexdigest()[:10]
        return cache_dir / f'{spec.name}_{self.N}_{h}.npy'

    def ensure_features(self, names, cache_dir, workers):
        cache_dir.mkdir(parents=True, exist_ok=True)
        missing = [n for n in names if not self.cache_path(cache_dir, FEATURES[n]).exists()]
        if missing:
            print(f'computing {missing} for {self.N} database images '
                  f'({workers} workers) - cached afterwards', flush=True)
            arrs = {n: np.zeros((self.N, FEATURES[n].dim), FEATURES[n].dtype) for n in missing}
            tasks = ((self.image_path(i), missing) for i in range(self.N))
            bad = 0
            t0 = time.time()
            with mp.Pool(workers, initializer=_init_worker) as pool:
                for i, out in enumerate(pool.imap(_db_worker, tasks, chunksize=32)):
                    if out is None:
                        bad += 1
                    else:
                        for n, v in zip(missing, out):
                            arrs[n][i] = v
                    _progress(i, self.N, 'db images')
            if bad:
                print(f'  WARNING: {bad} reference images could not be read (left as zero vectors)')
            print(f'  done in {time.time() - t0:.0f}s')
            for n in missing:
                np.save(self.cache_path(cache_dir, FEATURES[n]), arrs[n])
            del arrs
        for n in names:
            self.feats[n] = np.load(self.cache_path(cache_dir, FEATURES[n]), mmap_mode='r')


@dataclass
class QuerySet:
    name: str
    feats: dict
    true_idx: np.ndarray


def build_synthetic(store: DBStore, names, n, strength, seed, workers) -> QuerySet:
    rng = np.random.default_rng(seed)
    n = min(n, store.N)
    idx = np.sort(rng.choice(store.N, n, replace=False))
    seeds = rng.integers(0, 2 ** 31 - 1, n)
    tasks = [(store.image_path(int(i)), int(seeds[j]), strength, names) for j, i in enumerate(idx)]
    feats = {nm: np.zeros((n, FEATURES[nm].dim), FEATURES[nm].dtype) for nm in names}
    valid = np.ones(n, bool)
    print(f'building {n} synthetic queries (augmentation strength {strength})', flush=True)
    with mp.Pool(workers, initializer=_init_worker) as pool:
        for j, out in enumerate(pool.imap(_synth_worker, tasks, chunksize=8)):
            if out is None:
                valid[j] = False
            else:
                for nm, v in zip(names, out):
                    feats[nm][j] = v
            _progress(j, n, 'queries')
    return QuerySet(f'synthetic(n={int(valid.sum())}, aug={strength})',
                    {k: v[valid] for k, v in feats.items()}, idx[valid])


def build_real(args, store: DBStore, names) -> QuerySet | None:
    from match_legacy import CardMatcher  # lazy: only needed for real images

    matcher = CardMatcher(args.database)
    lookup = {}
    for i in range(store.N - 1, -1, -1):  # first occurrence wins
        lookup[store.meta[i]] = i

    labels = {}
    with open(args.labels, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            labels[row['card_id']] = (row['name'], row['set'].lower(), str(row['collector_number']))

    norm_dir = Path(args.cache_dir) / 'eval_normalized'
    norm_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.eval_images).glob('*.jpeg'))

    rows, true_idx, undetected, unknown = [], [], 0, 0
    for file in files:
        parts = file.stem.split('-')
        if len(parts) != 2 or parts[1] not in labels or labels[parts[1]] not in lookup:
            unknown += 1
            continue
        p = norm_dir / f'{file.stem}.png'
        if p.exists():
            img = cv2.imread(str(p))
        else:
            img, _ = matcher.detect_and_extract_card(str(file))
            if img is None:
                undetected += 1
                continue
            cv2.imwrite(str(p), img)
        rows.append([extract(img, FEATURES[n]) for n in names])
        true_idx.append(lookup[labels[parts[1]]])

    print(f'real-world: {len(rows)} usable, {undetected} card-not-detected (excluded), '
          f'{unknown} without a label/database entry (excluded)')
    if not rows:
        return None
    feats = {n: np.stack([r[j] for r in rows]) for j, n in enumerate(names)}
    return QuerySet(f'real-world(n={len(rows)})', feats, np.array(true_idx))


# =============================================================================
# 3. Vector preparation and projections
# =============================================================================

def prep_vectors(X, channels: int, mode: str) -> np.ndarray:
    """Per-vector normalisation, then L2.
    l2      just L2 normalise
    center  subtract per-channel mean (removes global brightness / colour cast)
    zscore  per-channel mean and std (also removes contrast)
    median  subtract the median (what pHash does)"""
    X = np.asarray(X, dtype=np.float32)
    n, D = X.shape
    if mode == 'median':
        X = X - np.median(X, axis=1, keepdims=True)
    elif mode in ('center', 'zscore'):
        Xc = X.reshape(n, -1, channels)
        Xc = Xc - Xc.mean(axis=1, keepdims=True)
        if mode == 'zscore':
            Xc = Xc / (Xc.std(axis=1, keepdims=True) + 1.0)
        X = Xc.reshape(n, D)
    elif mode != 'l2':
        raise ValueError(mode)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)


class Projection:
    def fit(self, D, sample_fn, cache_key): pass
    def out_dim(self, D): return D
    def __call__(self, Xp): return Xp


class Identity(Projection):
    pass


class RandomProj(Projection):
    """Data-oblivious Johnson-Lindenstrauss projection. Entries are scaled by 1/sqrt(k)
    so that dot products of projected unit vectors are unbiased estimates of the original."""

    def __init__(self, kind: str, k: int, seed: int):
        self.kind, self.k, self.seed = kind, k, seed

    def out_dim(self, D): return self.k

    def fit(self, D, sample_fn, cache_key):
        rng = np.random.default_rng(self.seed)
        k = self.k
        if self.kind == 'gaussian':
            R = rng.standard_normal((D, k), dtype=np.float32) / np.sqrt(k)
        elif self.kind == 'rademacher':
            R = rng.choice(np.array([-1, 1], np.float32), size=(D, k)) / np.sqrt(k)
        elif self.kind == 'sparse':  # Achlioptas: 2/3 zeros, +-sqrt(3/k)
            u = rng.random((D, k), dtype=np.float32)
            R = np.where(u < 1 / 6, 1.0, np.where(u > 5 / 6, -1.0, 0.0)).astype(np.float32) * np.sqrt(3.0 / k)
        else:
            raise ValueError(self.kind)
        self.R = R.astype(np.float32)

    def __call__(self, Xp): return Xp @ self.R


class PCAProj(Projection):
    _cache: dict = {}

    def __init__(self, k: int): self.k = k

    def out_dim(self, D): return self.k

    def fit(self, D, sample_fn, cache_key):
        if cache_key not in PCAProj._cache:
            S = sample_fn()
            mean = S.mean(0)
            Sc = S - mean
            C = (Sc.T @ Sc) / len(S)
            _, V = np.linalg.eigh(C)
            PCAProj._cache[cache_key] = (mean.astype(np.float32), V[:, ::-1].astype(np.float32))
        self.mean, V = PCAProj._cache[cache_key]
        self.W = V[:, :self.k]

    def __call__(self, Xp): return (Xp - self.mean) @ self.W


# =============================================================================
# 4. Methods. Every method: fit(store) / encode_queries(feats) / score_all / score_subset
#    Higher score = better. Binary codes score as 1 - hamming_fraction.
# =============================================================================

class Method:
    features: set = set()
    N: int = 0

    def fit(self, store: DBStore): raise NotImplementedError
    def encode_queries(self, qfeats): raise NotImplementedError
    def score_all(self, enc) -> np.ndarray: raise NotImplementedError
    def score_subset(self, enc, idx) -> np.ndarray: raise NotImplementedError
    @property
    def bytes_per_card(self) -> int: raise NotImplementedError
    @property
    def dims_label(self) -> str: raise NotImplementedError

    def topk(self, enc, k):
        S = self.score_all(enc)
        idx = np.argpartition(S, S.shape[1] - k, axis=1)[:, -k:]
        order = np.argsort(-np.take_along_axis(S, idx, 1), axis=1)
        return np.take_along_axis(idx, order, 1)


class EmbeddingMethod(Method):
    def __init__(self, feature, prep, proj: Projection, binary=False, renorm=False):
        self.feature, self.prep, self.proj = feature, prep, proj
        self.binary, self.renorm = binary, renorm
        self.features = {feature}

    def _embed(self, X):
        Xp = prep_vectors(X, FEATURES[self.feature].channels, self.prep)
        E = self.proj(Xp)
        if self.binary:
            return np.where(E >= 0, 1.0, -1.0).astype(np.float32)
        if self.renorm:
            E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)
        return np.ascontiguousarray(E, dtype=np.float32)

    def fit(self, store):
        X = store.feats[self.feature]
        self.N, D = X.shape
        spec = FEATURES[self.feature]

        def sample_fn():
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(self.N, min(self.N, 20000), replace=False))
            return prep_vectors(X[idx], spec.channels, self.prep)

        self.proj.fit(D, sample_fn, (self.feature, self.prep))
        self.k = self.proj.out_dim(D)
        self.db = np.empty((self.N, self.k), np.float32)
        for i in range(0, self.N, 8192):
            self.db[i:i + 8192] = self._embed(np.asarray(X[i:i + 8192]))

    def encode_queries(self, qfeats):
        return self._embed(qfeats[self.feature])

    def _scale(self, dots):
        return (dots / self.k + 1.0) / 2.0 if self.binary else dots

    def score_all(self, enc):
        return self._scale(enc @ self.db.T)

    def score_subset(self, enc, idx):
        out = np.empty(idx.shape, np.float32)
        for i in range(len(idx)):
            out[i] = self.db[idx[i]] @ enc[i]
        return self._scale(out)

    @property
    def bytes_per_card(self):
        return math.ceil(self.k / 8) if self.binary else 4 * self.k

    @property
    def dims_label(self):
        return f'{self.k}b' if self.binary else str(self.k)


class Fusion(Method):
    def __init__(self, parts: list[tuple[Method, float]]):
        self.parts = parts
        self.features = set().union(*(m.features for m, _ in parts))

    def fit(self, store):
        for m, _ in self.parts:
            m.fit(store)
        self.N = store.N

    def encode_queries(self, qfeats):
        return tuple(m.encode_queries(qfeats) for m, _ in self.parts)

    def score_all(self, enc):
        return sum(w * m.score_all(e) for (m, w), e in zip(self.parts, enc))

    def score_subset(self, enc, idx):
        return sum(w * m.score_subset(e, idx) for (m, w), e in zip(self.parts, enc))

    @property
    def bytes_per_card(self): return sum(m.bytes_per_card for m, _ in self.parts)

    @property
    def dims_label(self): return '+'.join(m.dims_label for m, _ in self.parts)


class TwoStage(Method):
    """coarse.score_all -> top `shortlist` -> fine.score_subset -> final order."""

    def __init__(self, coarse: Method, fine: Method, shortlist: int):
        self.coarse, self.fine, self.shortlist = coarse, fine, shortlist
        self.features = coarse.features | fine.features

    def fit(self, store):
        self.coarse.fit(store)
        self.fine.fit(store)
        self.N = store.N
        self.S = min(self.shortlist, self.N)

    def encode_queries(self, qfeats):
        return self.coarse.encode_queries(qfeats), self.fine.encode_queries(qfeats)

    def _short(self, enc):
        Sc = self.coarse.score_all(enc[0])
        return np.argpartition(Sc, self.N - self.S, axis=1)[:, self.N - self.S:]

    def score_all(self, enc):
        idx = self._short(enc)
        fs = self.fine.score_subset(enc[1], idx)
        full = np.full((len(idx), self.N), -2.0, np.float32)   # below any real score
        np.put_along_axis(full, idx, fs.astype(np.float32), axis=1)
        return full

    def topk(self, enc, k):
        idx = self._short(enc)
        fs = self.fine.score_subset(enc[1], idx)
        order = np.argsort(-fs, axis=1)[:, :min(k, self.S)]
        return np.take_along_axis(idx, order, 1)

    @property
    def bytes_per_card(self): return self.coarse.bytes_per_card + self.fine.bytes_per_card

    @property
    def dims_label(self): return f'{self.coarse.dims_label}>{self.fine.dims_label}'


# =============================================================================
# 5. Method registry
# =============================================================================

def default_prep(feature: str, override: str | None) -> str:
    spec = FEATURES[feature]
    if spec.kind == 'dct':
        return 'median'
    if spec.kind == 'hist':
        return 'l2'
    return override or 'center'


def make_embedding(feature, kind, k=None, seed=0, prep=None) -> EmbeddingMethod:
    prep = prep or default_prep(feature, None)
    if kind == 'dense':
        return EmbeddingMethod(feature, prep, Identity())
    if kind in ('gaussian', 'sparse', 'rademacher'):
        return EmbeddingMethod(feature, prep, RandomProj(kind, k, seed))
    if kind == 'signbits':
        return EmbeddingMethod(feature, prep, RandomProj('gaussian', k, seed), binary=True)
    if kind == 'pca':
        return EmbeddingMethod(feature, prep, PCAProj(k), renorm=True)
    if kind == 'pcabits':
        return EmbeddingMethod(feature, prep, PCAProj(k), binary=True)
    raise ValueError(kind)


RANDOM_KINDS = {'gaussian', 'sparse', 'rademacher', 'signbits'}


def build_registry(args) -> list[tuple[str, Callable[[], Method]]]:
    reg: list[tuple[str, Callable[[], Method]]] = []

    def add(name, fn):
        reg.append((name, fn))

    # ---- baselines (what you have now, plus true pHash)
    if not args.no_baselines:
        avg = lambda: EmbeddingMethod('gray16', 'center', Identity(), binary=True)
        hist = lambda: EmbeddingMethod('hsv_hist', 'l2', Identity())
        add('base/avghash16 (current)', avg)
        add('base/avghash16+hist rerank@3 (current)',
            lambda: TwoStage(avg(), Fusion([(avg(), 0.6), (hist(), 0.4)]), shortlist=3))
        add('base/dct-phash 63b',
            lambda: EmbeddingMethod('dct', 'median', Identity(), binary=True))
        add('base/hsv-hist only', hist)

    feats = args.features
    for f in feats:
        D = FEATURES[f].dim
        prep = default_prep(f, args.prep)

        if 'dense' in args.families:
            add(f'dense/{f}', lambda f=f, prep=prep: make_embedding(f, 'dense', prep=prep))

        for kind in args.families:
            if kind == 'dense':
                continue
            for k in args.jl_dims:
                if k >= D:
                    continue
                seeds = range(args.seeds) if kind in RANDOM_KINDS else [0]
                for s in seeds:
                    suffix = f'@s{s}' if kind in RANDOM_KINDS and args.seeds > 1 else ''
                    add(f'{kind}/{f}/{k}{suffix}',
                        lambda f=f, kind=kind, k=k, s=s, prep=prep:
                        make_embedding(f, kind, k, s, prep))

    # ---- fusion / two-stage combinations
    if 'dense' in args.families and len(feats) >= 2:
        f1, f2 = feats[0], feats[1]
        p1, p2 = default_prep(f1, args.prep), default_prep(f2, args.prep)
        fuse = lambda: Fusion([(make_embedding(f1, 'dense', prep=p1), 0.5),
                               (make_embedding(f2, 'dense', prep=p2), 0.5)])
        add(f'fusion/dense({f1}+{f2})', fuse)

    if not args.no_twostage and 'dense' in args.families:
        for f in feats:
            D = FEATURES[f].dim
            prep = default_prep(f, args.prep)
            for kind, k in (('signbits', 256), ('gaussian', 64)):
                if k >= D:
                    continue
                add(f'2stage/{kind}{k}/{f}->dense @{args.shortlist}',
                    lambda f=f, kind=kind, k=k, prep=prep: TwoStage(
                        make_embedding(f, kind, k, 0, prep),
                        make_embedding(f, 'dense', prep=prep), args.shortlist))
        if len(feats) >= 2:
            f1, f2 = feats[0], feats[1]
            p1, p2 = default_prep(f1, args.prep), default_prep(f2, args.prep)
            add(f'2stage/signbits256/{f1}->fusion({f1}+{f2}) @{args.shortlist}',
                lambda: TwoStage(
                    make_embedding(f1, 'signbits', 256, 0, p1),
                    Fusion([(make_embedding(f1, 'dense', prep=p1), 0.5),
                            (make_embedding(f2, 'dense', prep=p2), 0.5)]),
                    args.shortlist))

    if args.only:
        reg = [(n, f) for n, f in reg if any(s in n for s in args.only)]
    return reg


# =============================================================================
# 6. Evaluation
# =============================================================================

KS = (1, 3, 10, 50, 200)


def evaluate(method: Method, store: DBStore, qs: QuerySet, batch=32, time_n=30) -> dict:
    Q = len(qs.true_idx)
    rank_exact = np.empty(Q)
    rank_name = np.empty(Q)

    for s in range(0, Q, batch):
        e = min(Q, s + batch)
        enc = method.encode_queries({n: a[s:e] for n, a in qs.feats.items()})
        S = method.score_all(enc)
        ti = qs.true_idx[s:e]
        ts = S[np.arange(e - s), ti]
        # pessimistic: ties count against the true card
        rank_exact[s:e] = (S >= ts[:, None]).sum(1)
        for j in range(e - s):
            same = store.name_groups[store.name_ids[ti[j]]]
            best = S[j, same].max()
            # rank among cards with *different* names (reprints of the same card are not errors)
            rank_name[s + j] = (np.count_nonzero(S[j] >= best)
                                - np.count_nonzero(S[j, same] >= best) + 1)

    # latency at batch size 1 (query encoding + scoring + top-10), excluding image feature extraction
    times = []
    for i in range(min(time_n + 2, Q)):
        qf = {n: a[i:i + 1] for n, a in qs.feats.items()}
        t0 = time.perf_counter()
        enc = method.encode_queries(qf)
        method.topk(enc, 10)
        times.append(time.perf_counter() - t0)
    ms = float(np.median(times[2:] or times)) * 1000

    res = {
        'method': None,
        'dims': method.dims_label,
        'bytes': method.bytes_per_card,
        'name1': float(np.mean(rank_name <= 1)) * 100,
        'medrank': float(np.median(rank_exact)),
        'ms': ms,
    }
    for k in KS:
        res[f'r{k}'] = float(np.mean(rank_exact <= k)) * 100
    return res


HEADER = (f"{'method':<54}{'dims':>9}{'B/card':>8}{'top1':>7}{'top3':>7}{'r@10':>7}"
          f"{'r@50':>7}{'r@200':>7}{'name@1':>8}{'medRk':>7}{'ms/q':>8}")


def fmt_row(r: dict) -> str:
    return (f"{r['method'][:53]:<54}{r['dims']:>9}{r['bytes']:>8}{r['r1']:>7.1f}{r['r3']:>7.1f}"
            f"{r['r10']:>7.1f}{r['r50']:>7.1f}{r['r200']:>7.1f}{r['name1']:>8.1f}"
            f"{r['medrank']:>7.0f}{r['ms']:>8.2f}")


def aggregate_seeds(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(re.sub(r'@s\d+$', '', r['method']), []).append(r)
    out = []
    for name, rs in groups.items():
        agg = dict(rs[0])
        agg['method'] = name + (f' (mean of {len(rs)})' if len(rs) > 1 else '')
        for key in ('name1', 'medrank', 'ms', *[f'r{k}' for k in KS]):
            agg[key] = float(np.mean([x[key] for x in rs]))
        agg['top1_sd'] = float(np.std([x['r1'] for x in rs]))
        out.append(agg)
    return out


# =============================================================================
# 7. Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--database', default='data/card_database.json')
    p.add_argument('--images-dir', default='data/card_images', help='reference images: <card_key>.png')
    p.add_argument('--cache-dir', default='data/feature_cache')
    p.add_argument('--limit-db', type=int, default=None, help='only use the first N database cards')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))

    p.add_argument('--features', nargs='+', default=['lab_full',], choices=list(FEATURES))
    p.add_argument('--families', nargs='+', default=['dense', 'gaussian', 'sparse', 'signbits', 'pca', 'pcabits'],
                   choices=['dense', 'gaussian', 'sparse', 'rademacher', 'signbits', 'pca', 'pcabits'])
    p.add_argument('--jl-dims', nargs='+', type=int, default=[16, 32, 64, 128, 256, 512])
    p.add_argument('--seeds', type=int, default=1, help='random-projection seeds to average over')
    p.add_argument('--prep', choices=['l2', 'center', 'zscore'], default=None,
                   help='per-vector normalisation for pixel features (default: center)')
    p.add_argument('--shortlist', type=int, default=200, help='two-stage shortlist size')
    p.add_argument('--no-baselines', action='store_true')
    p.add_argument('--no-twostage', action='store_true')
    p.add_argument('--only', nargs='+', help='only run methods whose name contains one of these substrings')

    p.add_argument('--n-synthetic', type=int, default=1000)
    p.add_argument('--aug-strength', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--real', action='store_true', help='also evaluate on real-world images')
    p.add_argument('--eval-images', default='data/eval_images')
    p.add_argument('--labels', default='data/real_world_labels.csv')

    p.add_argument('--out-csv', default=None)
    p.add_argument('--list-methods', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    registry = build_registry(args)

    if args.list_methods:
        for n, _ in registry:
            print(n)
        print(f'\n{len(registry)} methods')
        return
    if not registry:
        sys.exit('no methods selected')

    needed = sorted(set().union(*(f().features for _, f in registry)))
    store = DBStore(args.database, args.images_dir, args.limit_db)
    print(f'database: {store.N} cards, {len(store.name_groups)} distinct names; '
          f'descriptors: {needed}')
    store.ensure_features(needed, Path(args.cache_dir), args.workers)

    query_sets = []
    if args.n_synthetic > 0:
        query_sets.append(build_synthetic(store, needed, args.n_synthetic,
                                          args.aug_strength, args.seed, args.workers))
    if args.real:
        qs = build_real(args, store, needed)
        if qs is not None:
            query_sets.append(qs)
    if not query_sets:
        sys.exit('no queries: use --n-synthetic N and/or --real')

    csv_rows = []
    for qs in query_sets:
        print(f'\n{"=" * 24} queries: {qs.name} vs {store.N} cards {"=" * 24}')
        print('top1/top3/r@k = exact card (set + number) in top-k, pessimistic on ties;')
        print('name@1 = top-1 has the right card NAME (reprints counted as correct);')
        print('B/card = bytes per database card (bit codes packed); ms/q = batch-1 latency '
              'excluding image feature extraction\n')
        print(HEADER)
        rows = []
        for name, factory in registry:
            m = factory()
            t0 = time.time()
            m.fit(store)
            fit_s = time.time() - t0
            r = evaluate(m, store, qs)
            r['method'] = name
            r['fit_s'] = fit_s
            rows.append(r)
            print(fmt_row(r), flush=True)
            csv_rows.append({'queryset': qs.name, **r})
            del m
            gc.collect()

        if args.seeds > 1:
            print(f'\n--- averaged over {args.seeds} seeds ---')
            print(HEADER + f"{'top1_sd':>9}")
            for r in aggregate_seeds(rows):
                print(fmt_row(r) + f"{r['top1_sd']:>9.2f}")

    if args.out_csv and csv_rows:
        with open(args.out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        print(f'\nwrote {args.out_csv}')


if __name__ == '__main__':
    main()
