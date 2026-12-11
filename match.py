"""
Drop-in replacement for CardMatcher that matches with the descriptors / compression
schemes from explore_matching.py instead of the 16x16 average hash.

Detection and perspective normalization are inherited unchanged from CardMatcher;
only the matching step is replaced. process_image() keeps the same signature and
return value, so demo_video.py / evaluate_real_world.py only need the constructor
swapped.

    from fast_matcher import FastCardMatcher
    matcher = FastCardMatcher(f'{base_path}/data/card_database.json',
                              method='pca:lab_full:128')
    matcher.match_filter.set_threshold(0.0)

Method spec strings
    dense:<feature>                      full descriptor, cosine           (e.g. dense:lab_full)
    pca:<feature>:<k>                    PCA to k dims, cosine             (e.g. pca:lab_full:128)
    pcabits:<feature>:<k>                sign bits of PCA, Hamming         (e.g. pcabits:lab_full:256)
    signbits:<feature>:<k>               SimHash (random sign bits)
    gaussian|sparse:<feature>:<k>        Johnson-Lindenstrauss projection
    twostage:<coarse>:<k>:<feature>      shortlist with a compact code (coarse = signbits|pcabits|
                                         gaussian|pca), rerank the shortlist with dense <feature>

The database descriptors are loaded from the cache that explore_matching.py wrote
(data/feature_cache); they are computed on first use if missing.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from detect import detect_card_edges
from match_legacy import CardMatcher
from explore_matching import DBStore, FEATURES, Method, TwoStage, extract, make_embedding


def build_method(spec: str, shortlist: int = 200) -> Method:
    p = spec.split(':')
    kind = p[0]
    if kind == 'dense' and len(p) == 2:
        return make_embedding(p[1], 'dense')
    if kind == 'twostage' and len(p) == 4:
        coarse_kind, k, feature = p[1], int(p[2]), p[3]
        return TwoStage(make_embedding(feature, coarse_kind, k),
                        make_embedding(feature, 'dense'), shortlist)
    if kind in ('pca', 'pcabits', 'signbits', 'gaussian', 'sparse', 'rademacher') and len(p) == 3:
        return make_embedding(p[1], kind, int(p[2]))
    raise ValueError(f'unrecognised method spec: {spec!r} (see module docstring)')


def _scores_for(index: Method, enc, idx: np.ndarray) -> np.ndarray:
    """Final-stage scores for the already-chosen candidates idx (shape (1, k))."""
    if isinstance(index, TwoStage):
        return index.fine.score_subset(enc[1], idx)
    return index.score_subset(enc, idx)


class MarginFilter:
    """Stand-in for MatchFilter. The old random forest was trained on the old hash/histogram
    score distribution and can't be reused with these scores.

    'Confidence' is the margin between the best candidate and the best candidate with a
    *different card name* (reprints of the same card don't count against it).
    The threshold's scale depends on the method, so calibrate it (see evaluate_real_world.py);
    0.0 accepts everything."""

    def __init__(self, threshold: float = 0.0):
        self.threshold = threshold

    def set_threshold(self, threshold: float):
        self.threshold = threshold

    def should_accept_match(self, top_matches):
        if not top_matches:
            return False, 0.0
        conf = float(top_matches[0].get('margin', 0.0))
        return conf >= self.threshold, conf


class FastCardMatcher(CardMatcher):
    def __init__(
        self,
        database_path: str = './data/card_database.json',
        method: str = 'pca:lab_full:128',
        image_dir: str | None = None,
        cache_dir: str | None = None,
        shortlist: int = 200,
        margin_k: int = 10,
    ):
        super().__init__(database_path)  # loads Card objects + detection helpers
        data_dir = Path(database_path).resolve().parent
        self.method_spec = method
        self.margin_k = margin_k

        self.store = DBStore(database_path, image_dir or data_dir / 'card_images')
        self.index = build_method(method, shortlist)
        self.feature_names = sorted(self.index.features)
        self.store.ensure_features(
            self.feature_names, Path(cache_dir or data_dir / 'feature_cache'),
            workers=max(1, (os.cpu_count() or 2) - 1))
        self.index.fit(self.store)

        self.match_filter = MarginFilter(0.0)
        print(f'FastCardMatcher ready: {method} over {self.store.N} cards')

    # ------------------------------------------------------------------ matching
    def match_card(self, normalized: np.ndarray, top_k: int = 3) -> list[dict]:
        qf = {n: extract(normalized, FEATURES[n])[None, :] for n in self.feature_names}
        enc = self.index.encode_queries(qf)

        k = min(max(top_k, self.margin_k), self.store.N)
        idx = self.index.topk(enc, k)                    # (1, k), best first
        scores = _scores_for(self.index, enc, idx)[0]
        order = np.argsort(-scores)                      # make sure the final stage decides order
        idx, scores = idx[0][order], scores[order]

        names = [self.store.meta[i][0] for i in idx]
        other = [s for s, n in zip(scores, names) if n != names[0]]
        margin = float(scores[0] - (max(other) if other else scores[-1]))

        matches = []
        for rank in range(min(top_k, len(idx))):
            key = self.store.keys[idx[rank]]
            matches.append({'card': self.database[key], 'score': float(scores[rank])})
        matches[0]['margin'] = margin
        return matches

    def process_image(
        self,
        image: np.ndarray,
        display: bool = True,
        match_func: str = 'ignored',   # kept for signature compatibility
        top_k: int = 3,
        use_filter: bool = True,
    ):
        corners = detect_card_edges(image)
        if corners is None:
            return None, None, None, None

        normalized = self.normalize_card(image, np.array(corners))

        top_matches = self.match_card(normalized, top_k)
        card = top_matches[0]['card'] if top_matches else None

        accepted, confidence = True, 1.0
        if use_filter and top_matches:
            accepted, confidence = self.match_filter.should_accept_match(top_matches)
            if not accepted:
                card = None
        if top_matches:
            top_matches[0]['filter_confidence'] = confidence
            top_matches[0]['filter_accepted'] = accepted

        return card, normalized, corners, top_matches