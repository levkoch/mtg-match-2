import cv2
import numpy as np
import json
from pathlib import Path
from typing import Any, Literal, Optional, Tuple
import csv

from detect_legacy import detect_card_edges_with_border, detect_card_edges_with_sides
from build_database import Card

# bin versions we are testing out
# (we use more bins for the hue since it's more important for color differentiation)
BIN_VERSIONS: list[tuple[str, tuple[int, int, int]]] = [
    ('bin_A', (8, 8, 8)),    # 512 features
    ('bin_B', (16, 16, 16)), # 4096 features
    ('bin_C', (16, 8, 8)),   # 1024 features
    ('bin_D', (32, 8, 8)),   # 2048 features
    ('bin_E', (4, 4, 4)),    # 64 features
    ('bin_F', (8, 4, 4)),    # 128 features
    ('bin_G', (16, 4, 4)),   # 256 features
]


class HistogramMatcher:
    def __init__(self, cards: list[Card], hists: list[list[float]]):
        if len(cards) != len(hists): 
            raise ValueError('each card must have a matching histogram')
        self.cards = cards
        self.db_hists = np.array(hists, dtype=np.float32)
        self.card_to_idx = {card.card_key: i for i, card in enumerate(cards)}

    def find_matches(self, query_hist, top_k=5) -> list[dict[str, Card | float]]:
        """
        Find top k matching cards
        EXPECTS ALL VECTORS TO BE NORMALIZED
        (or else it won't be cosine similarity any longer)
        """

        scores = np.dot(self.db_hists, np.array(query_hist).flatten())
        top_indices = np.argsort(scores)[-top_k:][::-1]

        return [{"card": self.cards[i], "score": scores[i]} for i in top_indices]

    def rerank_candidates(
        self, query_hist: np.ndarray, candidates: list[dict]
    ) -> list[dict]:
        """
        Re-rank pHash candidates using histogram similarity.

        Args:
            query_hist: Normalized histogram of query image
            candidates: List of dicts with 'card' and 'score' keys from pHash matching

        Returns:
            Re-ranked list with combined scores
        """
        query_hist = query_hist.flatten().astype(np.float32)

        for candidate in candidates:
            card: Card = candidate["card"]
            idx = self.card_to_idx.get(card.card_key)
            if idx is not None:
                hist_score = float(np.dot(self.db_hists[idx], query_hist))
            else:
                hist_score = 0.0

            # Combine: pHash score and histogram score
            phash_score = candidate.get("score", 1 - candidate.get("hash_distance", 0))
            candidate["hist_score"] = hist_score
            candidate["combined_score"] = 0.6 * phash_score + 0.4 * hist_score

        # Sort by combined score
        candidates.sort(key=lambda x: x["combined_score"], reverse=True)
        return candidates


class CardMatcher:
    """Complete card detection and matching pipeline with perceptual hashing."""

    def __init__(
        self,
        database_path: str = "./data/card_database.json",
        bin_version: str = "bin_G", # default to our best bin G
        match: bool = False
    ):
        self.database_path = database_path
        self.database: dict[str, Card] = {}
        self.card_keys: list[str] = []
    
        self.bin_name: str = bin_version
        self.bin_counts: tuple[int, int, int] = dict(BIN_VERSIONS).get(
            bin_version, (16, 4, 4)
        )

        self.matcher = None
        #self.db_hashes = []
        #self.db_hists = []

        self.db_hash_bits = None
        self.db_hist_bits = None
        
        self.match_filter = MatchFilter(model_path="./data/match_filter_model.pkl") if match else None

        self.load_database()

    def load_database(self):
        """Load card database from JSON file and convert to Card objects."""
        if not Path(self.database_path).exists():
            print(f"Database not found: {self.database_path}")
            return

        with open(self.database_path, "r") as f:
            raw_data = json.load(f)

        # Convert raw JSON data to Card objects
        for card_key, card_data in raw_data.items():
            card = Card(
                name=card_data["name"],
                collector_num=card_data["collector_num"],
                set_code=card_data["set_code"],
                image_url=card_data["image_url"],
                scryfall_url=card_data["scryfall_url"]
            )

            self.card_keys.append(card_key)
            self.database[card_key] = card

            #self.db_hashes.append(card_data['perceptual_hash'])
            #self.db_hists.append(card_data[self.bin_name])

        #self.db_hash_bits = np.array([
        #    np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8)) for h in self.db_hashes
        #])

        #self.db_hist_bits = np.array(self.db_hists, dtype=np.float32)
            
        print(f"Loaded {len(self.database)} cards from database")

    def order_corners(self, corners: np.ndarray) -> np.ndarray:
        """Order corners as: top-left, top-right, bottom-right, bottom-left"""
        corners = corners.reshape(4, 2)

        # Sort by y-coordinate to get top and bottom pairs
        sorted_by_y = corners[corners[:, 1].argsort()]
        top_points = sorted_by_y[:2]
        bottom_points = sorted_by_y[2:]

        # Sort each pair by x-coordinate
        top_left, top_right = top_points[top_points[:, 0].argsort()]
        bottom_left, bottom_right = bottom_points[bottom_points[:, 0].argsort()]

        return np.array([top_left, top_right, bottom_right, bottom_left])

    def normalize_card(
        self,
        image: np.ndarray,
        corners: np.ndarray,
        output_size: Tuple[int, int] = (
            488,
            680,
        ),  # card images in database are 488x680 pixels
    ) -> np.ndarray:
        """Apply perspective correction to extract normalized card."""
        corners = self.order_corners(corners).astype(np.float32)

        w, h = output_size
        target_corners = np.array(
            [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
        )

        # Compute perspective transform
        M = cv2.getPerspectiveTransform(corners, target_corners)
        normalized = cv2.warpPerspective(image, M, output_size)

        return normalized

    def detect_and_extract_card(
        self, image: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Detect card in image and extract normalized version.
        Returns the normalized card and the corner points we found
        """

        corners, debug_img = detect_card_edges_with_border(image)

        if corners is None:
            # print("Card detection failed")
            return None, None

        # Load original image and normalize
        original_image = image.copy()
        if original_image is None:
            # print("Could not load image")
            return None, None

        try:
            corners_array = np.array(corners)
            normalized_card = self.normalize_card(original_image, corners_array)
            return normalized_card, corners_array
        except Exception as e:
            # print(f"  Normalization failed: {e}")
            return None, None

    def preprocess_card_image(self, card_image: np.ndarray) -> np.ndarray:
        # TODO: something we should investigate
        """Apply preprocessing to reduce glare and improve consistency."""

        # These steps are the same used in building the database
        # Convert to LAB color space for better luminance control
        lab = cv2.cvtColor(card_image, cv2.COLOR_BGR2LAB)

        # Apply CLAHE to L channel to reduce glare effects
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])

        # Convert back to BGR
        processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Gaussian blur to reduce noise
        processed = cv2.GaussianBlur(processed, (3, 3), 0)

        return processed

    def compute_perceptual_hash(
        self, card_image: np.ndarray, hash_size: int = 16
    ) -> str:
        """Compute perceptual hash of card image."""
        # Preprocess the image
        processed = self.preprocess_card_image(card_image)

        # Resize to small fixed size for hashing
        small = cv2.resize(
            processed, (hash_size, hash_size), interpolation=cv2.INTER_AREA
        )

        # Convert to grayscale for hash computation
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # Compute average pixel value
        avg = np.mean(gray)

        # Create binary hash based on whether each pixel is above/below average
        binary_hash = (gray > avg).flatten()

        # Convert to hex string
        hash_bytes = np.packbits(binary_hash)
        return "".join(f"{byte:02x}" for byte in hash_bytes)

    def compute_color_histogram(self, card_image: np.ndarray) -> np.ndarray:
        """Compute color histogram for additional matching."""
        # Use HSV for better color representation
        # HSV separates color information from brightness
        # H = Hue (actual color: 0-180°)
        # S = Saturation (color intensity: 0-255)
        # V = Value (brightness: 0-255)
        hsv = cv2.cvtColor(card_image, cv2.COLOR_BGR2HSV)

        # Compute 3D histogram
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None, self.bin_counts, [0, 180, 0, 256, 0, 256]
        )

        # Normalize
        hist = cv2.normalize(hist, None, norm_type=cv2.NORM_L2)

        return hist.flatten()

    def hamming_distance_vectorized(self, query_hash: str) -> np.ndarray:
        """Calculate Hamming distance using numpy unpackbits."""
        #if len(self.db_hashes) == 0:
        #    return np.array([])
        
        # Convert hex to bit arrays
        query_bytes = np.frombuffer(bytes.fromhex(query_hash), dtype=np.uint8)
        query_bits = np.unpackbits(query_bytes)
    
        # XOR and count differences
        differences = np.sum(self.db_hash_bits != query_bits, axis=1)
        
        # Normalize
        total_bits = len(query_bits)
        return differences / total_bits

    def match_perceptual_hash(
        self, card_image: np.ndarray, top_k: int = 5
    ) -> Optional[list[dict]]:
        """Match card using perceptual hash only - vectorized version with numpy top-k."""
        if len(self.database) == 0:
            return None

        # Extract features from query image
        query_hash = self.compute_perceptual_hash(card_image)

        # Vectorized distance computation for all hashes at once
        hash_distances = self.hamming_distance_vectorized(query_hash)
        
        if len(hash_distances) == 0:
            return None
        
        # Use numpy argpartition to find top-k smallest distances efficiently
        # This is O(n) instead of O(n log n) for full sort
        k = min(top_k, len(hash_distances))
        top_k_indices = np.argpartition(hash_distances, k-1)[:k]
        
        # Sort only the top-k results
        top_k_indices = top_k_indices[np.argsort(hash_distances[top_k_indices])]
        
        # Build results for top-k only - use card_keys list to get cards
        return [
            {
                "card": self.database[self.card_keys[idx]],
                "hash_distance": float(hash_distances[idx]),
                "score": 1.0 - float(hash_distances[idx]),
            }
            for idx in top_k_indices
        ]

    
    def match_histogram(
        self, card_image: np.ndarray, top_k: int = 5
    ) -> list[dict[str, Card | float]]:
        """Match card using color histogram."""
        if self.matcher is None:
            # Prepare matcher - use the cached data from load_database
            cards = [self.database[key] for key in self.card_keys]
            # self.matcher = HistogramMatcher(cards, self.db_hists)

        query_hist = self.compute_color_histogram(card_image)
        return self.matcher.find_matches(query_hist, top_k=top_k)

    def process_image_old(
        self, image_path: str, display: bool = True, 
        match_func: Literal['perceptual', 'histogram', 'combined'] = "perceptual", 
        top_k: int = 5
    ) -> Tuple[Optional[Card], Optional[np.ndarray], Optional[np.ndarray], Optional[list[dict]]]:
        """Complete pipeline: detect → normalize → match.
        Returns:
        - card dataclass with information,
        - normalized detected card image,
        - corners of the detected card (within the overall image passed in)
        - """

        # Detection and normalization
        normalized_card, corners = self.detect_and_extract_card(image_path)

        if normalized_card is None:
            return None, None, None, None

        if match_func == "histogram":
            matches = self.match_histogram(normalized_card, top_k)
            card = matches[0]["card"] if matches else None
            top_matches = matches
        elif match_func == "combined":
            # Get top-5 from pHash, then re-rank with histogram
            top_matches = self.match_perceptual_hash(normalized_card, top_k)
            if top_matches and self.matcher is None:
                # Initialize histogram matcher if needed
                self.match_histogram(normalized_card, top_k=1)
            if top_matches and self.matcher:
                query_hist = self.compute_color_histogram(normalized_card)
                top_matches = self.matcher.rerank_candidates(query_hist, top_matches)
            card = top_matches[0]["card"] if top_matches else None
        else:  # perceptual
            top_matches = self.match_perceptual_hash(normalized_card, top_k)
            card = top_matches[0]["card"] if top_matches else None

        # Display results
        if display:
            self.display_results(image_path, normalized_card, corners, card, top_matches[0]['score'])

        return card, normalized_card, corners, top_matches
    
    def process_image(
        self, image_path: str, display: bool = True, 
        match_func: Literal['perceptual', 'histogram', 'combined'] = "perceptual", 
        top_k: int = 3, # use k=3, as the forest only cares about the top 3 items.
        use_filter: bool = True
    ) -> Tuple[Optional[Card], Optional[np.ndarray], Optional[np.ndarray], Optional[list[dict]]]:
        """
        Complete pipeline: detect → normalize → match → filter.
        
        Args:
            image_path: Path to input image
            display: Whether to display results
            match_func: Matching method ('perceptual', 'histogram', 'combined')
            top_k: Number of top matches to return
            use_filter: Whether to apply Random Forest filter to reduce false positives
            
        Returns:
            - card dataclass with information (or None if filtered out)
            - normalized detected card image
            - corners of the detected card
            - top_matches list with confidence scores added
        """
        
        # Detection and normalization
        normalized_card, corners = self.detect_and_extract_card(image_path)

        if normalized_card is None:
            return None, None, None, None

        if match_func == "histogram":
            matches = self.match_histogram(normalized_card, top_k)
            card = matches[0]["card"] if matches else None
            top_matches = matches
        elif match_func == "combined":
            # Get top-5 from pHash, then re-rank with histogram
            top_matches = self.match_perceptual_hash(normalized_card, top_k)
            if top_matches and self.matcher is None:
                # Initialize histogram matcher if needed
                self.match_histogram(normalized_card, top_k=1)
            if top_matches and self.matcher:
                query_hist = self.compute_color_histogram(normalized_card)
                top_matches = self.matcher.rerank_candidates(query_hist, top_matches)
            card = top_matches[0]["card"] if top_matches else None
        else:  # perceptual
            top_matches = self.match_perceptual_hash(normalized_card, top_k)
            card = top_matches[0]["card"] if top_matches else None

        # Apply filter if enabled
        filter_accepted = True
        filter_confidence = 1.0
        
        if use_filter and hasattr(self, 'match_filter') and self.match_filter is not None:
            filter_accepted, filter_confidence = self.match_filter.should_accept_match(top_matches)
            
            if not filter_accepted:
                # Match was filtered out as likely false positive
                card = None
                if display: 
                    print(f"Match filtered out (confidence: {filter_confidence:.3f} < {self.match_filter.threshold:.3f})")
        
        # Add filter confidence to top matches
        if top_matches:
            top_matches[0]['filter_confidence'] = filter_confidence
            top_matches[0]['filter_accepted'] = filter_accepted

        # Display results
        if display:
            score = top_matches[0]['score'] if top_matches else 0
            self.display_results(image_path, normalized_card, corners, card, score)
            if use_filter and hasattr(self, 'match_filter'):
                status = ":) ACCEPTED" if filter_accepted else ":( FILTERED"
                print(f"Filter: {status} (confidence: {filter_confidence:.3f})")

        return card, normalized_card, corners, top_matches

    def display_results(
        self,
        image: np.ndarray,
        normalized_card: np.ndarray,
        corners: np.ndarray,
        card: Optional[Card],
        score: float,
    ):
        """Display detection and matching results."""
        import matplotlib.pyplot as plt

        # Load original image
        original = image.copy()

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Original with detection
        img_with_corners = original.copy()
        if corners is not None:
            cv2.drawContours(img_with_corners, [corners.astype(int)], 0, (0, 255, 0), 3)
            for point in corners:
                cv2.circle(
                    img_with_corners, tuple(point.astype(int)), 8, (0, 0, 255), -1
                )

        axes[0].imshow(cv2.cvtColor(img_with_corners, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Card Detection")
        axes[0].axis("off")

        # Normalized with match result
        axes[1].imshow(cv2.cvtColor(normalized_card, cv2.COLOR_BGR2RGB))
        card_display = f"{card.name} ({card.set_code} # {card.collector_num})" if card else "No Match"
        title = f'Normalized Card\n{card_display}\n(Score: {score:.3f})'
        axes[1].set_title(title)
        axes[1].axis("off")

        plt.tight_layout()
        plt.show()

    def get_card_info(self, card_name: str) -> Optional[Card]:
        """Get full card info by name."""
        for card in self.database.values():
            if card.name == card_name:
                return card
        return None

