import time
import cv2 as cv
from pathlib import Path
from collections import deque
from functools import lru_cache

from match import FastCardMatcher

base_path = Path(__file__).parent.resolve().as_posix()

matcher = FastCardMatcher(f'{base_path}/data/card_database.json',
                          method='pca:lab_full:128')

# i recommend using an iphone camera over continuity camera
# it might be stream 1 or 2 or 3
cap = cv.VideoCapture(2)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

last_card = None
last_top_matches = None
recent_confidences = deque(maxlen=10)
prior_time = time.time()
last_detection = 0
LINGER_LOOPS = 10  # iterations

# layout constants
RIGHT_MARGIN = 40
TOP_MARGIN = 60
SPACING = 20
TEXT_BOX_W = 300
TEXT_BOX_H = 90


@lru_cache(maxsize=256)
def load_reference(card_key):
    """Load each reference image once instead of hitting the disk every frame."""
    path = f'{base_path}/data/card_images/{card_key}.png'
    img = cv.imread(path)
    if img is None:
        print(f'no card found at {path}')
    return img


def resize_to_height(img, height):
    width = int(img.shape[1] * (height / img.shape[0]))
    return cv.resize(img, (width, height))


def paste(dst, src, x, y):
    """Paste src into dst at (x, y). Returns False (and does nothing) if it won't fit."""
    h, w = src.shape[:2]
    if x < 0 or y < 0 or x + w > dst.shape[1] or y + h > dst.shape[0]:
        return False
    dst[y:y + h, x:x + w] = src
    return True


while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    frame_h, frame_w = frame.shape[:2]

    result = frame.copy()

    card, normalized, corners, top_matches = matcher.process_image(
        frame, display=False, match_func='combined', top_k=3, use_filter=True
    )

    processing_time = time.time() - prior_time
    prior_time = time.time()

    if top_matches is not None and len(top_matches) > 0:
        new_conf = top_matches[0]["score"]
    else:
        new_conf = None

    if new_conf is not None:
        recent_confidences.append(new_conf)

    avg_conf = (sum(recent_confidences) / len(recent_confidences)) if recent_confidences else 0.0

    should_update = False
    if card is not None and new_conf is not None:
        if last_card is None:
            should_update = True
        elif new_conf > avg_conf:
            should_update = True

    if should_update:
        last_card = card
        last_top_matches = top_matches
        last_detection = 0
    else:
        last_detection += 1
        if last_detection > LINGER_LOOPS:
            last_card = None
            last_top_matches = None
            recent_confidences.clear()

    stable_card = last_card
    stable_matches = last_top_matches

    if corners is not None:
        corners_int = corners.astype(int)
        cv.drawContours(result, [corners_int], 0, (0, 255, 0), 3)
        for point in corners_int:
            cv.circle(result, tuple(point), 8, (0, 0, 255), -1)

    # info blocks: normalized crop, text box, reference image.
    thumb_h = int(frame_h * 0.30)
    y = TOP_MARGIN

    if normalized is not None:
        norm_small = resize_to_height(normalized, thumb_h)
        norm_x = frame_w - norm_small.shape[1] - RIGHT_MARGIN
        if paste(result, norm_small, norm_x, y):
            cv.rectangle(result, (norm_x, y),
                         (norm_x + norm_small.shape[1], y + thumb_h), (255, 255, 255), 2)
    y += thumb_h + SPACING

    if stable_card is None:
        cv.putText(result, "No Card Detected", (frame_w - 350, 40),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    else:
        text_x = frame_w - TEXT_BOX_W - RIGHT_MARGIN
        box_tl = (text_x - 10, y)
        box_br = (frame_w - RIGHT_MARGIN, y + TEXT_BOX_H)

        cv.rectangle(result, box_tl, box_br, (0, 0, 0), -1)
        cv.rectangle(result, box_tl, box_br, (255, 255, 255), 2)

        cv.putText(result, stable_card.name, (text_x, y + 25),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv.putText(result, f"{stable_card.set_code} #{stable_card.collector_num}",
                   (text_x, y + 50),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv.putText(result,
                   f"Score: {stable_matches[0]['score']:.3f}  "
                   f"Time: {processing_time:.3f}",
                   (text_x, y + 75),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        y += TEXT_BOX_H + SPACING

        ref_image = load_reference(stable_card.card_key)
        if ref_image is not None:
            ref_small = resize_to_height(ref_image, thumb_h)
            ref_x = frame_w - ref_small.shape[1] - RIGHT_MARGIN
            if paste(result, ref_small, ref_x, y):
                cv.rectangle(result, (ref_x, y),
                             (ref_x + ref_small.shape[1], y + thumb_h), (255, 255, 255), 2)
                cv.putText(result, "Reference", (ref_x, y - 5),
                           cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            else:
                print(f'reference image does not fit: y={y}, h={thumb_h}, frame={frame_w}x{frame_h}')

    cv.imshow('Mtg-Match Detection', result)

    if cv.waitKey(1) == ord('q'):
        break

# cleanup
cap.release()
cv.destroyAllWindows()