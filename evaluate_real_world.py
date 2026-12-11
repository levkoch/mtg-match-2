import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from build_database import Card  # noqa: F401 (needed by the database loader)
from match import FastCardMatcher
from match_legacy import CardMatcher

base_path = Path(__file__).parent.resolve().as_posix()

OUTCOMES = ('correct', 'wrong', 'no_match', 'no_card_found')
OUTCOME_COLORS = {  # BGR
  'correct': (0, 160, 0),
  'wrong': (0, 0, 200),
  'no_match': (0, 140, 220),
  'no_card_found': (120, 0, 120),
}
OUTCOME_TEXT = {
  'correct': 'CORRECT',
  'wrong': 'WRONG CARD',
  'no_match': 'NO MATCH (below threshold / filtered)',
  'no_card_found': 'NO CARD FOUND IN IMAGE (no corners)',
}

PANEL_HEIGHT = 500
MAX_CANVAS_WIDTH = 1800


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def fmt_card(label):
  name, set_code, num = label
  return f'{name} ({set_code} #{num})'


def classify(card, corners, expected):
  if card is None:
    return 'no_card_found' if corners is None else 'no_match'
  if expected == (card.name, card.set_code, card.collector_num):
    return 'correct'
  return 'wrong'


def ascii_safe(text):
  # cv.putText only supports ASCII
  return str(text).encode('ascii', 'replace').decode('ascii')


def fit_height(img, height, caption):
  """Resize to a fixed height (placeholder if img is None) and add a caption."""
  if img is None:
    panel = np.full((height, int(height * 0.72), 3), 40, dtype=np.uint8)
    cv.putText(panel, 'N/A', (panel.shape[1] // 2 - 25, height // 2),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
  else:
    if img.ndim == 2:
      img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
      img = cv.cvtColor(img, cv.COLOR_BGRA2BGR)
    width = max(1, int(img.shape[1] * (height / img.shape[0])))
    panel = cv.resize(img, (width, height))
  cv.rectangle(panel, (0, 0), (panel.shape[1] - 1, 22), (0, 0, 0), -1)
  cv.putText(panel, caption, (6, 16), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
  cv.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), (255, 255, 255), 1)
  return panel


def build_display_frame(image_path, normalized, corners, card, top_matches,
                        expected, outcome):
  original = cv.imread(str(image_path))
  if original is not None and corners is not None:
    pts = np.asarray(corners).astype(int)
    thickness = max(2, original.shape[1] // 400)
    cv.drawContours(original, [pts], 0, (0, 255, 0), thickness)
    for p in pts:
      cv.circle(original, tuple(int(v) for v in p), thickness * 3, (0, 0, 255), -1)

  ref_image = None
  if card is not None:
    ref_image = cv.imread(f'{base_path}/data/card_images/{card.card_key}.png')

  panels = [
    fit_height(original, PANEL_HEIGHT, 'Input + detected corners'),
    fit_height(normalized, PANEL_HEIGHT, 'Normalized (warped) card'),
    fit_height(ref_image, PANEL_HEIGHT, 'Matched reference'),
  ]
  row = np.hstack(panels)

  # Banner with outcome / detected / expected text
  banner = np.full((110, row.shape[1], 3), OUTCOME_COLORS[outcome], dtype=np.uint8)
  font = cv.FONT_HERSHEY_SIMPLEX
  cv.putText(banner, f'{image_path.stem}: {OUTCOME_TEXT[outcome]}', (10, 28),
             font, 0.8, (255, 255, 255), 2)
  detected_txt = fmt_card((card.name, card.set_code, card.collector_num)) if card else 'none'
  cv.putText(banner, ascii_safe(f'Detected: {detected_txt}'), (10, 58),
             font, 0.6, (255, 255, 255), 1)
  cv.putText(banner, ascii_safe(f'Expected: {fmt_card(expected)}'), (10, 82),
             font, 0.6, (255, 255, 255), 1)
  if top_matches:
    alts = ' | '.join(
      f"{i + 1}. {m['score']:.2f}" for i, m in enumerate(top_matches[:3])
    )
    cv.putText(banner, f'Top scores: {alts}', (10, 104), font, 0.5, (230, 230, 230), 1)

  frame = np.vstack([banner, row])
  if frame.shape[1] > MAX_CANVAS_WIDTH:
    scale = MAX_CANVAS_WIDTH / frame.shape[1]
    frame = cv.resize(frame, None, fx=scale, fy=scale)
  return frame


def breakdown_rows(stats):
  """stats: key -> Counter of outcomes. Returns rows sorted worst-first."""
  rows = []
  for key, c in stats.items():
    total = sum(c.values())
    correct = c['correct']
    rows.append({
      'key': key,
      'total': total,
      'correct': correct,
      'wrong': c['wrong'],
      'none': c['no_match'] + c['no_card_found'],
      'fails': total - correct,
      'fail_rate': (total - correct) / total if total else 0.0,
    })
  rows.sort(key=lambda r: (-r['fail_rate'], -r['fails'], str(r['key'])))
  return rows


def print_breakdown(title, stats, name_fn, top_n=None, only_failures=False):
  rows = breakdown_rows(stats)
  if only_failures:
    rows = [r for r in rows if r['fails'] > 0]
  if top_n is not None:
    rows = rows[:top_n]

  print(f'\n=== {title} ===')
  if not rows:
    print('  (no failures)')
    return
  names = [name_fn(r['key']) for r in rows]
  width = min(max(len(n) for n in names), 60)
  print(f"  {'':<{width}}  {'total':>5} {'ok':>4} {'wrong':>5} {'none':>5} {'fail%':>6}")
  for r, n in zip(rows, names):
    print(f"  {n[:width]:<{width}}  {r['total']:>5} {r['correct']:>4} "
          f"{r['wrong']:>5} {r['none']:>5} {r['fail_rate'] * 100:>5.1f}%")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def parse_args():
  p = argparse.ArgumentParser(description='Evaluate card matching on real-world images.')
  p.add_argument('--display', action='store_true',
                 help='show each detection in a window (keys: any=next, s=stop displaying, q=quit)')
  p.add_argument('--failures-only', action='store_true',
                 help='with --display, only show images that were not matched correctly')
  p.add_argument('--wait', type=int, default=0,
                 help='ms to wait per displayed image (0 = wait for key press)')
  p.add_argument('--top-n', type=int, default=10,
                 help='how many of the worst cards to list in the report')
  p.add_argument('--threshold', type=float, default=0.0,
                 help='match filter threshold')
  p.add_argument('--images-dir', default=f'{base_path}/data/eval_images')
  p.add_argument('--labels', default=f'{base_path}/data/real_world_labels.csv')
  p.add_argument('--results-csv', default=None,
                 help='optional path to write per-image results as CSV')
  return p.parse_args()


def main():
  args = parse_args()

  matcher = FastCardMatcher(f'{base_path}/data/card_database.json',
                            method='pca:lab_full:128')
  matcher.match_filter.set_threshold(args.threshold)

  files = sorted(Path(args.images_dir).glob('*.jpeg'))
  print(f'found {len(files)} images')

  labels = {}
  with open(args.labels, mode='r', newline='', encoding='utf-8') as f:
    for row in csv.DictReader(f):
      labels[row['card_id']] = (row['name'], row['set'].lower(), row['collector_number'])

  by_card = defaultdict(Counter)        # card_id -> outcome counts
  by_background = defaultdict(Counter)  # background -> outcome counts
  confusions = Counter()                # (expected_id, predicted_label) -> count
  results = []                          # per-image records
  displaying = args.display
  aborted = False

  for file in files:
    parts = file.stem.split('-')
    if len(parts) != 2:
      print(f'skipping {file.name}: expected "<background>-<card_id>.jpeg"')
      continue
    background, card_id = parts
    if card_id not in labels:
      print(f'skipping {file.name}: no label for card_id {card_id}')
      continue
    expected = labels[card_id]

    card, normalized, corners, top_matches = matcher.process_image(
      str(file), display=False, match_func='combined', top_k=3, use_filter=True
    )

    outcome = classify(card, corners, expected)
    by_card[card_id][outcome] += 1
    by_background[background][outcome] += 1

    predicted = None
    score = None
    if card is not None:
      predicted = (card.name, card.set_code, card.collector_num)
      if top_matches:
        score = top_matches[0]['score']
    if outcome == 'wrong':
      confusions[(card_id, predicted)] += 1

    results.append({
      'file': file.name, 'background': background, 'card_id': card_id,
      'outcome': outcome, 'expected': fmt_card(expected),
      'detected': fmt_card(predicted) if predicted else '', 'score': score,
    })

    if outcome == 'correct':
      print(f'{file.stem} detected as {fmt_card(predicted)} successful')
    elif outcome == 'wrong':
      print(f'{file.stem} detected as {fmt_card(predicted)} expected {expected}')
    elif outcome == 'no_match':
      print(f'{file.stem} no match found (card region found, rejected) | expected {expected}')
    else:
      print(f'{file.stem} no card found in image | expected {expected}')

    if displaying and (not args.failures_only or outcome != 'correct'):
      frame = build_display_frame(file, normalized, corners, card, top_matches,
                                  expected, outcome)
      cv.imshow('Evaluation (any key=next, s=stop displaying, q=quit)', frame)
      key = cv.waitKey(args.wait) & 0xFF
      if key == ord('q'):
        aborted = True
        break
      if key == ord('s'):
        displaying = False
        cv.destroyAllWindows()

  if args.display:
    cv.destroyAllWindows()

  # ---------------------------------------------------------------- report
  total = len(results)
  if total == 0:
    print('\nno images evaluated')
    return

  totals = Counter(r['outcome'] for r in results)
  print('\n' + '=' * 70)
  print(f'SUMMARY{" (aborted early)" if aborted else ""}: {total} images')
  print(f"  correct:        {totals['correct']:>4} ({totals['correct'] / total * 100:.1f}%)")
  print(f"  wrong card:     {totals['wrong']:>4} ({totals['wrong'] / total * 100:.1f}%)")
  print(f"  no match:       {totals['no_match']:>4} ({totals['no_match'] / total * 100:.1f}%)")
  print(f"  no card found:  {totals['no_card_found']:>4} "
        f"({totals['no_card_found'] / total * 100:.1f}%)")

  print_breakdown('Backgrounds (worst first)', by_background, name_fn=str)
  print_breakdown(f'Worst {args.top_n} cards', by_card,
                  name_fn=lambda cid: fmt_card(labels[cid]),
                  top_n=args.top_n, only_failures=True)

  if confusions:
    print('\n=== Most common mix-ups (expected -> detected) ===')
    for (cid, pred), n in confusions.most_common(10):
      print(f'  {n}x  {fmt_card(labels[cid])}  ->  {fmt_card(pred)}')

  failures = [r for r in results if r['outcome'] != 'correct']
  if failures:
    print(f'\n=== All failing images ({len(failures)}) ===')
    for r in failures:
      score = f" score={r['score']:.2f}" if r['score'] is not None else ''
      print(f"  {r['file']}: {r['outcome']}{score}")

  if args.results_csv:
    with open(args.results_csv, 'w', newline='', encoding='utf-8') as f:
      writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
      writer.writeheader()
      writer.writerows(results)
    print(f'\nwrote per-image results to {args.results_csv}')


if __name__ == '__main__':
  main()