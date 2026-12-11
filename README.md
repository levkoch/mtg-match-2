# CSE 422 Final Project
Lev Kochergin, adapted from the [first iteration](https://github.com/levkoch/mtg-match) of MTG Match, co-created with Riyosha Sharma.

This project expands on prior work on Magic: The Gathering card detection and matching from photographs by exploring altnerate ways to match between detected cards and a database of potential candidate labels. Detecting cards poses a unique technical challenge due to the high number of possible labels, yet each card exhibits low variance between prints. By implementing more robust detection and matching algorithms, we are able to create a usable process that can run at 100ms per iteration with 40MB of memory usage by leveraging PCA compression.

## Contents
* `data/backgrounds/` contains the test backgrounds used to create synthetic samples.
* `data/card_images/` contains the set of card images. This is purpousefully empty in the repo, or else it would contain 56GB of data.
* `data/eval_images/` contains the real world samples used to assess card matching. This set had 600 images, but only the first 60 are shown for compactness.
* `data/feature_cache/` holds the intermediary representations of the card database. Only the LAB color embeddings which were used in the final iteration are shared here.
* `data/card_database.json` is the manifest of all cards in the database.
* `data/matches_results_*.csv` are the results of matching evaluation for real and synthetic data.
* `data/real_world_labels.csv` is the labels of the real-world image set.
* `writing/` contains the written material and images, for the entire writeup.
* `build_database.py` downloads the full image dataset from Scryfall.
* `demo_video.py` runs the prototype pipeline in action.
* `detect*.py` detect a card region from an image.
* `eval_detection.py` assesses how well synthetic images were detected.
* `evaluate_real_world.py` assesses how well detection + matching operate on real-world images.
* `explore_matching.py` evaluates and compares different matching approaches.
* `match*.py` are the matchers that predict a card label given an image.
* `matching_graphs.py` creates the graphs for efficacy per representation byte size from matching exploration.

## Demo
The video matching demo can be run without downloading any additional content. The precomputed LAB color embeddings for the entire 80,000 card dataset are stored in `data/feature_cache/lab_full_*.npy`. This demo may not show the image of the card that it matched to, because those would need to be taken from `data/card_images/`.
```bash
python demo_video.py
```

The analysis and findings can be found in `writing/mtg_match_422.pdf`.