"""Download the Kaggle Cosmere dataset (darkacesss/cosmere-brandon-sanderson).

Usage
-----
    python src/data_set.py      # run from the project root

This is step 1 of the pipeline: it fetches the raw CSV files that
src/lift_to_rdf.py turns into the knowledge graph.

Input
    None. Needs Kaggle access through ``kagglehub`` (a Kaggle account or API
    token configured the way kagglehub expects).
Output
    The dataset files in ./dataset/. The CSV files that lift_to_rdf.py reads
    are in ./dataset/csv/ (characters, planets, books, quotes, ...).

Notes
-----
- Safe to re-run: it does nothing if ./dataset/ already has files, so it never
  overwrites a local copy (and never silently swaps in a newer Kaggle version).
- The path is relative to the current folder, so it must be run from the
  project root, otherwise a second ./dataset/ is created somewhere else.
- There are no functions: the whole script is the few lines below.
"""
import os
import kagglehub

# Where the dataset is stored (relative to the folder the script is run from).
data_dir = "./dataset"

# Only download if the folder doesn't exist or is empty. os.listdir() is only
# evaluated when the folder exists, thanks to the short-circuiting "or".
if not os.path.exists(data_dir) or not os.listdir(data_dir):
    print("Dataset folder is empty. Downloading...")
    kagglehub.dataset_download("darkacesss/cosmere-brandon-sanderson", output_dir=data_dir)
else:
    print("Dataset already exists locally. Skipping download.")
