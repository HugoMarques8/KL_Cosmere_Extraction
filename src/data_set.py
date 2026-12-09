"""Download the Kaggle Cosmere dataset (darkacesss/cosmere-brandon-sanderson).

Usage:
    python src/data_set.py      (run from the project root)

Input:  none (needs Kaggle access through kagglehub).
Output: the dataset files in ./dataset/ (the CSV files that
        src/lift_to_rdf.py reads are in ./dataset/csv/).
Notes:  does nothing if ./dataset/ already has files, so it is safe to re-run
        and never overwrites a local copy. The path is relative, so run it from
        the project root.
"""
import os
import kagglehub

# Where the dataset is stored (relative to the folder the script is run from).
data_dir = "./dataset"

# Only download if the folder doesn't exist or is empty
if not os.path.exists(data_dir) or not os.listdir(data_dir):
    print("Dataset folder is empty. Downloading...")
    kagglehub.dataset_download("darkacesss/cosmere-brandon-sanderson", output_dir=data_dir)
else:
    print("Dataset already exists locally. Skipping download.")