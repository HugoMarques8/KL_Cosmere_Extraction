import glob
import os
import json
import kagglehub
import pandas as pd

data_dir = "./dataset"

# Only download if the folder doesn't exist or is empty
if not os.path.exists(data_dir) or not os.listdir(data_dir):
    print("Dataset folder is empty. Downloading...")
    kagglehub.dataset_download("darkacesss/cosmere-brandon-sanderson", output_dir=data_dir)
else:
    print("Dataset already exists locally. Skipping download.")