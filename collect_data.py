"""
SensorChat - Data Collection Helper
Sorts photos into train/validation splits.
"""

import os
import shutil
import random

CATEGORIES = ['blocked_ramp', 'broken_sidewalk', 'clear_path']
DATA_DIR = './data'

def setup_directories():
    for split in ['train', 'validation']:
        for cat in CATEGORIES:
            path = os.path.join(DATA_DIR, split, cat)
            os.makedirs(path, exist_ok=True)
    print("Directory structure ready.")

def is_image(filename):
    ext = filename.lower().split('.')[-1] if '.' in filename else ''
    return ext in ('jpg', 'jpeg', 'png')

if __name__ == '__main__':
    setup_directories()
