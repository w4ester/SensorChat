"""
SensorChat - Data Collection Helper

Organizes photos into the directory structure needed
for training. Students take photos with their phones,
transfer them to a laptop, and this script sorts them
into training/validation splits.

The 80/20 split means roughly:
  - 80% of images go to train/ (the model learns from these)
  - 20% go to validation/ (we test accuracy on these)

The model never sees validation images during training,
so validation accuracy tells us how well it generalizes
to new photos it has never encountered.

Usage:
    python collect_data.py --source ~/photos --category broken_sidewalk
    python collect_data.py --source ~/photos --category blocked_ramp --split 0.8
    python collect_data.py --stats
"""

import os
import shutil
import random
import argparse


CATEGORIES = ['blocked_ramp', 'broken_sidewalk', 'clear_path']
DATA_DIR = './data'
DEFAULT_SPLIT = 0.8  # 80% train, 20% validation


def setup_directories():
    """Create the data directory structure."""
    for split in ['train', 'validation']:
        for cat in CATEGORIES:
            path = os.path.join(DATA_DIR, split, cat)
            os.makedirs(path, exist_ok=True)
    print("Directory structure ready.")


def is_image(filename):
    """Check if a file looks like an image."""
    ext = filename.lower().split('.')[-1] if '.' in filename else ''
    return ext in ('jpg', 'jpeg', 'png', 'bmp', 'tiff')


def collect(source_dir, category, split_ratio):
    """Copy images from source into train/validation splits."""
    if category not in CATEGORIES:
        print("Error: Unknown category '{}'".format(category))
        print("Valid categories: {}".format(', '.join(CATEGORIES)))
        return

    if not os.path.isdir(source_dir):
        print("Error: Source directory '{}' not found.".format(source_dir))
        return

    setup_directories()

    # Find all images
    images = [f for f in os.listdir(source_dir) if is_image(f)]
    if not images:
        print("No images found in {}".format(source_dir))
        return

    # Shuffle for random split
    random.shuffle(images)

    split_idx = int(len(images) * split_ratio)
    train_images = images[:split_idx]
    val_images = images[split_idx:]

    # Copy to train
    train_dir = os.path.join(DATA_DIR, 'train', category)
    for img in train_images:
        src = os.path.join(source_dir, img)
        dst = os.path.join(train_dir, img)
        shutil.copy2(src, dst)

    # Copy to validation
    val_dir = os.path.join(DATA_DIR, 'validation', category)
    for img in val_images:
        src = os.path.join(source_dir, img)
        dst = os.path.join(val_dir, img)
        shutil.copy2(src, dst)

    print()
    print("Category: {}".format(category))
    print("  Total images: {}".format(len(images)))
    print("  Training:     {} (copied to {})".format(len(train_images), train_dir))
    print("  Validation:   {} (copied to {})".format(len(val_images), val_dir))


def print_stats():
    """Print current dataset statistics."""
    print()
    print("=" * 50)
    print("  Dataset Statistics")
    print("=" * 50)
    print()

    total = 0
    for split in ['train', 'validation']:
        print("  {}:".format(split.upper()))
        for cat in CATEGORIES:
            path = os.path.join(DATA_DIR, split, cat)
            if os.path.isdir(path):
                count = len([f for f in os.listdir(path) if is_image(f)])
            else:
                count = 0
            total += count
            print("    {:20s} {:4d} images".format(cat, count))
        print()

    print("  Total: {} images".format(total))
    print()

    if total < 100:
        print("  TIP: Aim for 100+ images per category.")
        print("  More diverse photos = better model.")
    elif total < 300:
        print("  TIP: Good start! More images will help,")
        print("  especially varied angles and lighting.")
    else:
        print("  Looking good! Ready to train.")
        print("  Run: python train.py")

    print()
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description='SensorChat - Organize training data')
    parser.add_argument('--source',
                        help='Directory containing images to import')
    parser.add_argument('--category',
                        help='Category: {}'.format(', '.join(CATEGORIES)))
    parser.add_argument('--split', type=float, default=DEFAULT_SPLIT,
                        help='Train/validation split ratio (default: 0.8)')
    parser.add_argument('--stats', action='store_true',
                        help='Print dataset statistics')
    parser.add_argument('--setup', action='store_true',
                        help='Create directory structure only')

    args = parser.parse_args()

    if args.stats:
        print_stats()
    elif args.setup:
        setup_directories()
    elif args.source and args.category:
        collect(args.source, args.category, args.split)
    else:
        parser.print_help()
        print()
        print("Quick start:")
        print("  1. python collect_data.py --setup")
        print("  2. python collect_data.py --source ~/sidewalk_photos --category broken_sidewalk")
        print("  3. python collect_data.py --stats")


if __name__ == '__main__':
    main()
