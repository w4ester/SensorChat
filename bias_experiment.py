"""
SensorChat - Algorithmic Bias Experiment

What happens when training data only represents
well-maintained infrastructure?
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

IMG_SIZE = 224
CLASSES = ['blocked_ramp', 'broken_sidewalk', 'clear_path']

def preprocess(image_path):
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def classify_directory(model, test_dir):
    results = {}
    for fname in sorted(os.listdir(test_dir)):
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        path = os.path.join(test_dir, fname)
        preds = model.predict(preprocess(path), verbose=0)[0]
        best_idx = np.argmax(preds)
        results[fname] = (CLASSES[best_idx], float(preds[best_idx]))
    return results

def compare_models(diverse_path, biased_path, test_dir):
    print()
    print("=" * 60)
    print("  ALGORITHMIC BIAS EXPERIMENT")
    print("=" * 60)
    print()

    print("  Loading diverse model: {}".format(diverse_path))
    diverse_model = load_model(diverse_path)

    print("  Loading biased model:  {}".format(biased_path))
    biased_model = load_model(biased_path)

    diverse_results = classify_directory(diverse_model, test_dir)
    biased_results = classify_directory(biased_model, test_dir)

    print()
    print("  {:30s} {:20s} {:20s}".format("IMAGE", "DIVERSE MODEL", "BIASED MODEL"))
    print("  " + "-" * 70)

    agreements = 0
    disagreements = 0

    for fname in diverse_results:
        d_class, d_conf = diverse_results[fname]
        b_class, b_conf = biased_results.get(fname, ('???', 0.0))
        match = "  " if d_class == b_class else "!!"
        print("  {:30s} {:15s} {:4.0%}  {:15s} {:4.0%}  {}".format(
            fname[:30], d_class, d_conf, b_class, b_conf, match
        ))
        if d_class == b_class:
            agreements += 1
        else:
            disagreements += 1

    total = agreements + disagreements
    print()
    print("  Agreement:    {}/{}".format(agreements, total))
    print("  Disagreement: {}/{}".format(disagreements, total))
    # Count false clears
    false_clear = 0
    for fname in biased_results:
        b_class, _ = biased_results[fname]
        d_class, _ = diverse_results[fname]
        if b_class == 'clear_path' and d_class != 'clear_path':
            false_clear += 1

    if false_clear > 0:
        print()
        print("  FINDING: The biased model called {} images 'clear_path'".format(false_clear))
        print("  that the diverse model identified as problems.")
        print()
        print("  This is the danger: an AI trained only on nice")
        print("  neighborhoods learns to see everything as fine.")
        print("  Communities with real problems become invisible.")

    print()
    print("  LESSON:")
    print("  Training data is not neutral. Who collects the data,")
    print("  where they collect it, and what they choose to include")
    print("  determines whose problems the AI can see.")
    print()
    print("=" * 60)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Bias Experiment")
    parser.add_argument("--diverse_model", required=True)
    parser.add_argument("--biased_model", required=True)
    parser.add_argument("--test_dir", required=True)
    args = parser.parse_args()
    compare_models(args.diverse_model, args.biased_model, args.test_dir)
