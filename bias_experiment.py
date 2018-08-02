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

if __name__ == '__main__':
    print("Bias experiment - run with --diverse_model and --biased_model")
