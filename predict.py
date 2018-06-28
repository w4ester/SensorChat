"""
SensorChat - Predict Script

Loads a trained model and classifies an image.

Usage:
    python predict.py --image photo.jpg
    python predict.py --image photo.jpg --model model.h5
    python predict.py --image photo.jpg --top 3
"""

import argparse
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array


IMG_SIZE = 224
CLASSES = ['blocked_ramp', 'broken_sidewalk', 'clear_path']

# What each class means for the community
DESCRIPTIONS = {
    'blocked_ramp': 'Wheelchair ramp is blocked or obstructed',
    'broken_sidewalk': 'Sidewalk has cracks, holes, or damage',
    'clear_path': 'Path is clear and accessible',
}


def preprocess(image_path):
    """Load and prepare an image for prediction.

    MobileNetV2 expects 224x224 RGB images with pixels
    scaled to [0, 1]. Same preprocessing as training.
    """
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = img_to_array(img)
    arr = arr / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict(model_path, image_path, top_n=3):
    """Run prediction and print results."""
    print()
    print("Loading model: {}".format(model_path))
    model = load_model(model_path)

    print("Processing: {}".format(image_path))
    img = preprocess(image_path)

    predictions = model.predict(img)[0]

    # Sort by confidence
    ranked = sorted(
        zip(CLASSES, predictions),
        key=lambda x: x[1],
        reverse=True
    )

    print()
    print("=" * 45)
    print("  SensorChat - Prediction")
    print("=" * 45)
    print()
    print("  Image: {}".format(image_path))
    print()

    for i, (cls, conf) in enumerate(ranked[:top_n]):
        bar_len = int(conf * 30)
        bar = "#" * bar_len + "." * (30 - bar_len)
        marker = " <-- BEST" if i == 0 else ""
        print("  {:20s} [{:s}] {:.1%}{}".format(
            cls, bar, conf, marker
        ))

    best_class = ranked[0][0]
    best_conf = ranked[0][1]

    print()
    print("  Result: {}".format(DESCRIPTIONS.get(best_class, best_class)))
    print("  Confidence: {:.1%}".format(best_conf))

    if best_conf < 0.6:
        print()
        print("  WARNING: Low confidence. The model is not sure.")
        print("  This image might not match any trained category.")

    print()
    print("=" * 45)

    return best_class, best_conf


def main():
    parser = argparse.ArgumentParser(
        description='SensorChat - Classify accessibility barriers')
    parser.add_argument('--image', required=True,
                        help='Path to image file')
    parser.add_argument('--model', default='model.h5',
                        help='Path to trained model')
    parser.add_argument('--top', type=int, default=3,
                        help='Path to trained model')
    parser.add_argument('--top', type=int, default=3,
                        help='Show top N predictions')

    args = parser.parse_args()
    predict(args.model, args.image, args.top)


if __name__ == '__main__':
    main()
