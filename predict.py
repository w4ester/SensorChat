"""
SensorChat - Predict
Classify a photo of infrastructure.
"""

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

IMG_SIZE = 224
CLASSES = ['blocked_ramp', 'broken_sidewalk', 'clear_path']

def preprocess(image_path):
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = img_to_array(img)
    arr = arr / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict(model_path, image_path):
    model = load_model(model_path)
    img = preprocess(image_path)
    predictions = model.predict(img)[0]

    for cls, conf in zip(CLASSES, predictions):
        print("{}: {:.1%}".format(cls, conf))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--model', default='model.h5')
    args = parser.parse_args()
    predict(args.model, args.image)
