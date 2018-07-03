"""
SensorChat - Convert Keras Model to TensorFlow.js

Produces model.json + binary weight shards for browser inference.
"""

import os
import argparse
import tensorflowjs as tfjs
from tensorflow.keras.models import load_model

def convert(model_path, output_dir):
    print("Converting {} to TF.js format...".format(model_path))
    os.makedirs(output_dir, exist_ok=True)
    model = load_model(model_path)
    tfjs.converters.save_keras_model(model, output_dir)
    print("Output saved to {}/".format(output_dir))

def main():
    parser = argparse.ArgumentParser(description='Convert to TF.js')
    parser.add_argument('--model', default='model.h5')
    parser.add_argument('--output', default='web/model')
    args = parser.parse_args()
    convert(args.model, args.output)

if __name__ == '__main__':
    main()
