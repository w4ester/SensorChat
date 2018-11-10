"""
SensorChat - Convert Keras Model to TensorFlow.js

Takes the trained .h5 model and produces:
  - model.json (architecture + weight manifest)
  - group1-shard1of1.bin (binary weights)

These files go into web/model/ for browser-based inference.

The key idea: the SAME model that runs in Python can run
in a browser. No server needed. The user's phone does all
the computation locally. Privacy by default.

Usage:
    python convert_to_tfjs.py
    python convert_to_tfjs.py --model model.h5 --output web/model
"""

import os
import argparse
import tensorflowjs as tfjs
from tensorflow.keras.models import load_model


def convert(model_path, output_dir):
    """Convert Keras .h5 to TensorFlow.js format."""
    print()
    print("=" * 50)
    print("  SensorChat - Model Conversion")
    print("=" * 50)
    print()
    print("  Input:  {}".format(model_path))
    print("  Output: {}/".format(output_dir))
    print()

    # Make output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load the trained Keras model
    print("  Loading Keras model...")
    model = load_model(model_path)

    # Print model summary
    total_params = model.count_params()
    print("  Parameters: {:,}".format(total_params))
    print()

    # Convert to TF.js
    print("  Converting to TensorFlow.js format...")
    tfjs.converters.save_keras_model(model, output_dir)

    # List output files
    print()
    print("  Output files:")
    total_size = 0
    for fname in sorted(os.listdir(output_dir)):
        fpath = os.path.join(output_dir, fname)
        size = os.path.getsize(fpath)
        total_size += size
        print("    {} ({:.1f} KB)".format(fname, size / 1024.0))

    print()
    print("  Total size: {:.1f} MB".format(total_size / (1024.0 * 1024.0)))
    print()
    print("  Next steps:")
    print("  1. Copy web/model/ to your web server")
    print("  2. Open web/index.html in a browser")
    print("  3. Or: python -m http.server 8000")
    print("     Then visit http://localhost:8000/web/")
    print()
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description='Convert Keras model to TensorFlow.js')
    parser.add_argument('--model', default='model.h5',
                        help='Path to Keras .h5 model')
    parser.add_argument('--output', default='web/model',
                        help='Output directory for TF.js files')

    args = parser.parse_args()

    if not os.path.exists(args.model):
        print("Error: Model file '{}' not found.".format(args.model))
        print("Train a model first: python train.py")
        return

    convert(args.model, args.output)



if __name__ == '__main__':
    main()
