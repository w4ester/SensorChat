# SensorChat

Edge AI for community accessibility. Uses a phone camera to identify sidewalk hazards -- broken pavement, blocked wheelchair ramps, and clear paths -- then runs the classification model entirely in the browser. No server. No uploads. Just point and scan.

## Why This Exists

My 2018 goal was to move beyond text-based projects and work with real sensor data (cameras). Community accessibility was the obvious application: every neighborhood has sidewalk problems, but some neighborhoods get them fixed and others don't.

The technical question: can a phone identify accessibility barriers well enough to be useful? The answer: with transfer learning and ~500 photos, surprisingly yes.

The harder question: whose sidewalks does the model learn from? That became the bias experiment.

## How It Works

### Transfer Learning

Training an image classifier from scratch needs millions of photos. Transfer learning shortcuts this by starting with MobileNetV2, a model pre-trained on 1000 ImageNet categories. It already "sees" edges, textures, shapes, and objects.

We freeze all that knowledge and retrain only the final classification layer on our 3 categories:
- **Broken Sidewalk** - cracks, heaves, holes, missing sections
- **Blocked Ramp** - objects, vehicles, or debris blocking wheelchair ramps
- **Clear Path** - accessible, no obstructions

~500 labeled photos is enough because the model already knows HOW to see. We just teach it WHAT to look for.

### Browser Deployment

The trained model converts from Keras (.h5) to TensorFlow.js (model.json + weight shards). The web page loads TF.js from a CDN, downloads the model files, and runs inference in the browser using WebGL.

No server-side processing. The user's phone does all the computation. Once the model files are cached, it even works offline.

### The Bias Experiment

What happens when the training data only includes photos from well-maintained neighborhoods?

The model trained on diverse data correctly identifies broken sidewalks. The model trained only on nice infrastructure calls everything "clear path" -- it has never seen what broken looks like.

This is the core lesson: training data determines whose problems the model can see. If you only photograph well-maintained neighborhoods, the model literally cannot recognize problems in underserved communities. The algorithm is not biased. The data is.

## Project Structure

```
train.py              Train the classifier (MobileNetV2 transfer learning)
predict.py            Classify a single image
convert_to_tfjs.py    Convert .h5 model to TF.js format
collect_data.py       Organize photos into train/validation splits
bias_experiment.py    Compare diverse vs biased training data
requirements.txt      Python dependencies (TF 1.10, TF.js 0.6.7)
web/
  index.html          Browser-based scanner (GitHub Pages ready)
  script.js           TF.js inference logic
  model/              Converted model files (after conversion)
data/
  train/              Training images by category
  validation/         Validation images by category
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Organize your photos
python collect_data.py --setup
python collect_data.py --source ~/sidewalk_photos --category broken_sidewalk
python collect_data.py --stats

# Train
python train.py --epochs 15

# Test on a photo
python predict.py --image test_photo.jpg

# Convert for browser
python convert_to_tfjs.py

# Serve locally
cd web && python -m http.server 8000
```

## Hardware Notes

- Training runs on CPU (slow but works) or GPU (much faster)
- CUDA 9.0 required for GPU with TF 1.10 -- CUDA 9.1 will NOT work
  (ask me how I know)
- Inference runs on any device with a browser (phone, laptop, etc.)
- Model size after conversion: ~14 MB (MobileNetV2 is designed for mobile) (MobileNetV2 is designed for mobile)

## Categories

| Category | What It Looks Like | Why It Matters |
|----------|-------------------|----------------|
| Broken Sidewalk | Cracks, heaves, holes, missing sections | Trip hazard, wheelchair barrier |
| Blocked Ramp | Objects/vehicles blocking curb ramps | Wheelchair users forced into street |
| Clear Path | Smooth, unobstructed, accessible | Baseline "good" condition |

## What I Learned

1. Transfer learning is the great equalizer. You don't need Google's data budget to build a useful classifier.
2. 500 photos beats 50,000 photos when you have a pre-trained base. Quality and diversity matter more than quantity.
3. Bias is a data problem, not an algorithm problem. The model is only as fair as what you feed it.
4. Browser deployment removes every barrier. No app store, no install, no signup. Just a URL.
5. CUDA version mismatches will waste an entire weekend. Pin your driver versions.
6. Students find accessibility issues in their own neighborhoods that the city has ignored for years. The scanner gives them evidence.
7. The "energy shop" from PowerStep connects here: scanning sidewalks requires phone battery, and now students know exactly how much energy that costs.

## Dependencies

- Python 3.6+
- TensorFlow 1.10.0
- TensorFlow.js converter 0.6.7
- Pillow 5.2.0
- NumPy 1.14.5

## Connections

- **PowerStep** generated the energy. SensorChat uses it (phone battery for scanning).
- **Smart Pillbox** was scheduled care. SensorChat is spatial care -- mapping the physical environment.
- **Share-Your-Light** was community visibility. SensorChat is community infrastructure visibility.
