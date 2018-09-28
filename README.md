# SensorChat

Edge AI for community accessibility. Uses a phone camera to identify sidewalk hazards -- broken pavement, blocked wheelchair ramps, and clear paths.

## Categories

- **Broken Sidewalk** - cracks, heaves, holes
- **Blocked Ramp** - objects blocking wheelchair ramps
- **Clear Path** - accessible, no obstructions

## How It Works

Transfer learning with MobileNetV2. We freeze the pre-trained base
and retrain just the classification head on ~500 photos.

## Quick Start

```bash
pip install -r requirements.txt
python collect_data.py --setup
python train.py --epochs 15
python predict.py --image test.jpg
```

## Dependencies

- TensorFlow 1.9
- Pillow
- NumPy


## The Bias Experiment

What happens when the training data only includes photos from
well-maintained neighborhoods?

The model trained on diverse data correctly identifies broken sidewalks.
The model trained only on nice infrastructure calls everything "clear path."

This is the core lesson: training data determines whose problems the
model can see.

## Categories

| Category | What It Looks Like | Why It Matters |
|----------|-------------------|----------------|
| Broken Sidewalk | Cracks, heaves, holes, missing sections | Trip hazard, wheelchair barrier |
| Blocked Ramp | Objects/vehicles blocking curb ramps | Wheelchair users forced into street |
| Clear Path | Smooth, unobstructed, accessible | Baseline "good" condition |

## Project Structure

```
train.py              Train the classifier
predict.py            Classify a single image
convert_to_tfjs.py    Convert .h5 model to TF.js format
collect_data.py       Organize photos into splits
bias_experiment.py    Compare diverse vs biased training data
requirements.txt      Python dependencies
web/
  index.html          Browser-based scanner
  script.js           TF.js inference logic
  model/              Converted model files
data/
  train/              Training images by category
  validation/         Validation images by category
```

## Hardware Notes

- Training runs on CPU (slow but works) or GPU (much faster)
- CUDA 9.0 required for GPU with TF 1.10 -- CUDA 9.1 will NOT work
  (ask me how I know)
- Inference runs on any device with a browser
- Model size after conversion: ~14 MB

## What I Learned

1. Transfer learning is the great equalizer. You don't need Google's data budget.
2. 500 photos beats 50,000 when you have a pre-trained base. Diversity matters more than quantity.
3. Bias is a data problem, not an algorithm problem.
4. Browser deployment removes every barrier. No app store, no install, no signup.
5. CUDA version mismatches will waste an entire weekend.
6. Students find accessibility issues in their own neighborhoods that the city has ignored for years.

## Connections

- **PowerStep** generated the energy. SensorChat uses it (phone battery for scanning).
- **Smart Pillbox** was scheduled care. SensorChat is spatial care.
- **Share-Your-Light** was community visibility. SensorChat is community infrastructure visibility.
