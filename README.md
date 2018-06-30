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
