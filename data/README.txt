SensorChat - Training Data Layout
==================================

Organize your photos into this structure:

  data/
    train/
      broken_sidewalk/    (put ~150 photos here)
      blocked_ramp/       (put ~150 photos here)
      clear_path/         (put ~200 photos here)
    validation/
      broken_sidewalk/    (put ~30 photos here)
      blocked_ramp/       (put ~30 photos here)
      clear_path/         (put ~40 photos here)

Tips for collecting good training photos:
  - Use your phone camera
  - Vary the angle, distance, and lighting
  - Include different times of day
  - Get photos from different neighborhoods
  - Include diverse types of damage/obstruction

The train/validation split matters:
  - Training images: the model learns from these
  - Validation images: we TEST on these (model never
    sees them during training). This tells us if the
    model actually learned general patterns or just
    memorized specific photos.

Quick setup:
  python collect_data.py --setup
  python collect_data.py --source ~/my_photos --category broken_sidewalk
  python collect_data.py --stats

Image formats: JPG, JPEG, PNG
Minimum: 50 images per category
Recommended: 150+ images per category

IMPORTANT: Do NOT include images of people's faces or
identifying information. We're photographing infrastructure,
not people.

Minimum: 50 images per category
Recommended: 150+ images per category
