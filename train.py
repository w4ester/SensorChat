"""
SensorChat - Transfer Learning Training Script

Takes a MobileNetV2 model pre-trained on ImageNet and
retrains the last layer to classify community accessibility
barriers: broken sidewalks, blocked ramps, and clear paths.

Transfer learning is the key insight. Instead of training
from scratch (which needs millions of images), we take a
model that already "understands" edges, textures, shapes,
and objects from 1000 ImageNet categories. We freeze all
that knowledge and just teach it our 3 new categories.

~500 labeled images is enough because the model already
knows HOW to see. We just teach it WHAT to look for.

Data layout:
  data/
    train/
      broken_sidewalk/    (~150 images)
      blocked_ramp/       (~150 images)
      clear_path/         (~200 images)
    validation/
      broken_sidewalk/    (~30 images)
      blocked_ramp/       (~30 images)
      clear_path/         (~40 images)

Usage:
    python train.py
    python train.py --epochs 20
    python train.py --data_dir ./data --output model.h5
"""

import os
import argparse

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

IMG_SIZE = 224
BATCH_SIZE = 16
CLASSES = ['blocked_ramp', 'broken_sidewalk', 'clear_path']
NUM_CLASSES = len(CLASSES)

def build_model():
    """Build transfer learning model.

    1. Load MobileNetV2 pre-trained on ImageNet (no top layer)
    2. Add our own classification head
    3. Freeze the base so we only train our new layers
    """
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(NUM_CLASSES, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    for layer in base_model.layers:
        layer.trainable = False

    model.compile(
        optimizer='rmsprop',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def create_generators(data_dir):
    """Set up data generators with augmentation.

    Training data gets augmented (rotated, flipped, shifted)
    to squeeze more learning out of our small dataset.
    Validation data is NOT augmented - we want to test
    on realistic images.
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASSES
    )
    val_gen = val_datagen.flow_from_directory(
        os.path.join(data_dir, 'validation'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASSES
    )
    return train_gen, val_gen

def main():
    parser = argparse.ArgumentParser(description='SensorChat - Train accessibility classifier')
    parser.add_argument('--data_dir', default='./data',
                        help='Path to data directory')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of training epochs')
    parser.add_argument('--output', default='model.h5',
                        help='Output model file')
    args = parser.parse_args()

    model = build_model()
    train_gen, val_gen = create_generators(args.data_dir)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(args.output, monitor="val_accuracy", save_best_only=True, verbose=1)
    ]

    model.fit_generator(
        train_gen,
        steps_per_epoch=train_gen.samples // BATCH_SIZE,
        epochs=args.epochs,
        validation_data=val_gen,
        validation_steps=val_gen.samples // BATCH_SIZE,
        callbacks=callbacks
    )

    model.save(args.output)
    print("Saved to {}".format(args.output))

if __name__ == '__main__':
    main()
