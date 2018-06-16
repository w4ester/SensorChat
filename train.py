"""
SensorChat - Training Script
Transfer learning with MobileNetV2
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
    parser = argparse.ArgumentParser(description='Train SensorChat')
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--output', default='model.h5')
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
