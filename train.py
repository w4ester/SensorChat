"""
SensorChat - Training Script
Transfer learning with MobileNetV2
"""

import os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

IMG_SIZE = 224

def build_model():
    """Build transfer learning model."""
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    predictions = Dense(3, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    for layer in base_model.layers:
        layer.trainable = False

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

if __name__ == '__main__':
    model = build_model()
    print("Model built")
    print("Trainable params:", sum(p.numpy().size for p in model.trainable_weights))


CLASSES = ['blocked_ramp', 'broken_sidewalk', 'clear_path']
BATCH_SIZE = 16

def create_generators(data_dir):
    """Set up training data pipeline."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(rescale=1.0/255)
    val_datagen = ImageDataGenerator(rescale=1.0/255)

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


import argparse

def main():
    parser = argparse.ArgumentParser(description='Train SensorChat classifier')
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()

    model = build_model()
    train_gen, val_gen = create_generators(args.data_dir)

    model.fit_generator(
        train_gen,
        steps_per_epoch=train_gen.samples // BATCH_SIZE,
        epochs=args.epochs,
        validation_data=val_gen,
        validation_steps=val_gen.samples // BATCH_SIZE,
    )

    model.save('model.h5')
    print("Model saved to model.h5")

if __name__ == '__main__':
    main()
