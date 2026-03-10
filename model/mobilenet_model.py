"""
NeuroLock AI v2 — MobileNetV2 Transfer Learning Model
Expected accuracy: 68-72% on FER2013 (vs 57% Mini-Xception)
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, GlobalAveragePooling2D,
    BatchNormalization, Lambda
)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.regularizers import l2
from model.architecture import EMOTION_LABELS, NUM_CLASSES


def build_mobilenet_v2(num_classes: int = NUM_CLASSES) -> Model:
    """
    MobileNetV2 fine-tuned for FER.
    Input: 96x96 grayscale (converted to 3-ch internally)
    Why 96x96: MobileNetV2 min input is 96x96
    """
    inputs = Input(shape=(96, 96, 1), name='input')

    # Grayscale → RGB (repeat channel 3x)
    x = Lambda(lambda t: tf.repeat(t, 3, axis=-1), name='gray_to_rgb')(inputs)

    # MobileNetV2 backbone (pretrained ImageNet, frozen initially)
    base = MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights='imagenet',
        alpha=0.35          # Lightweight version
    )
    base.trainable = False  # Freeze base initially

    x = base(x, training=False)
    x = GlobalAveragePooling2D(name='gap')(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)

    model = Model(inputs, outputs, name='NeuroLock_MobileNetV2')
    return model, base


def unfreeze_top_layers(base_model: Model, num_layers: int = 30):
    """Unfreeze top N layers of base for fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
    print(f"  Unfroze top {num_layers} layers of MobileNetV2")


INPUT_SHAPE_MOBILENET = (96, 96, 1)
