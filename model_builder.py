import tensorflow as tf
from tensorflow.keras import layers, models


def build_simple_cnn(num_classes=2, img_size=(128, 128), lr=1e-3):
    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))

    # Нормалізація 0..255 -> 0..1
    x = layers.Rescaling(1.0 / 255.0)(inputs)

    # Аугментації (щоб інтернет-фото не ламали модель)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.20)(x)
    x = layers.RandomTranslation(0.10, 0.10)(x)
    x = layers.RandomContrast(0.25)(x)

    # CNN блоки
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="simple_cnn_fabric")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
