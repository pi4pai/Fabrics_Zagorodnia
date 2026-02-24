import json
import tensorflow as tf

from data_loader import load_dataset
from model_builder import build_simple_cnn


def main():
    IMG_SIZE = (128, 128)
    BATCH_SIZE = 32
    EPOCHS = 25

    train_ds, val_ds, class_names = load_dataset(
        data_dir="FabricsDataset",
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        seed=123
    )

    print("Classes:", class_names)

    model = build_simple_cnn(num_classes=len(class_names), img_size=IMG_SIZE, lr=1e-3)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint("model_best.keras", monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.3),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    model.save("fabric_classifier.keras")
    with open("class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    print("✅ Saved: fabric_classifier.keras + class_names.json")


if __name__ == "__main__":
    main()
