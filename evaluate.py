import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import load_dataset


def main():
    IMG_SIZE = (128, 128)
    model = tf.keras.models.load_model("fabric_classifier.keras")

    _, val_ds, class_names = load_dataset("FabricsDataset", img_size=IMG_SIZE, batch_size=32)

    y_true, y_pred = [], []
    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=class_names))


if __name__ == "__main__":
    main()
