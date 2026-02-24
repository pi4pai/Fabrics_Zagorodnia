# predict.py
import json
import numpy as np
import tensorflow as tf

IMG_SIZE = (128, 128)

model = tf.keras.models.load_model("fabric_classifier_best.keras")
class_names = json.load(open("class_names.json", "r", encoding="utf-8"))

def predict_image(path: str):
    img = tf.keras.utils.load_img(path, target_size=IMG_SIZE)
    x = tf.keras.utils.img_to_array(img)  # без /255

    x = np.expand_dims(x, axis=0)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs.tolist()

if __name__ == "__main__":
    label, conf, probs = predict_image("test.jpg")
    print(label, conf)
