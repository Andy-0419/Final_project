import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model

def load_smile_model(model_path="models/smile_model.h5"):
    return load_model(model_path)

def predict_smile(model, img_path):
    img = load_img(img_path, target_size=(224, 224))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prob = model.predict(img)[0][0]

    return float(prob)