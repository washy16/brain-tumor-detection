import tensorflow as tf
import cv2
import numpy as np

# Charger le modèle entraîné
model = tf.keras.models.load_model("model/cnn_model.h5")

# Charger et préparer l'image de test
img = cv2.imread("test.jpg")
img = cv2.resize(img, (224, 224))
img = img / 255.0
img = img.reshape(1, 224, 224, 3)

# Prédiction
pred = model.predict(img)
if pred[0][0] > 0.5:
    print("🧠 Tumeur détectée")
else:
    print("✅ Pas de tumeur")
