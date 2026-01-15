import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Paramètres ---
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

# --- Vérifie que le dataset existe ---
if not os.path.exists("dataset"):
    raise Exception("Dataset introuvable ! Place-le dans ./dataset/")

# --- Prétraitement des images ---
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    "dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_data = datagen.flow_from_directory(
    "dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# --- Création du modèle CNN ---
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# --- Entraînement ---
model.fit(train_data, validation_data=val_data, epochs=EPOCHS)

# --- Sauvegarde du modèle ---
os.makedirs("model", exist_ok=True)
model.save("model/cnn_model.h5")
print("✅ Modèle entraîné et sauvegardé dans model/cnn_model.h5")
