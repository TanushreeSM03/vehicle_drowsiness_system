
from pathlib import Path
import math
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE = Path(__file__).resolve().parent

DATASET = BASE / "datasets" / "Driver Drowsiness Dataset (DDD)"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "drowsiness_model.keras"

SIZE = (64, 64)
BATCH = 32
EPOCHS = 5
CLASSES = ["Drowsy", "Non Drowsy"]

tf.keras.utils.set_random_seed(42)

if not DATASET.exists():
    raise FileNotFoundError("Dataset folder not found!")

train_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    horizontal_flip=True
)

val_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

train_data = train_gen.flow_from_directory(
    str(DATASET),
    classes=CLASSES,
    target_size=SIZE,
    batch_size=BATCH,
    class_mode="binary",
    subset="training",
    shuffle=True,
    seed=42
)

val_data = val_gen.flow_from_directory(
    str(DATASET),
    classes=CLASSES,
    target_size=SIZE,
    batch_size=BATCH,
    class_mode="binary",
    subset="validation",
    shuffle=False,
    seed=42
)

if train_data.samples == 0 or val_data.samples == 0:
    raise ValueError("Dataset is empty!")

train_steps = min(math.ceil(6000 / BATCH), len(train_data))
val_steps = min(math.ceil(1500 / BATCH), len(val_data))

print("Class mapping:", train_data.class_indices)
print("Training steps:", train_steps)
print("Validation steps:", val_steps)

model = models.Sequential([
    layers.Input(shape=(64, 64, 3)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    steps_per_epoch=train_steps,
    validation_steps=val_steps,
    callbacks=[early_stop]
)

model.save(str(MODEL_PATH))

print("\nTraining completed!")
print("Best validation accuracy:",
      round(max(history.history["val_accuracy"]) * 100, 2), "%")
print("Model saved:", MODEL_PATH)
