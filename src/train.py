import tensorflow as tf
from tensorflow.keras.optimizers import Adam

from dataset import load_dataset
from model import build_unet
from utils import display_sample


print("Starting U-Net training pipeline...")



# Load dataset

print("Loading dataset...")

train_dataset, test_dataset = load_dataset()

print("Dataset loaded successfully.")
print("Displaying a few training samples...")

display_sample(train_dataset)

print("Dataset preview complete.")



# Build model`

print("Building U-Net model...")

model = build_unet()

print("Model built successfully.")



# Compile model

print("Compiling model...")

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("Model compiled successfully.")



# Train model

EPOCHS = 10

print(f"Starting training for {EPOCHS} epochs...")

history = model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=EPOCHS
)

print("Training complete.")



# Save model

print("Saving trained model...")

model.save("models/unet_pet_segmentation.keras")

print("Model saved successfully.")
