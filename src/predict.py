

import tensorflow as tf
import matplotlib.pyplot as plt

from dataset import load_dataset


print("Starting segmentation prediction script...")


# -----------------------------
# Load trained model
# -----------------------------
MODEL_PATH = "models/unet_pet_segmentation.keras"

print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")


# -----------------------------
# Load dataset
# -----------------------------
print("Loading dataset...")

train_dataset, test_dataset = load_dataset()

print("Dataset loaded.")


# -----------------------------
# Prediction helper
# -----------------------------
def create_mask(pred_mask):
    """
    Convert model output to binary mask
    """
    pred_mask = tf.where(pred_mask > 0.5, 1, 0)
    return pred_mask


def display_prediction(image, true_mask, pred_mask):
    """
    Show image, ground truth mask and predicted mask
    """
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.title("Image")
    plt.imshow(image)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("True Mask")
    plt.imshow(true_mask[:, :, 0], cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Predicted Mask")
    plt.imshow(pred_mask[:, :, 0], cmap="gray")
    plt.axis("off")

    plt.show()


# -----------------------------
# Run predictions
# -----------------------------
print("Running predictions on test dataset...")

for image_batch, mask_batch in test_dataset.take(3):

    preds = model.predict(image_batch)

    for i in range(len(image_batch)):

        image = image_batch[i]
        true_mask = mask_batch[i]

        pred_mask = create_mask(preds[i])

        display_prediction(image, true_mask, pred_mask)

print("Prediction visualization complete.")