

import matplotlib.pyplot as plt
import tensorflow as tf


def display_sample(dataset, num_samples=3):
    """
    Visualize image and segmentation mask pairs from the dataset.
    """

    for images, masks in dataset.take(1):
        for i in range(num_samples):
            image = images[i]
            mask = masks[i]

            plt.figure(figsize=(8, 4))

            # Original Image
            plt.subplot(1, 2, 1)
            plt.title("Input Image")
            plt.imshow(image)
            plt.axis("off")

            # Segmentation Mask
            plt.subplot(1, 2, 2)
            plt.title("Segmentation Mask")
            plt.imshow(tf.squeeze(mask), cmap="gray")
            plt.axis("off")

            plt.show()