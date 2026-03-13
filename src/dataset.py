import tensorflow as tf
import tensorflow_datasets as tfds
from pathlib import Path

# Image size
IMG_SIZE = 224
BATCH_SIZE = 32
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "tfds"


def normalize(input_image, input_mask):
    input_image = tf.cast(input_image, tf.float32) / 255.0

    # Convert mask values to integers
    input_mask = tf.cast(input_mask, tf.int32)

    # Oxford Pets masks contain:
    # 1 = pet
    # 2 = pet border
    # 3 = background
    # We convert this to binary segmentation:
    # pet = 1, everything else = 0
    input_mask = tf.where(input_mask == 1, 1, 0)

    # Convert back to float32 for training
    input_mask = tf.cast(input_mask, tf.float32)

    return input_image, input_mask


def load_image(datapoint):
    input_image = tf.image.resize(datapoint["image"], (IMG_SIZE, IMG_SIZE))
    input_mask = tf.image.resize(datapoint["segmentation_mask"], (IMG_SIZE, IMG_SIZE))

    input_image, input_mask = normalize(input_image, input_mask)

    return input_image, input_mask


def load_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset, info = tfds.load(
        "oxford_iiit_pet:4.*.*",
        with_info=True,
        data_dir=str(DATA_DIR)
    )

    train_dataset = dataset["train"].map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_dataset = dataset["test"].map(load_image)

    train_dataset = train_dataset.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_dataset = test_dataset.batch(BATCH_SIZE)

    return train_dataset, test_dataset


if __name__ == "__main__":
    train_dataset, test_dataset = load_dataset()
    print("Train dataset:", train_dataset)
    print("Test dataset:", test_dataset)
