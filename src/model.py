import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

print("Loading MobileNet-U-Net model architecture...")


def upsample_block(x, skip, filters):
    """
    Decoder upsampling block:
    UpSample -> Concatenate skip connection -> Conv -> Conv
    """
    x = layers.Conv2DTranspose(filters, 3, strides=2, padding="same")(x)
    x = layers.Concatenate()([x, skip])

    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)

    return x


def build_unet(input_shape=(224, 224, 3)):
    print("Building MobileNet-U-Net model...")

    # ----- Encoder (Pretrained MobileNetV2) -----
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    # Freeze encoder weights
    for layer in base_model.layers:
        layer.trainable = False

    # Feature layers for skip connections
    layer_names = [
        "block_1_expand_relu",   # 112x112
        "block_3_expand_relu",   # 56x56
        "block_6_expand_relu",   # 28x28
        "block_13_expand_relu",  # 14x14
        "block_16_project",      # 7x7
    ]

    layers_output = [base_model.get_layer(name).output for name in layer_names]

    encoder = models.Model(base_model.input, layers_output)

    inputs = layers.Input(shape=input_shape)

    skips = encoder(inputs)

    s1, s2, s3, s4, bottleneck = skips

    # ----- Decoder -----
    d1 = upsample_block(bottleneck, s4, 512)
    d2 = upsample_block(d1, s3, 256)
    d3 = upsample_block(d2, s2, 128)
    d4 = upsample_block(d3, s1, 64)

    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same")(d4)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)

    outputs = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="MobileNet-U-Net")

    print("MobileNet-U-Net model built successfully.")
    model.summary()

    return model


if __name__ == "__main__":
    print("Testing MobileNet-U-Net model creation...")
    model = build_unet()
    print("Model test complete.")
