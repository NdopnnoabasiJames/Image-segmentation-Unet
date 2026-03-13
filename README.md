

# Image Segmentation with U-Net (MobileNetV2 Encoder)

This project builds a semantic image segmentation model that identifies the exact pixels that belong to a pet in an image.

Instead of using bounding boxes, the model predicts a mask where each pixel is classified as either **pet** or **background**.

The model is built using **U-Net with a pretrained MobileNetV2 encoder** and trained on the **Oxford-IIIT Pet Dataset**.

---

## Project Goal

The goal of this project was to understand how modern segmentation systems work in practice by building a full pipeline:

- Dataset loading and preprocessing
- Mask generation
- Encoder–decoder segmentation architecture
- Transfer learning with a pretrained backbone
- Model training
- Prediction and visualization

---

## Dataset

Oxford-IIIT Pet Dataset

The dataset contains images of cats and dogs along with segmentation masks that label:

- Pet
- Background
- Border

For this project the task was simplified into **binary segmentation**:

```
Pet
Background
```

---

## Model Architecture

The model uses a **U-Net architecture** with a **MobileNetV2 encoder**.

Pipeline:

```
Input Image (224x224)
        ↓
MobileNetV2 Encoder (pretrained on ImageNet)
        ↓
Feature Maps
        ↓
U-Net Decoder (upsampling + skip connections)
        ↓
Segmentation Mask
```

Using a pretrained encoder allows the model to start with strong visual features such as edges, textures, and object shapes.

---

## Training

Training settings:

```
Image size: 224 x 224
Batch size: 32
Epochs: 10
Optimizer: Adam
Loss: Binary Crossentropy
```

The MobileNet encoder was frozen and only the decoder layers were trained.

Final validation accuracy reached around **95%**.

Note: Pixel accuracy is not the best metric for segmentation because most pixels belong to the background. Visual inspection of predicted masks is also important.

---

## Example Predictions

The model predicts a segmentation mask that highlights the pet in the image.

Example output:

```
Original Image → Predicted Mask
```

The predictions show that the model successfully identifies the pet region and separates it from the background.

---

## Project Structure

```
Image-segmentation-Unet
│
├── data/
├── models/
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Key Takeaways

This project demonstrates several important ideas in computer vision:

- Semantic segmentation predicts labels for every pixel in an image
- U-Net is a common architecture for segmentation tasks
- Pretrained encoders significantly improve performance
- Visual evaluation is important in segmentation problems

---

## Future Improvements

Possible improvements include:

- Using Dice loss or IoU metrics
- Fine-tuning the MobileNet encoder
- Training at higher image resolution
- Adding data augmentation