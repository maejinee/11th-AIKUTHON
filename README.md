<h1 align="center">11th AIKUTHON</h1>

<p align="center">
  <b>Data Augmentation</b> · <b>Label Imbalance</b> · <b>CV models</b> · <b>Attention Rollout</b>
</p>

---

## Overview

| Item | Details |
| --- | --- |
| Team | 조수빈 (Subin Jo), 엄혜진 (Hyejin Eom) |
| Competition | 11th AIKUTHON (AIKU, Korea University deep learning club) |
| Key approach | Data augmentation, label imbalance, CV models, attention rollout |
| Models | ViT, Swin Transformer, EfficientNet-B0 |
| Techniques | Albumentations, label smoothing, WeightedRandomSampler, cosine annealing, ensemble, Optuna, TTA |
| Final leaderboard | AUC 0.89, 2nd place |

## Contents

1. [Background](#1-background)
2. [Data Preprocessing](#2-data-preprocessing)
3. [Models](#3-models)
4. [Results](#4-results)
5. [Conclusion](#5-conclusion)

---

## 1. Background

### Task

> The dataset contains about 1,450 food photos taken by members of the club's technical team. Participants train a binary classifier that tells which device (iPhone or Galaxy) took each photo.

| Item | Details |
| --- | --- |
| Binary classification model | Design a model that takes an image and assigns one of two labels |
|  | Build the best model using computer vision, deep learning and signal processing techniques |
| Label imbalance | The number of images per label in the training set may differ |
|  | The model must be evaluated so that it does not lean toward one label |
| Random resized crop | Random resized cropping was applied to the images, so the model must handle scale changes (scale invariance) |

### Initial plan

- Focus on preprocessing.
- Try a range of CV models.

---

## 2. Data Preprocessing

| Category | What we applied |
| --- | --- |
| Digital post-processing | Horizontal, Vertical, ShiftScaleRotate, ImageCompression, GaussNoise, Sharpen |
| Geometric variations | RandomResizedCrop, RandomCrop |
| Label imbalance | WeightedRandomSampler |
| Label smoothing | Soften 0 and 1 to 0.1 and 0.9 |
| Normalization | ImageNet statistics, and statistics computed on this dataset |

### Digital post-processing

- Tried many Albumentations combinations, such as RandomBrightnessContrast (brightness) and HueSaturationValue (hue).
  - HueSaturation had little effect.
- Tried noise, sharpening, blur and more.
  - ImageCompression reproduces the smearing from compression.
  - GaussNoise adds noise.
  - Sharpen makes edges crisper.

### Geometric variations

- Used cropping instead of resizing to keep the image aspect ratio.
  - RandomResizedCrop handles changes in object scale.
  - RandomCrop learns local features without damaging resolution or texture.
- HorizontalFlip, VerticalFlip, ShiftScaleRotate

### Label imbalance

- WeightedRandomSampler: each sample is weighted by 1 / (number of images in its class).

### Label smoothing

- Soften 0 and 1 to 0.1 and 0.9.
- From *When Does Label Smoothing Help?*: "the clusters are much tighter, because label smoothing encourages that each example in training set to be equidistant from all the other class's templates."

### Normalization

- ImageNet statistics
- Statistics computed on this dataset

---

## 3. Models

We used models widely used in computer vision.

| Model | Description |
| --- | --- |
| ViT | google/vit-base-patch16-224 |
| Swin Transformer | Swin Transformer |
| EfficientNet-B0 | Transfer learning |

| Setting | Value |
| --- | --- |
| Epochs | 30 |
| Optimizer | AdamW |
| LR scheduler | Cosine annealing |
| Loss | BCEWithLogitsLoss |
| Checkpointing | Save the model whenever validation AUC reaches a new best, to avoid overfitting |

---

## 4. Results

Compared by normalization and model (validation AUC).

| Normalization | ViT | EfficientNet | Swin |
| --- | --- | --- | --- |
| ImageNet normalization | 0.95 (Kaggle submission: 0.87) | 0.9036 | 0.9648 (Kaggle submission: 0.81) |
| Dataset normalization | 0.9433 (Kaggle submission: 0.86) | 0.8982 | Skipped, given the results above |

### ViT, our first best model

- Trained for 30 epochs, then for another 30.
- This worked better than running 60 epochs in one go.
- It acted like a warm restart, helping the model escape a local minimum.
- Used cosine annealing scheduling.

### Attention rollout

- The model focused on boundaries between contrasting colors.
- These are the regions where the image processing (ISP) of iPhone and Galaxy cameras differs most.

![Attention rollout](attention_rollout.png)

### Ensemble

- When accuracy stopped improving, we added ensembling.
  - Ensemble of ViT + EfficientNet-B0 + Swin
  - Bayesian optimization with Optuna, an open-source Python framework that automates hyperparameter optimization for machine learning and deep learning models
  - TTA (test-time augmentation)
- Improved the leaderboard score to 0.89.

---

## 5. Conclusion

| Category | Notes |
| --- | --- |
| Good | Visualizations show the model focusing on edges. |
| Bad | Visualizations also show attention on noise, especially near the image borders. |
| Limitation | With little time, we could not run many ensembles, so the ensemble weights are likely not optimal. |
