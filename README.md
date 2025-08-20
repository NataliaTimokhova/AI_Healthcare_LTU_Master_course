# Automated COVID-19 Detection from Chest X-Rays

Project for **M7016H – AI in Healthcare**

This repository contains the assignment brief, implementation notebook, and presentation for a project that detects COVID-19 from chest X-ray images by combining **deep feature extraction with a pretrained ResNet50** and a downstream **gradient-boosted trees classifier (XGBoost)**.

---

## Repository structure

```
.
├─ Project_assignment.pdf        # Original project brief
├─ Project_code.ipynb            # End-to-end implementation
├─ Project_presentation.pdf      # Slides summarizing the approach & results
└─ README.md                     # You are here
```

---

## Overview

We extract 2048-dimensional image embeddings using **ResNet50 pretrained on ImageNet** (with the final FC layer replaced by an identity mapping and the model set to `eval()`), then apply feature filtering (variance threshold + Pearson correlation) and train a **gradient boosting** classifier on the resulting tabular features. This strategy leverages the strong representation power of CNNs while keeping a **fast, data-efficient** classifier on top.

Key components:
- **Data preparation**: resize X-rays to 224×224, apply light geometric and photometric augmentations.
- **Feature extraction**: feed each image through frozen ResNet50 to get a 2048-d vector.
- **Feature selection**: remove zero-variance features; drop columns with \|ρ\| > 0.85.
- **Classifier**: XGBoost (or scikit-learn GradientBoostingClassifier) with tuned hyperparameters; optional class weighting for minority class.
- **Evaluation**: standard metrics (accuracy, precision/recall/F1), confusion matrix, and comparisons before/after augmentation + tuning.

---

## Datasets

The assignment provides several dataset options. This project focuses on **chest X-ray classification** (e.g., Normal vs. Viral Pneumonia vs. COVID-19). Example dataset link (from the brief):

- **COVID Chest X-ray dataset**:  
  https://www.dropbox.com/scl/fo/74z9j12j7xhf0ujt0o405/ALHgexB3olmLyAsB0XJSGDk?rlkey=zjflqyh3bt3gqnkg2ah4qz10o&st=482r0o6b&dl=0

Other dataset options from the assignment (if you wish to try alternatives):
- **Breast cancer histopathology (400x)**:  
  https://www.dropbox.com/scl/fo/4o3zl66hz4ps64rfxhu3e/AEesuTtk9sdyDezYsBddgKI?rlkey=55yeea4xa49oyzbdargtykdm8&st=w5l20e54&dl=0
- **Breast cancer ultrasound** *(requires custom 70/30 train/test split)*:  
  https://www.dropbox.com/scl/fo/jqkdym6pksbo2n4wsxxux/ACkD6ATdckEEBeAhB89CvlE?rlkey=sb4d1cgf24vii9igar6ocu46s&st=lk3txo8a&dl=0
- **Text-based diabetes**:  
  https://www.dropbox.com/scl/fo/ktceg2wxqsxfjqqubuoh6/AL5fg89lxQBAmqeBgFJVsGE?rlkey=8t6ydm26k27iwgpbwbgdqh36o&st=uae233r3&dl=0

> **Note**: Folder structures may vary; ensure your notebook paths point to the correct train/test directories.

---

## Quick start

1. **Create & activate an environment**
   ```bash
   conda create -n xray-covid python=3.10 -y
   conda activate xray-covid
   ```

2. **Install dependencies**
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   pip install numpy pandas scikit-learn xgboost pillow matplotlib tqdm
   ```
   > If you have a CUDA-capable GPU, install the matching CUDA build of PyTorch instead of the CPU wheel above.

3. **Get data**
   - Download one of the datasets above and unpack it to `data/` (or adjust the paths in the notebook).
   - For the ultrasound dataset, create your own **70% train / 30% test** split.

4. **Run the notebook**
   ```bash
   jupyter lab
   ```
   Then open `Project_code.ipynb` and run the cells top-to-bottom.

---

## Method details

### Data augmentation
- Resize to **224×224**
- Small random rotations (±5°)
- Translations (±5% of width/height)
- Brightness/contrast jitter (±15%)
- Light Gaussian noise (σ ≈ 0.01)

### Feature extraction
- Load **ResNet50 (ImageNet)**, set to `eval()`
- Replace final FC with **Identity** to output a **2048-d** feature vector per image

### Feature selection
- Remove **zero-variance** features
- Compute pairwise **Pearson correlation**; drop one of each pair with \|ρ\| > **0.85**

### Classifier & tuning
- **XGBoost** (or `GradientBoostingClassifier`) on selected features
- Consider **class weights** (e.g., upweight COVID samples 1.5×) to mitigate imbalance
- Grid search over typical hyperparameters (e.g., `max_depth`, `learning_rate`, `subsample`, `n_estimators`)

---

## Results (example summary)

- Clear improvement **after** balanced augmentation (e.g., ~150 images per class), **plus** class weighting and hyperparameter tuning.
- Confusion matrix shows reduced misclassification of the minority (COVID) class, with improved recall and F1.  
- See **Project_presentation.pdf** for visuals of EDA, confusion matrices, and before/after comparisons.

> Reproducibility note: Small variations are expected across runs due to randomness in augmentation and model initialization. Fix seeds if you need identical runs.

---

## Tips & troubleshooting

- If you see **CUDA out of memory** errors, reduce batch size or use the CPU wheel.
- Make sure your **train/test** folder names and paths match what the notebook expects.
- If the dataset has **class imbalance**, prefer using **class weights** and **targeted augmentation**.
- Keep an eye on **data leakage** (do not mix augmented images of the same original into both train and test).

---

## License

This repository is for educational purposes as part of the **M7016H** course. Check the dataset providers for their specific license terms before redistribution.

---

## Acknowledgements

- Pretrained **ResNet50** weights from the PyTorch model.
- **XGBoost** for gradient-boosted decision trees.
- Course staff for providing dataset links and guidance.
