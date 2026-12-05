# ❤️ Heart Disease Prediction: PyTorch vs Keras

A deep learning project that predicts whether a patient has **heart disease** from clinical measurements. The same problem is solved with **both PyTorch and TensorFlow/Keras**, so the two frameworks can be compared on identical data and preprocessing.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E)
![License](https://img.shields.io/badge/License-MIT-green)

> ⚕️ **Disclaimer:** this project is for educational purposes only. It is not a medical tool and must not be used for diagnosis or treatment decisions.

---

## 📌 Overview

| Notebook | Framework |
|----------|-----------|
| `Heart__PyTorch_Task_.ipynb` | PyTorch (manual training loop) |
| `Heart__Tensor___Keras_Task_.ipynb` | TensorFlow / Keras (`fit()` + callbacks) |

## 📂 Dataset

- **File:** `heart.csv`
- **Samples:** 918 patients
- **Features:** 11
- **Target:** `HeartDisease` (1 = heart disease, 0 = no heart disease)
- **Class balance:** 508 positive, 410 negative (about 55% / 45%)
- **Missing values:** none

| Feature | Type |
|---------|------|
| `Age` | numeric |
| `Sex` | categorical |
| `ChestPainType` | categorical |
| `RestingBP` | numeric |
| `Cholesterol` | numeric |
| `FastingBS` | binary |
| `RestingECG` | categorical |
| `MaxHR` | numeric |
| `ExerciseAngina` | categorical |
| `Oldpeak` | numeric |
| `ST_Slope` | categorical |

> The dataset is not included in this repository. Place `heart.csv` inside a `data/` folder and update the path in both notebooks:
> ```python
> df = pd.read_csv("data/heart.csv")
> ```

## 🔍 Workflow

1. **Exploratory data analysis:** shape, data types, summary statistics, missing values, histograms, class distribution, correlation heatmap
2. **Preprocessing**
   - Label encoding for `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, and `ST_Slope`
   - Stratified split: **80% train / 10% validation / 10% test**
   - `StandardScaler` fitted on the training set only (no data leakage)
3. **Modeling:** fully connected networks with Batch Normalization, Dropout, and ReLU, trained with Adam
4. **Training control:** early stopping and learning-rate reduction on plateau, best weights kept
5. **Evaluation:** classification report on the test set (plus a confusion matrix in the PyTorch notebook and training curves in the Keras notebook)

## 🧠 Model Architectures

**PyTorch**
```
Input (11)
  → Linear(256) → BatchNorm → ReLU → Dropout(0.3)
  → Linear(128) → BatchNorm → ReLU → Dropout(0.2)
  → Linear(64)  → BatchNorm → ReLU → Dropout(0.2)
  → Linear(32)  → BatchNorm → ReLU → Dropout(0.2)
  → Linear(16)  → ReLU
  → Linear(2)   (logits)
```

**Keras**
```
Input (11)
  → Dense(256, ReLU) → BatchNorm → Dropout(0.3)
  → Dense(128, ReLU) → BatchNorm
  → Dense(32, ReLU)  → BatchNorm → Dropout(0.2)
  → Dense(16, ReLU)
  → Dense(2, Softmax)
```

| Setting | PyTorch | Keras |
|---------|---------|-------|
| Loss | `CrossEntropyLoss` | `sparse_categorical_crossentropy` |
| Optimizer | Adam (lr = 0.001, weight decay = 1e-4) | Adam (lr = 0.001) |
| LR scheduler | `ReduceLROnPlateau` (patience 10, factor 0.5, monitors training loss) | `ReduceLROnPlateau` (patience 10, factor 0.5, monitors validation loss) |
| Early stopping | Manual: patience 20 on validation accuracy | `EarlyStopping`: patience 10, `restore_best_weights=True` |
| Max epochs / batch size | 100 / 32 | 100 / 32 |
| Parameters | n/a | 42,322 |

## 📊 Results

Evaluated on the held-out test set (**92 patients**).

| Framework | Test Accuracy | Macro F1 |
|-----------|:-------------:|:--------:|
| PyTorch | 85.0% | 0.84 |
| Keras | **89.1%** | 0.89 |

| Class | Framework | Precision | Recall | F1 |
|-------|-----------|:---------:|:------:|:--:|
| No disease (0) | PyTorch | 0.89 | 0.76 | 0.82 |
| Disease (1) | PyTorch | 0.82 | 0.92 | 0.87 |
| No disease (0) | Keras | 0.94 | 0.80 | 0.87 |
| Disease (1) | Keras | 0.86 | 0.96 | 0.91 |

Both models have higher recall for patients **with** heart disease than for healthy patients, meaning they miss fewer sick patients at the cost of more false alarms.

> ⚠️ **Read the comparison carefully.** With only 92 test samples, one patient changes accuracy by about 1.1%, so a 4-point gap is roughly 4 patients. The two networks also have slightly different architectures and early-stopping settings, and each run uses its own random initialization. This is not strong evidence that one framework is better.

## ⚖️ PyTorch vs Keras: What Differs in the Code

| Aspect | PyTorch | Keras |
|--------|---------|-------|
| Data input | `TensorDataset` + `DataLoader` | NumPy arrays passed straight to `fit()` |
| Training loop | Written manually (forward, loss, backward, step) | `model.fit()` |
| Early stopping | Manual counter with `min_delta` and `patience` | Built-in callback |
| Checkpointing | `torch.save` to `best_model.pth`, reloaded for evaluation | Best weights restored automatically |
| Output layer | Raw logits | Softmax probabilities |

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install dependencies
```bash
pip install torch tensorflow pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 3. Add the dataset
Put `heart.csv` in the `data/` folder and update the file path in both notebooks.

### 4. Run a notebook
```bash
jupyter notebook Heart__PyTorch_Task_.ipynb
```

## 📁 Project Structure

```
├── Heart__PyTorch_Task_.ipynb
├── Heart__Tensor___Keras_Task_.ipynb
├── data/
│   └── heart.csv          # add manually
├── best_model.pth         # generated by the PyTorch notebook
└── README.md
```

## 🔮 Future Improvements

- **Data cleaning:** `RestingBP` and `Cholesterol` have a minimum value of 0 in the summary statistics, which is not physiologically plausible and likely represents missing values worth handling explicitly
- **One-hot encoding** for nominal columns such as `ChestPainType`, `RestingECG`, and `ST_Slope` instead of label encoding, which imposes an artificial order
- **K-fold cross-validation** for more reliable estimates on this small dataset
- Use **identical architectures and fixed random seeds** across both frameworks for a fairer comparison
- Add a Random Forest / XGBoost baseline
- Feature importance analysis and a small Gradio or Streamlit demo

## 🛠️ Tech Stack

Python · PyTorch · TensorFlow / Keras · scikit-learn · pandas · NumPy · Matplotlib · Seaborn

## 📄 License

This project is licensed under the MIT License. Feel free to use and adapt it.
