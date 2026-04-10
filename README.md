# Wine Quality Prediction System

A machine learning project that predicts whether a red wine is **GOOD** or **BAD** based on its chemical properties, using the classic Wine Quality dataset.

---

## Overview

This notebook follows a 5-day structured learning plan, covering the full ML workflow from data exploration to a deployable prediction function. The dataset contains 1,599 red wine samples from Portugal, with chemical measurements as features and expert quality ratings as the target.

---

## Dataset

| Property | Details |
|---|---|
| Source | `winequality (1).csv` |
| Records | 1,599 wine samples |
| Features | 11 chemical properties |
| Target | `quality` (scores 3–8) → converted to binary `quality_label` |
| Missing values | None |

**Features:**
fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol

**Target encoding:**
- **GOOD (1):** quality ≥ 7
- **BAD (0):** quality < 7

---

## Project Structure

The notebook is organized over 5 days:

| Day | Focus |
|---|---|
| Day 1 | Data understanding and exploration |
| Day 2 | Preprocessing and binary target creation |
| Day 3 | Model building without scaling (baseline) |
| Day 4 | Feature scaling and multi-model comparison |
| Day 5 | Hyperparameter tuning, feature importance, prediction function |

---

## Models Trained

Three classifiers were trained and compared on scaled data:

| Model | Notes |
|---|---|
| Logistic Regression | Good baseline; lower recall on GOOD wines |
| K-Nearest Neighbors (KNN) | Best overall balance; tuned via GridSearchCV |
| Decision Tree | Highest recall and F1; risk of overfitting |

**Best model: Tuned KNN** with parameters `n_neighbors=9`, `weights='distance'`, `p=1` (Manhattan distance)

---

## Model Performance Summary

**Baseline — Logistic Regression (no scaling):**
- Accuracy: 86.25% | Precision: 51.5% | Recall: 25.4% | F1: 0.34

**After scaling — Logistic Regression:**
- Accuracy: 86.46% | Precision: 52.6% | Recall: 29.8% | F1: 0.38

**Best model — Tuned KNN (scaled):**
- Accuracy: 89.38% | Precision: 63.3% | Recall: 56.7% | F1: 0.598

> **Recall is the key metric** in this problem — missing a GOOD wine (false negative) is more costly than a false alarm.

---

## Feature Importance

Permutation importance analysis on the tuned KNN model ranked features as:

1. **Sulphates** — strongest predictor of quality
2. **Alcohol** — higher alcohol correlates with better quality
3. **Volatile Acidity** — high acidity negatively impacts quality

Least important: chlorides, residual sugar, total sulfur dioxide, density.

---

## Prediction Function

The `predict_wine_quality()` function takes a list of 11 chemical measurements and returns `'GOOD'` or `'BAD'`:

```python
wine = [7.9, 0.3, 0.5, 1.5, 0.07, 10.0, 25.0, 0.995, 3.35, 0.6, 12.5]
# Features: fixed acidity, volatile acidity, citric acid, residual sugar,
#           chlorides, free SO2, total SO2, density, pH, sulphates, alcohol

print(predict_wine_quality(wine))  # Output: 'GOOD' or 'BAD'
```

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Usage

1. Place the dataset CSV (`winequality (1).csv`) in the same directory as the notebook.
2. Run all cells sequentially - each day builds on the previous one.
3. Call `predict_wine_quality()` (Day 5) after the model is trained to score new wine samples.

---

## Notes

- The dataset is imbalanced - BAD wines significantly outnumber GOOD wines, which is why accuracy alone is a misleading metric here.
- The scaler is fit only on training data to prevent data leakage; the same fitted scaler must be used at inference time.
- All three example wines in the final demo were predicted as BAD, which is consistent with their low alcohol and moderate acidity values.
