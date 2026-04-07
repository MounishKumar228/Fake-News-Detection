# Fake News Detection using Hybrid Ensemble Model (TF-IDF + Transformer)

## Overview

This project implements a **hybrid fake news detection system** that combines traditional machine learning (TF-IDF + Logistic Regression) with deep learning (DistilBERT Transformer). The final prediction is generated using an ensemble approach, improving accuracy and robustness.

The system analyzes both:

* News **title** (using TF-IDF + Logistic Regression)
* News **content/body** (using Transformer)

---

## Model Architecture

### 1. TF-IDF + Logistic Regression (Title-based)

* Converts news titles into numerical vectors using TF-IDF
* Applies Logistic Regression for classification
* Uses probability calibration for better confidence scores

### 2. Transformer Model (Content-based)

* Uses **DistilBERT** for contextual text understanding
* Extracts deep semantic features from full news content
* Adds a classification head for binary prediction

### 3. Ensemble Learning

* Combines predictions from both models:

[
Ensemble\ Probability = 0.6 \cdot Deep\ Model + 0.4 \cdot Logistic\ Regression
]

* Final classification based on threshold (default = 0.55)

---

## Dataset Processing

* Dataset loaded from CSV
* Removes missing values in `title` and `text`
* Labels mapped:

  * FAKE → 0
  * REAL → 1
* Stratified train-test split

---

## Training Pipeline

### Step 1: TF-IDF Vectorization

* Max features: 5000
* N-grams: (1,2)
* Stopwords removed

### Step 2: Logistic Regression

* Trained on title features
* Calibrated using sigmoid method

### Step 3: Transformer Training

* Tokenization using DistilBERT tokenizer
* Max sequence length: 256
* Optimizer: AdamW
* Loss: CrossEntropyLoss
* Epochs: 2

---

## Prediction Function

The function:

```python
predict_fake_news(title, text, threshold=0.55)
```

### Workflow:

1. Convert title → TF-IDF → Logistic Regression probability
2. Tokenize content → Transformer → deep probability
3. Combine both probabilities
4. Apply threshold to classify

### Output:

* Prediction: Fake / Real
* Probability score

---

## Example Output

Input:

* Title: Political headline
* Content: News article

Output:

```id="x0r5l2"
Prediction: Real
Fake news probability: 0.257
```

---

## Model Performance

* Accuracy: 97%
* Precision: 0.96 – 0.99
* Recall: 0.96 – 0.99
* F1-score: 0.97
* ROC-AUC: 0.9938

---

## Key Features

* Combines shallow and deep learning approaches
* Handles both short text (titles) and long text (content)
* Calibrated probabilities improve reliability
* High accuracy with balanced precision and recall

---

## Files Generated

* `transformer_fake_sports.pth` → Transformer model
* `title_lr_model.pkl` → Logistic Regression model
* `title_tfidf.pkl` → TF-IDF vectorizer

---

## How to Run

1. Train the model using dataset
2. Save trained models
3. Use prediction function:

```python
result, prob = predict_fake_news(title, text)
```

---

## Important Concepts

### TF-IDF

Measures importance of words in a document relative to corpus.

### Logistic Regression

Linear classifier for binary classification.

### Transformer (DistilBERT)

Captures deep contextual meaning of text using attention mechanisms.

### Ensemble Learning

Combines multiple models to improve performance and reduce errors.


## Future Improvements

* Use larger transformer models (BERT, RoBERTa)
* Add attention visualization
* Deploy as web application (Flask/Streamlit)
* Real-time news API integration
* Multi-language fake news detection

