# Wine Quality Prediction – Machine Learning Project

## 1. Introduction

This project focuses on analyzing and predicting wine quality based on physicochemical properties.
The dataset is taken from the UCI Machine Learning Repository and includes both red and white wine samples.

The goal is to compare multiple Machine Learning models and select the best-performing model.
Additionally, a lightweight MLOps-style pipeline and a demo inference interface are implemented.

---

## 2. Dataset

- Source: UCI Machine Learning Repository – Wine Quality
- Samples:
  - Red wine: 1,599
  - White wine: 4,898
- Features: 11 physicochemical attributes
- Target: Wine quality score (converted to binary classification)

---

## 3. Project Structure

```text
wine-quality-prediction/
├── data/
├── notebooks/
├── src/                    # CORE ML LOGIC
├── services/               # DEPLOY / INTERFACE LAYER
│   ├── api/                # FastAPI
│   └── ui/                 # Streamlit
├── models/
├── reports/
├── requirements.txt
└── README.md
```
