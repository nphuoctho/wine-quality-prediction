                 ┌──────────────────┐
                 │  Raw Dataset     │
                 │  (Wine Quality)  │
                 └────────┬─────────┘
                          │
                          ▼
                ┌────────────────────┐
                │   Data Preprocessing│
                │ - Clean             │
                │ - Scaling           │
                │ - Label Encoding    │
                └────────┬────────────┘
                          │
                          ▼
                ┌────────────────────┐
                │   Model Training   │
                │ - Logistic Reg     │
                │ - Decision Tree    │
                │ - XGBoost          │
                │ - LightGBM         │
                └────────┬────────────┘
                          │
                          ▼
                ┌────────────────────┐
                │ Model Evaluation   │
                │ - Acc / F1 / ROC   │
                │ - Confusion Matrix │
                └────────┬────────────┘
                          │
                          ▼
                ┌────────────────────┐
                │ Best Model Selection│
                └────────┬────────────┘
                          │
                          ▼
                ┌────────────────────┐
                │ Model Persistence  │
                │ (.pkl / joblib)    │
                └────────┬────────────┘
                          │
                          ▼
        ┌──────────────────────────────┐
        │        Inference Layer        │
        │  FastAPI / Streamlit UI      │
        └──────────────────────────────┘
