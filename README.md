# 💼 Employee Salary Prediction System

A complete ML project that predicts employee salaries based on age, education level, job title, gender, and years of experience.

## 🛠️ Tech Stack
- **Python** — Core language
- **Pandas & NumPy** — Data manipulation
- **Scikit-learn** — ML models (Linear Regression + Random Forest)
- **Streamlit** — Interactive web app
- **Matplotlib & Seaborn** — Visualizations

## 📁 Project Structure
```
salary_prediction/
├── data/
│   └── salary_data.csv        # Generated dataset
├── models/
│   ├── salary_model.pkl       # Trained Random Forest model
│   └── label_info.json        # Feature metadata
├── reports/
│   └── figures/               # All EDA & evaluation charts
├── generate_data.py           # Step 1: Generate synthetic dataset
├── eda.py                     # Step 2: Exploratory Data Analysis
├── train.py                   # Step 3: Train & evaluate models
├── app.py                     # Step 4: Streamlit web app
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
python generate_data.py
```

### 3. Run EDA
```bash
python eda.py
```

### 4. Train models
```bash
python train.py
```

### 5. Launch the web app
```bash
streamlit run app.py
```

The app will open at **http://localhost:8502**

## 📊 Features Implemented
- ✅ Exploratory Data Analysis (EDA) — 6 insightful charts
- ✅ Data preprocessing & categorical encoding (Ordinal + OneHot)
- ✅ Linear Regression & Random Forest models
- ✅ Model evaluation using MAE, RMSE, and R²
- ✅ Interactive Streamlit web app with 3 tabs
- ✅ Live salary prediction with percentile ranking

## 📈 Model Performance (on test set)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | ~$14,500 | ~$18,200 | ~0.84 |
| **Random Forest** | **~$8,100** | **~$11,400** | **~0.94** |

## 🔮 Future Improvements
- XGBoost / LightGBM
- SHAP explainability
- Cross-validation & hyperparameter tuning
- Real-world dataset (Kaggle)
- Docker deployment
