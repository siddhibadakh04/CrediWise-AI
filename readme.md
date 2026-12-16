# CrediWise AI – Intelligent Financial Health and Credit Scoring System

An AI-powered credit risk assessment system that uses Machine Learning algorithms to evaluate financial information and predict the likelihood of credit default.

## 📌 Project Overview

CrediWise AI is a web-based credit scoring application developed using Python, Flask, and Machine Learning.

The system analyzes financial information, predicts credit default risk, compares machine learning models, and provides insights to support better financial risk assessment.

It uses Logistic Regression and XGBoost algorithms to generate predictions and classify applicants into different risk categories.

## ✨ Key Features

- **Credit Risk Assessment:** Predicts the probability of credit default.
- **Machine Learning Models:** Uses Logistic Regression and XGBoost.
- **Risk Classification:** Categorizes applicants into Low, Medium, and High Risk.
- **Bulk CSV Assessment:** Evaluates multiple applicants using CSV uploads.
- **Model Comparison:** Compares the performance of different ML models.
- **Interactive Dashboard:** Displays important model and financial insights.
- **Analytics:** Visualizes feature importance and model performance.
- **PDF Reports:** Generates downloadable credit assessment reports.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Flask | Web application framework |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine Learning |
| XGBoost | Gradient boosting algorithm |
| Imbalanced-learn | Handling class imbalance using SMOTE |
| Matplotlib / Seaborn | Data visualization |
| HTML, CSS, JavaScript | Frontend development |
| Jupyter Notebook | Model development and experimentation |

## 🤖 Machine Learning Models

The project implements two machine learning algorithms:

1. **Logistic Regression**
2. **XGBoost Classifier**

### Model Performance

| Evaluation Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| Accuracy | 77.07% | 93.15% |
| ROC-AUC | 83.91% | 85.54% |

The models are also evaluated using precision, recall, F1-score, and confusion matrices.

## 📂 Project Structure

```text
CrediWise_AI/
│
├── Dataset/
│   └── cs-training.csv
│
├── Models/
│   ├── logistic_regression_model.pkl
│   ├── xgboost_model.pkl
│   ├── feature_names.pkl
│   └── input_medians.pkl
│
├── Notebooks/
│   └── Credit_Scoring_Project.ipynb
│
├── visualizations/
│
├── templates/
│   ├── index.html
│   ├── assessment.html
│   ├── dashboard.html
│   ├── bulk_assessment.html
│   ├── model_comparison.html
│   ├── analytics.html
│   └── about.html
│
├── static/
│   ├── images/
│   ├── script.js
│   └── style.css
│
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/siddhibadakh04/CrediWise-AI.git
```

### 2. Navigate to the Project Folder

```bash
cd CrediWise-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask Application

```bash
python app.py
```

### 7. Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## 📊 Dataset

The project uses the Give Me Some Credit dataset from Kaggle.

Dataset Link:

https://www.kaggle.com/c/GiveMeSomeCredit

The dataset contains financial information used to develop and evaluate credit risk prediction models.

## 🔮 Future Enhancements

- Integration with real-time financial data.
- Advanced explainable AI techniques.
- Additional machine learning algorithms.
- Improved credit risk visualization.
- Cloud deployment and scalability.
- Enhanced security and user authentication.

## ⚠️ Disclaimer

CrediWise AI is an academic machine learning project developed for educational and research purposes. Its predictions are experimental and should not be considered actual financial advice, loan approval decisions, or a substitute for professional credit assessment.

## 👩‍💻 Author

**Siddhi Badakh**

GitHub: https://github.com/siddhibadakh04

---

⭐ If you find this project interesting, consider giving the repository a star!
