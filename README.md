# 🩺 Diabetes Prediction System

A Machine Learning powered web application built with Flask that predicts whether a person is diabetic or non-diabetic based on medical input data.

---

## 🚀 Features

- Predict diabetes using Machine Learning
- User-friendly Flask web interface
- Input validation for all medical parameters
- Probability score for predictions
- REST API endpoint for external usage
- Model statistics and information page
- Responsive frontend using HTML templates

---

## 📂 Project Structure

```bash
Diabetes-Prediction-System/
│
├── app.py
├── train_model.py
├── requirements.txt
│
├── models/
│   ├── diabetes_model.pkl
│   ├── scaler.pkl
│   └── model_stats.json
│
├── templates/
│   ├── index.html
│   ├── result.html
│   └── about.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
└── README.md
