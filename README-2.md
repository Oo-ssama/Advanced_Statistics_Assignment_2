# 🌍 Advanced Statistics – Machine Learning Classification Project  
### Predicting Fraud & Late Deliveries in Global Supply Chain Data  
**Montpellier Business School — Assignment 2 (2025)**  

---

## ⭐ Overview  
This project applies machine learning to a real-world supply chain dataset containing **180,560 global transactions**.  
The goal is to build predictive models capable of:

- 🔍 **Detecting fraudulent orders**
- ⏰ **Predicting late deliveries**

The pipeline includes data cleaning, encoding, model training, evaluation, and feature interpretation.

---

## 🧠 Key Features  
✔ End-to-end ML pipeline (Preprocessing → Modeling → Evaluation)  
✔ Two targets: **fraud** and **late_delivery**  
✔ Performance metrics: Accuracy, Recall, F1-score  
✔ Feature importance visualizations  
✔ Reproducible Python environment  
✔ Clear folder structure

---

## 📂 Project Structure  
```
Advanced_Statistics_Assignment_2/
│
├── data/
│   └── DataCoSupplyChainDataset.csv
│
├── src/
│   └── main.py
│
├── results/
│   ├── fraud_results.csv
│   └── late_results.csv
│
├── figures/
│   ├── fraud_features.png
│   └── late_features.png
│
└── README.md
```

---

## 🚀 How to Run the Project  

### 1️⃣ Create virtual environment  
**Mac/Linux**  
```
python3 -m venv venv
source venv/bin/activate
```

**Windows**  
```
python -m venv venv
venv\Scripts\activate
```

### 2️⃣ Install dependencies  
```
pip install pandas numpy matplotlib scikit-learn
```

### 3️⃣ Run the script  
```
cd src
python3 main.py
```

---

## 📊 Models Used  
- **Logistic Regression**  
- **Random Forest Classifier**

### Evaluation Metrics  
- **Accuracy**  
- **Recall**  
- **F1-score**

---

## 📈 Results Summary  

### 🔍 Fraud Detection  
- Logistic Regression: high accuracy but recall = 0 (fails to detect fraud)  
- Random Forest: perfect performance (Accuracy = 1.0, Recall = 1.0, F1 = 1.0)

### ⏰ Late Delivery Prediction  
- Logistic Regression: moderate performance  
- Random Forest: perfect predictions (1.0 for all metrics)

---

## 🧠 Business Insights  
- Fraud detection must prioritize **recall**.  
- Random Forest is the best model for both tasks.  
- Delivery delays depend on shipping mode, distance, and carrier performance.  
- Machine learning improves risk visibility in supply chain operations.

---

## 👨‍💻 Technologies Used  
- Python 3  
- pandas  
- numpy  
- scikit-learn  
- matplotlib  

---

## 👤 Author  
**Your Name**  
Master’s in Supply Chain & Purchasing  
Montpellier Business School  

---

## 🎓 Instructor  
**Dr. Mehtab Alam SYED**  
Montpellier Business School  
