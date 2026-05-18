# 📚 Student Performance Prediction App

A Machine Learning web application built with **Streamlit** that predicts student exam scores based on study habits, attendance, lifestyle, and other academic factors.

---

# 🚀 Features

- 📊 Interactive Data Visualization
- 🔥 Correlation Heatmap
- 📈 Exam Score Distribution Analysis
- 🤖 Machine Learning Prediction Model
- 📉 Actual vs Predicted Score Comparison
- 🧠 Feature Importance Analysis
- ✅ Cross Validation Performance
- 🎯 Real-Time Student Score Prediction

---

# 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn

---

# 📂 Project Structure

```bash
project-folder/
│
├── app.py
├── StudentPerformanceFactors.csv
├── requirements.txt
└── README.md
```

---

# 📦 Installation

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/student-performance-predictor.git
cd student-performance-predictor
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3️⃣ Run the Streamlit App

```bash
streamlit run app.py
```

---

# 📊 Dataset

The application uses the `StudentPerformanceFactors.csv` dataset containing factors such as:

- Hours Studied
- Attendance
- Sleep Hours
- Previous Scores
- Motivation Level
- Family Income
- Internet Access
- Teacher Quality
- Physical Activity
- Gender
- And more...

---

# 🤖 Machine Learning Model

The app uses:

## Linear Regression

Pipeline includes:

- Standard Scaling for numerical data
- One-Hot Encoding for categorical features
- Train-Test Split
- Cross Validation

Evaluation Metrics:

- Mean Squared Error (MSE)
- R² Score

---

# 📈 Visualizations Included

- Correlation Heatmap
- Scatter Plot
- Histogram Distribution
- Actual vs Predicted Graph
- Feature Importance Bar Chart

---

# 🎯 Prediction System

Users can input:

- Study Hours
- Attendance
- Sleep Hours
- Motivation Level
- Family Income
- School Type
- Internet Access
- And more...

The model predicts the expected exam score instantly.

---

# 📷 App Preview

Add screenshots here:

```bash
screenshots/app-preview.png
```

---

# 📋 Requirements

```txt
streamlit
pandas
numpy
matplotlib
seaborn
scikit-learn
```

---

# 🌟 Future Improvements

- Add multiple ML models
- Deploy using Streamlit Cloud
- Add authentication system
- Store prediction history
- Improve UI/UX design

---

# 👨‍💻 Author

**Parth Doomra**

---

# 📜 License

This project is open-source and available under the MIT License.
