# app.py


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(page_title="Student Performance Predictor", layout="wide")

st.title("📚 Student Performance Prediction App")
st.write("Predict exam scores using Machine Learning")

# ----------------------------
# Load Dataset
# ----------------------------
@st.cache_data

def load_data():
    df = pd.read_csv("StudentPerformanceFactors.csv")
    df = df.dropna()
    return df

try:
    df = load_data()
except:
    st.error("Please place 'StudentPerformanceFactors.csv' in the same folder as app.py")
    st.stop()

# ----------------------------
# Show Dataset
# ----------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

st.write("Shape of Dataset:", df.shape)

# ----------------------------
# Correlation Heatmap
# ----------------------------
st.subheader("Correlation Heatmap")

numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

fig1, ax1 = plt.subplots(figsize=(10, 8))
sns.heatmap(df[numerical_cols].corr(), annot=True, cmap='coolwarm', ax=ax1)
ax1.set_title('Correlation Heatmap')
st.pyplot(fig1)

# ----------------------------
# Scatter Plot
# ----------------------------
st.subheader("Hours Studied vs Exam Score")

fig2, ax2 = plt.subplots(figsize=(7, 5))
sns.scatterplot(x=df['Hours_Studied'], y=df['Exam_Score'], ax=ax2)
ax2.set_title('Hours Studied vs Exam Score')
st.pyplot(fig2)

# ----------------------------
# Distribution Plot
# ----------------------------
st.subheader("Exam Score Distribution")

fig3, ax3 = plt.subplots(figsize=(7, 5))
sns.histplot(df['Exam_Score'], bins=20, kde=True, ax=ax3)
ax3.set_title('Distribution of Exam Scores')
st.pyplot(fig3)

# ----------------------------
# Model Training
# ----------------------------
st.subheader("Model Training")

X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X.select_dtypes(include=['object']).columns

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(drop='first'), categorical_cols)
    ]
)

model = Pipeline(steps=[
    ('preprocessing', preprocessor),
    ('regressor', LinearRegression())
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.success("Model Trained Successfully")
st.write(f"### Mean Squared Error: {mse:.2f}")
st.write(f"### R2 Score: {r2:.2f}")

# ----------------------------
# Actual vs Predicted
# ----------------------------
st.subheader("Actual vs Predicted Scores")

fig4, ax4 = plt.subplots(figsize=(10, 5))
ax4.plot(y_test.values[:100], label="Actual")
ax4.plot(y_pred[:100], label="Predicted")
ax4.legend()
ax4.set_title("Actual vs Predicted Exam Scores")
ax4.set_xlabel("Students")
ax4.set_ylabel("Exam Score")
st.pyplot(fig4)

# ----------------------------
# Feature Importance
# ----------------------------
st.subheader("Top Features Influencing Exam Score")

feature_names = model.named_steps['preprocessing'].get_feature_names_out()
coefficients = model.named_steps['regressor'].coef_

importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

importance = importance.sort_values(by="Coefficient", ascending=False)

fig5, ax5 = plt.subplots(figsize=(10, 6))
sns.barplot(
    x="Coefficient",
    y="Feature",
    data=importance.head(15),
    ax=ax5
)

ax5.set_title("Top Features Influencing Exam Score")
st.pyplot(fig5)

# ----------------------------
# Cross Validation
# ----------------------------
st.subheader("Cross Validation")

scores = cross_val_score(model, X, y, cv=5, scoring="r2")

st.write("Cross Validation R2 Scores:")
st.write(scores)
st.write(f"### Average R2 Score: {scores.mean():.4f}")

# ----------------------------
# Prediction Section
# ----------------------------
st.subheader("Predict Student Exam Score")

col1, col2 = st.columns(2)

with col1:
    hours_studied = st.slider("Hours Studied", 1, 12, 6)
    attendance = st.slider("Attendance", 50, 100, 85)
    sleep_hours = st.slider("Sleep Hours", 4, 10, 7)
    previous_scores = st.slider("Previous Scores", 40, 100, 70)
    tutoring_sessions = st.slider("Tutoring Sessions", 0, 10, 2)
    physical_activity = st.slider("Physical Activity", 0, 10, 3)

with col2:
    parental_involvement = st.selectbox("Parental Involvement", ["Low", "Medium", "High"])
    access_to_resources = st.selectbox("Access to Resources", ["Low", "Medium", "High"])
    extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
    motivation = st.selectbox("Motivation Level", ["Low", "Medium", "High"])
    internet_access = st.selectbox("Internet Access", ["Yes", "No"])
    family_income = st.selectbox("Family Income", ["Low", "Medium", "High"])
    teacher_quality = st.selectbox("Teacher Quality", ["Low", "Medium", "High"])
    school_type = st.selectbox("School Type", ["Public", "Private"])
    peer_influence = st.selectbox("Peer Influence", ["Positive", "Neutral", "Negative"])
    learning_disabilities = st.selectbox("Learning Disabilities", ["Yes", "No"])
    parental_education = st.selectbox("Parental Education Level", ["High School", "College", "Postgraduate"])
    distance_from_home = st.selectbox("Distance From Home", ["Near", "Moderate", "Far"])
    gender = st.selectbox("Gender", ["Male", "Female"])

if st.button("Predict Score"):

    new_student = pd.DataFrame({
        "Hours_Studied": [hours_studied],
        "Attendance": [attendance],
        "Parental_Involvement": [parental_involvement],
        "Access_to_Resources": [access_to_resources],
        "Extracurricular_Activities": [extracurricular],
        "Sleep_Hours": [sleep_hours],
        "Previous_Scores": [previous_scores],
        "Motivation_Level": [motivation],
        "Internet_Access": [internet_access],
        "Tutoring_Sessions": [tutoring_sessions],
        "Family_Income": [family_income],
        "Teacher_Quality": [teacher_quality],
        "School_Type": [school_type],
        "Peer_Influence": [peer_influence],
        "Physical_Activity": [physical_activity],
        "Learning_Disabilities": [learning_disabilities],
        "Parental_Education_Level": [parental_education],
        "Distance_from_Home": [distance_from_home],
        "Gender": [gender]
    })

    prediction = model.predict(new_student)

    st.success(f"Predicted Exam Score: {prediction[0]:.2f}")

# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.write("Built with Streamlit and Scikit-Learn")





