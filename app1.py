import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Stress Predictor", page_icon="🧠")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return pickle.load(open("model.pkl", "rb"))

model = load_model()

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/Survey_project.csv")

df = load_data()

# -----------------------------
# TITLE
# -----------------------------
st.title("🧠 Lifestyle Stress Prediction System")
st.markdown("Analyze your habits and predict your stress level")

st.markdown("---")

# -----------------------------
# DATA INSIGHTS SECTION
# -----------------------------
st.subheader("📊 Data Insights")

col1, col2 = st.columns(2)

# Heatmap
with col1:
    st.write("### Correlation Heatmap")
    fig1, ax1 = plt.subplots(figsize=(5,4))
    sns.heatmap(df.select_dtypes(include=['number']).corr(),
                annot=True, cmap="coolwarm", ax=ax1)
    st.pyplot(fig1)

# Stress Distribution
with col2:
    st.write("### Stress Level Distribution")
    fig2, ax2 = plt.subplots()
    sns.countplot(x='stress_level', data=df, ax=ax2)
    st.pyplot(fig2)

st.markdown("---")

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
st.subheader("📌 Feature Importance")

try:
    importances = model.feature_importances_
    features = ['sleep_hours', 'screen_time', 'exercise_hours', 'bmi']

    fig3, ax3 = plt.subplots()
    ax3.barh(features, importances, color='skyblue')
    ax3.set_xlabel("Importance")
    ax3.set_title("Feature Importance")
    st.pyplot(fig3)

except:
    st.warning("Feature importance not available for this model")

st.markdown("---")

# -----------------------------
# USER INPUT SECTION
# -----------------------------
st.subheader("🧾 Enter Your Details")

col3, col4 = st.columns(2)

with col3:
    sleep = st.slider("🛌 Sleep Hours", 0, 12, 6)
    exercise = st.slider("🏃 Exercise Hours", 0, 5, 1)

with col4:
    screen = st.slider("📱 Screen Time (hrs)", 0, 12, 5)
    bmi = st.number_input("⚖️ BMI", min_value=10.0, max_value=40.0, value=22.0)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔍 Predict Stress Level"):
    data = np.array([[sleep, screen, exercise, bmi]])

    result = model.predict(data)

    st.markdown("---")

    if result[0] == 1:
        st.error("⚠️ High Stress Level Detected")
        st.write("💡 Try reducing screen time, improving sleep, and exercising regularly.")
    else:
        st.success("✅ Low Stress Level")
        st.write("🎉 Great! Keep maintaining a healthy lifestyle.")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.caption("Built with Streamlit • Data Science Project")
