import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# Set title
st.title("💧 Water Potability Prediction Using XGBoost")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/ANNAMALAI JAYAKANTH/Downloads/water_potabilitys.csv")# File must be in same folder
    df = df.dropna()
    return df

df = load_data()

# Show data
if st.checkbox("🔍 Show Raw Dataset"):
    st.write(df.head())

# Preprocessing
X = df.drop('Potability', axis=1)
y = df['Potability'].astype('category')

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Train model
model = xgb.XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.success(f"✅ Model trained with {accuracy * 100:.2f}% accuracy!")

# Live Prediction
st.subheader("🧪 Test Water Sample")

input_vals = []
for col in X.columns:
    val = st.number_input(f"{col}:", value=0.0)
    input_vals.append(val)

if st.button("Predict Potability"):
    input_df = pd.DataFrame([input_vals], columns=X.columns)
    input_scaled = scaler.transform(input_df)
    pred = model.predict(input_scaled)[0]
    if pred == 1:
        st.success("💧 The Water is POTABLE (Safe to drink) ✅")
    else:
        st.error("🚱 The Water is NOT POTABLE (Unsafe to drink) ❌")

# Visualizations
st.subheader("📊 Visualizations")

if st.checkbox("📌 Feature Distributions"):
    fig, axs = plt.subplots(3, 3, figsize=(15, 10))
    for idx, col in enumerate(X.columns):
        ax = axs[idx // 3][idx % 3]
        sns.histplot(data=df, x=col, kde=True, hue='Potability', ax=ax)
    st.pyplot(fig)

if st.checkbox("📈 Feature Importance (XGBoost)"):
    importance = model.feature_importances_
    imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': importance}).sort_values(by='Importance', ascending=False)
    fig = plt.figure(figsize=(8, 6))
    sns.barplot(x='Importance', y='Feature', data=imp_df)
    st.pyplot(fig)

if st.checkbox("🧾 Classification Report"):
    st.text(classification_report(y_test, y_pred))

if st.checkbox("🔍 Confusion Matrix"):
    cm = confusion_matrix(y_test, y_pred)
    fig = plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    st.pyplot(fig)
