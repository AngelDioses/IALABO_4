# app.py (regresión)
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

st.set_page_config(page_title="ML Educación", layout="wide")

st.title("📊 Sistema de Machine Learning - Predicción de Notas Finales")

# --- Cargar resultados ---
results = pd.read_csv("results_summary.csv")  # Ahora debe contener MAE, RMSE, R2
y_test = joblib.load("y_test.pkl")
y_pred = joblib.load("y_pred.pkl")
best_model_name = joblib.load("best_model.pkl")

# --- Mostrar resumen ---
st.subheader("Resumen de métricas (Test y Cross Validation)")
st.dataframe(results)

# --- Métricas de regresión ---
st.subheader("Métricas del Mejor Modelo")
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

st.write(f"**MAE:** {mae:.2f}")
st.write(f"**RMSE:** {rmse:.2f}")
st.write(f"**R²:** {r2:.2f}")

# --- Gráfico de dispersión: valores reales vs predichos ---
st.subheader("Gráfico de Valores Reales vs Predichos")
fig, ax = plt.subplots(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # línea diagonal
plt.xlabel("Valores Reales")
plt.ylabel("Valores Predichos")
plt.title(f"{best_model_name} - Real vs Predicho")
st.pyplot(fig)

st.success(f"✅ El mejor modelo según R² fue: **{best_model_name}**")
