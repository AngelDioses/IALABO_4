# student_ml_pipeline_reg.py
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1) Cargar dataset
df = pd.read_csv('student-por.csv', sep=',')

# 2) Variable objetivo (nota final)
y = df['G3']

# 3) Features
features = ['school','sex','age','address','famsize','Medu','Fedu',
            'studytime','failures','absences','G1','G2']
X = df[features].copy()

# 4) Partición 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 5) Preprocesamiento
cat_features = ['school','sex','address','famsize']
num_features = ['age','Medu','Fedu','studytime','failures','absences','G1','G2']
preprocessor = ColumnTransformer([
    ('onehot', OneHotEncoder(handle_unknown='ignore'), cat_features),
    ('scale', StandardScaler(), num_features)
])

# 6) Modelos de regresión
models = {
    'LinearRegression': LinearRegression(),
    'DecisionTree': DecisionTreeRegressor(random_state=42),
    'RandomForest': RandomForestRegressor(random_state=42),
    'XGBoost': xgb.XGBRegressor(random_state=42, objective='reg:squarederror')
}

# 7) Validación cruzada (KFold en lugar de StratifiedKFold)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

results = []
predictions_dict = {}

for name, model in models.items():
    pipe = Pipeline([('pre', preprocessor), ('reg', model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    
    # Métricas
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    results.append({
        'model': name,
        'test_MAE': round(mae,4),
        'test_RMSE': round(rmse,4),
        'test_R2': round(r2,4)
    })
    predictions_dict[name] = preds

results_df = pd.DataFrame(results).sort_values('test_R2', ascending=False).reset_index(drop=True)

print("=== Resumen de métricas (test) ===")
print(results_df.to_string(index=False))

# Reporte del mejor modelo
best_model_name = results_df.iloc[0]['model']
print(f"\nMejor modelo por R²: {best_model_name}")
best_preds = predictions_dict[best_model_name]

print("\nEjemplo de predicciones reales vs estimadas:")
comparison = pd.DataFrame({'Real': y_test.values, 'Predicho': best_preds}).head(10)
print(comparison)

# --- Guardar resultados para la interfaz ---
results_df.to_csv("results_summary_reg.csv", index=False)
joblib.dump(y_test, "y_test_reg.pkl")
joblib.dump(best_preds, "y_pred_reg.pkl")
joblib.dump(best_model_name, "best_model_reg.pkl")
