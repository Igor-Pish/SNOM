# file: validate_mapping.py
# Валидация обученной модели с кросс-валидацией KFold
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

CSV_PATH = "PointDipoleModelData.xlsx - Sheet1.csv"  # <-- путь к карте
MODEL_PATH = "best_mapping_pipeline.joblib"  # <-- путь к сохранённой модели
cols_x = ["h2_r","h2_i","h3_r","h3_i","h4_r","h4_i"] # <-- признаки
cols_y = ["R","eps_r","eps_i"] # <-- предсказываемые параметры
usecols = cols_x + cols_y

def to_float_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.replace('"','',regex=False).str.replace("'","",regex=False)
    s = s.str.replace(" ","",regex=False).str.replace(",",".",regex=False)
    return pd.to_numeric(s, errors="coerce")

df_raw = pd.read_csv(CSV_PATH, usecols=usecols, dtype=str)
df = pd.DataFrame({c: to_float_series(df_raw[c]) for c in usecols}).dropna().astype(np.float32)

X, Y = df[cols_x].values, df[cols_y].values

model = joblib.load(MODEL_PATH)

def rmse(y_true, y_pred): 
    return (np.mean((y_true-y_pred)**2))**0.5

kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []
for tr, te in kf.split(X):
    model.fit(X[tr], Y[tr])
    Yp = model.predict(X[te])
    scores.append({
        "r2_r": r2_score(Y[te,0], Yp[:,0]),
        "r2_i": r2_score(Y[te,1], Yp[:,1]),
        "mae_r": mean_absolute_error(Y[te,0], Yp[:,0]),
        "mae_i": mean_absolute_error(Y[te,1], Yp[:,1]),
        "rmse_r": rmse(Y[te,0], Yp[:,0]),
        "rmse_i": rmse(Y[te,1], Yp[:,1]),
    })

print(pd.DataFrame(scores).agg(['mean','std']))