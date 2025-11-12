# file: fit_mapping.py
# Тут обучается модель. Можно поменять настройки модели и предсказваемые параметры.
# Выбранная модель (HistGradientBoostingRegressor) работает лучше всего из всех протестированных.
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor  
from sklearn.multioutput import MultiOutputRegressor
import joblib

CSV_PATH = "map_eps_R.csv"  # <-- путь к карте
SAVE_MODEL_PATH = "eps_R_model.joblib" # <-- куда сохранить модель
cols_x = ["h2_r","h2_i","h3_r","h3_i","h4_r","h4_i"] # <-- признаки
cols_y = ["R","eps_r","eps_i"] # <-- предсказываемые параметры
usecols = cols_x + cols_y

def to_float_series_strict(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    s = s.str.replace('"', '', regex=False).str.replace("'", "", regex=False)
    s = s.str.replace(" ", "", regex=False)
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")

# 1) Чтение и конвертация
df_raw = pd.read_csv(CSV_PATH, usecols=usecols, dtype=str)
df = pd.DataFrame({c: to_float_series_strict(df_raw[c]) for c in usecols}).dropna()

X = df[cols_x].values
Y = df[cols_y].values

# 2) Разбиение
Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, random_state=42)

# 3) Кандидаты моделей
models = {
    # "Linear": make_pipeline(StandardScaler(with_mean=True, with_std=True),
    #                         LinearRegression()),
    # "RidgeCV": make_pipeline(StandardScaler(with_mean=True, with_std=True),
    #                          RidgeCV(alphas=np.logspace(-6, 6, 25))),
    # "Poly2+RidgeCV": make_pipeline(
    #     StandardScaler(with_mean=True, with_std=True),
    #     PolynomialFeatures(degree=2, include_bias=False),
    #     RidgeCV(alphas=np.logspace(-6, 6, 25))
    # ),
    #"KNN": make_pipeline(StandardScaler(with_mean=True, with_std=True),
    #                     MultiOutputRegressor(KNeighborsRegressor(n_neighbors=5, weights="distance"))),
    "HistGBR": MultiOutputRegressor(
        HistGradientBoostingRegressor(loss='squared_error', quantile=None, learning_rate=0.05, max_iter=1000,
                                      max_leaf_nodes=127, max_depth=None, min_samples_leaf=50, l2_regularization=1e-3,
                                      max_features=1.0, max_bins=255, categorical_features='from_dtype',    
                                      monotonic_cst=None, interaction_cst=None, warm_start=False, early_stopping='auto',
                                      scoring='loss', validation_fraction=0.1, n_iter_no_change=20, tol=1e-07, verbose=0, random_state=42)
    ),
}

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def eval_model(name, pipe):
    pipe.fit(Xtr, Ytr)
    Yp = pipe.predict(Xte)
    r2_r = r2_score(Yte[:,0], Yp[:,0])
    r2_i = r2_score(Yte[:,1], Yp[:,1])
    mae_r = mean_absolute_error(Yte[:,0], Yp[:,0])
    mae_i = mean_absolute_error(Yte[:,1], Yp[:,1])
    rmse_r = rmse(Yte[:,0], Yp[:,0])
    rmse_i = rmse(Yte[:,1], Yp[:,1])
    return {
        "name": name,
        "pipe": pipe,
        "r2_r": r2_r, "r2_i": r2_i,
        "mae_r": mae_r, "mae_i": mae_i,
        "rmse_r": rmse_r, "rmse_i": rmse_i
    }

results = [eval_model(n, m) for n, m in models.items()]
results_sorted = sorted(results, key=lambda d: (d["r2_r"] + d["r2_i"]), reverse=True)

print("=== Модели (сорт. по сумме R^2) ===")
for r in results_sorted:
    print(f"{r['name']:>12s} | R2: ({r['r2_r']:.6f}, {r['r2_i']:.6f}) | "
          f"MAE: ({r['mae_r']:.6e}, {r['mae_i']:.6e}) | "
          f"RMSE: ({r['rmse_r']:.6e}, {r['rmse_i']:.6e})")

best = results_sorted[0]
print("\nЛучшая по R^2:", best["name"])

# 4) Выгрузка формулы для линейных моделей (если применимо)
def dump_linear_formula(pipe, feature_names):
    steps = getattr(pipe, "steps", None)
    if steps is None:
        return None
    scaler = None
    poly = None
    lr = None
    for name, obj in steps:
        if isinstance(obj, StandardScaler): scaler = obj
        if isinstance(obj, PolynomialFeatures): poly = obj
        if isinstance(obj, (LinearRegression, RidgeCV)): lr = obj
    if lr is None:
        return None
    X_names = feature_names
    if poly is not None:
        X_names = poly.get_feature_names_out(feature_names)
    coefs = getattr(lr, "coef_", None)  # shape (2, n_features)
    intercept = lr.intercept_           # shape (2,)
    return X_names, coefs, intercept

if best["name"] in ["Linear", "RidgeCV", "Poly2+RidgeCV"]:
    dumped = dump_linear_formula(best["pipe"], np.array(cols_x))
    if dumped is not None:
        feat_names, coefs, intercept = dumped
        coef_df = pd.DataFrame(coefs, columns=feat_names, index=["eps_r", "eps_i"])
        coef_df["intercept"] = intercept
        out = Path("best_linear_coeffs.csv")
        coef_df.to_csv(out, index=True)
        print(f"Коэффициенты сохранены в {out.resolve()}")
    else:
        print("Лучшая модель не линейна")

# 5) Сохраняем лучший пайплайн
joblib.dump(best["pipe"], SAVE_MODEL_PATH)
print("Пайплайн сохранён")