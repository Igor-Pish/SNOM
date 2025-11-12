# file: check.py
import pandas as pd
import numpy as np

CSV_PATH = "map_new.csv"   # <-- путь

# Колонки
cols_x = ["h2_r","h2_i","h3_r","h3_i","h4_r","h4_i"]
cols_x = ["h2_r","h2_i"]
cols_y = ["eps_r","eps_i"]
usecols = cols_x + cols_y

def to_float_series_strict(s: pd.Series) -> pd.Series:
    """
    Конвертация из строк вида '"0,8266"' или ' -10 ' в float.
    - удаляет кавычки и пробелы
    - заменяет запятую на точку
    - пустое/битое -> NaN
    """
    s = s.astype(str).str.strip()
    s = s.str.replace('"', '', regex=False).str.replace("'", "", regex=False)
    s = s.str.replace(" ", "", regex=False)
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")

# === Загрузка как строки и жёсткая конвертация ===
df_raw = pd.read_csv(CSV_PATH, usecols=usecols, dtype=str)

df = pd.DataFrame()
for c in usecols:
    df[c] = to_float_series_strict(df_raw[c])

# Санитарная чистка
if df[usecols].isna().any().any():
    n_nan = int(df[usecols].isna().any(axis=1).sum())
    print(f"[!] Предупреждение: после конвертации есть NaN в {n_nan} строках — отброшу их.")
    df = df.dropna(subset=usecols)

# === Проверка однозначности X -> Y ===
USE_DECIMALS = 6
Y_TOL_R   = 1e-9
Y_TOL_EPS = 10**(-USE_DECIMALS)

X_key = df[cols_x].round(USE_DECIMALS).astype(np.float64)
df_keyed = pd.concat([X_key.add_prefix("k_"), df[cols_y]], axis=1)

group_cols = [f"k_{c}" for c in cols_x]
g = df_keyed.groupby(group_cols, dropna=False, sort=False)

agg = g.agg(
    n_rows=("eps_r","size"),
    #R_min=("R","min"),   R_max=("R","max"),
    eps_r_min=("eps_r","min"), eps_r_max=("eps_r","max"),
    eps_i_min=("eps_i","min"), eps_i_max=("eps_i","max"),
)

conflicts = agg[
    (agg["n_rows"] >= 2) & (
        #(agg["R_max"]     - agg["R_min"]     > Y_TOL_R)   |
        (agg["eps_r_max"] - agg["eps_r_min"] > Y_TOL_EPS) |
        (agg["eps_i_max"] - agg["eps_i_min"] > Y_TOL_EPS)
)]

total_rows = len(df)
total_groups = len(agg)
multi_groups = int((agg["n_rows"] >= 2).sum())
conflict_groups = len(conflicts)

print("=== Проверка однозначности ===")
print(f"Строк всего:            {total_rows}")
print(f"Групп по X:             {total_groups}")
print(f"Групп с дубликатами X:  {multi_groups}")
print(f"Групп с КОНФЛИКТОМ Y:   {conflict_groups}")

if conflict_groups == 0:
    print("Вывод: при выбранном допуске X → Y однозначно (конфликтов не найдено).")
else:
    idx_conf = g.size().reset_index(name="n").merge(
        conflicts.reset_index()[group_cols], on=group_cols, how="inner"
    )
    rows_in_conflict_groups = int(idx_conf["n"].sum())
    print(f"Строк в конфликтных группах: ~{rows_in_conflict_groups} "
          f"({rows_in_conflict_groups/total_rows:.2%} от всех строк)")
    print("\nПримеры конфликтов (первые 5 групп):")
    show = conflicts.reset_index().head(5)
    show = show.rename(columns={f"k_{c}": c for c in cols_x})
    print(show.to_string(index=False))

# === индикативная оценка предсказуемости через KNN ===
try:
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import r2_score

    X = df[cols_x].values
    Y = df[cols_y].values

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.25, random_state=42
    )

    model = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        KNeighborsRegressor(n_neighbors=5, weights="distance")
    )
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)

    r2_eps_r = r2_score(Y_test[:,0], Y_pred[:,0])
    r2_eps_i = r2_score(Y_test[:,1], Y_pred[:,1])

    print("\n=== KNN (R^2) ===")
    print(f"R^2(eps_r | X): {r2_eps_r:.4f}")
    print(f"R^2(eps_i | X): {r2_eps_i:.4f}")
except Exception as e:
    print("\n[Пропуск KNN-оценки] scikit-learn не установлен или возникла ошибка:")
    print(e)
