# file: predict_and_plot.py
# Требования: numpy, pandas, matplotlib, joblib, scikit-learn
import os
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ================== НАСТРОЙКИ ==================
CSV_PATH   = "Spheroid.csv"                   # входной CSV с шапкой: lam,H2_R,H2_I,H3_R,H3_I,H4_R,H4_I
MODEL_PATH = "eps_R_model.joblib"             # обученная модель
OUT_CSV    = "preds.csv"                      # выходной CSV: lam, eps_r, eps_i
OUT_PNG    = "preds_plot.png"                 # изображение с кривыми eps_r(lam), eps_i(lam)
# ===============================================

# Конвертация строковых чисел с запятой/кавычками в float
def to_float_series_strict(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    s = s.str.replace('"', '', regex=False).str.replace("'", "", regex=False)
    s = s.str.replace(" ", "", regex=False)
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")

def main():
    # Проверки наличия входов
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Не найден входной CSV: {CSV_PATH}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Не найден файл модели: {MODEL_PATH}")

    # Чтение CSV как строк
    df_raw = pd.read_csv(CSV_PATH, dtype=str)

    # Ожидаем фиксированную шапку
    expected = ["lam","H2_R","H2_I","H3_R","H3_I","H4_R","H4_I"]
    missing = [c for c in expected if c not in df_raw.columns]
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки: {missing}. Найдено: {list(df_raw.columns)}")

    rename_map = {
        "lam": "lam",
        "H2_R": "h2_r", "H2_I": "h2_i",
        "H3_R": "h3_r", "H3_I": "h3_i",
        "H4_R": "h4_r", "H4_I": "h4_i",
    }
    df = df_raw.rename(columns=rename_map)

    # Конвертация числовых колонок
    num_cols = ["lam","h2_r","h2_i","h3_r","h3_i","h4_r","h4_i"]
    for c in num_cols:
        df[c] = to_float_series_strict(df[c])
    # Удаление строк с NaN во входах
    before = len(df)
    df = df.dropna(subset=num_cols)
    if len(df) < before:
        print(f"[info] отброшено строк из-за NaN: {before - len(df)}")
    # Важно: порядок признаков должен совпадать с обучением
    X_cols = ["h2_r","h2_i","h3_r","h3_i","h4_r","h4_i"]

    # Загрузка модели
    model = joblib.load(MODEL_PATH)

    # Предсказание
    X = df[X_cols].astype(np.float32).values
    Yp = model.predict(X)  # (N,2)
    R_pred_all = Yp[:, 0]
    df_out = pd.DataFrame({
        "lam": df["lam"].values,
        "eps_r": Yp[:, 1],
        "eps_i": Yp[:, 2],
        "R_pred": R_pred_all
    })
    R_median = float(np.median(R_pred_all))
    mad = float(np.median(np.abs(R_pred_all - R_median)))

    # Сортировка по длине волны
    df_out = df_out.sort_values("lam").reset_index(drop=True)

    # Сохранение результатов
    # df_out.to_csv(OUT_CSV, index=False, float_format="%.10g")
    # print(f"[ok] записан файл: {Path(OUT_CSV).resolve()} (строк: {len(df_out)})")
    inp = pd.read_csv(CSV_PATH)
    eps_r, eps_i = inp['eps_R'], inp['eps_I']

    # Построение графика
    print(f"[ok] R (медиана по рядам) = {R_median:.6g}  | MAD ≈ {mad:.3g}")
    plt.figure(figsize=(9, 5))
    plt.plot(df_out["lam"].values, df_out["eps_r"].values, label="pred_r", color='b')
    plt.plot(df_out["lam"].values, df_out["eps_i"].values, label="pred_i", color='r')
    plt.plot(df_out["lam"].values, eps_r, label="true_r", linestyle="--", color='b')
    plt.plot(df_out["lam"].values, eps_i, label="true_i", linestyle="--", color='r')
    plt.xlabel("lam")
    plt.ylabel("eps")
    plt.title(f"eps(lam)  |  R≈{R_median:.3e} м")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    #plt.savefig(OUT_PNG, dpi=150)
    #print(f"[ok] сохранён график: {Path(OUT_PNG).resolve()}")

    # Показ картинки (можно закомментировать на сервере/в batch-режиме)
    plt.show()

if __name__ == "__main__":
    main()