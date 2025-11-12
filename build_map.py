# file: build_map.py
# Тут рассичитывается карта откликов гармоник при варьировании комплексной диэлектрической проницаемости ε2
# Можно изменить теорию рассчета внутри цикла
import numpy as np
import pandas as pd
from pathlib import Path

# ===== ПАРАМЕТРЫ =====
#R   = 25e-9      
R_GRID = np.array([15e-9, 20e-9, 25e-9, 30e-9]) # радиус кривизны
H0  = 1.0e-9      # минимальный зазор
A   = 30e-9       # амплитуда осцилляции
phi = np.pi/4     # угол падения (рад)
Eps1 = 1.0        # диэл. прониц. суперстрата (обычно воздух)

# Сетка по ε2 = eps_r + i*eps_i
N = 2001
M = 1001
ReEps2 = np.linspace(-10.0, 10.0, N)
ImEps2 = np.linspace(0.0, 10.0, M)

# Фурье-дискретизация
K = 1024
n_list = np.array([2, 3, 4], dtype=int)  # нужные гармоники

OUT_CSV = "map_eps_R.csv"  # заголовок: R,eps_r,eps_i,h2_r,h2_i,h3_r,h3_i,h4_r,h4_i
# =====================

out_path = Path(OUT_CSV)
write_header = True

for R in R_GRID:
    # --- предвычисления, не зависящие от ε2 ---
    x = np.linspace(0.0, 2*np.pi, K, endpoint=False)
    g = R + H0 + A * (1.0 - np.cos(x))
    C = (R**3) / (4.0 * g**3)

    f_ref = 1.0 / (1.0 - C)
    F_ref = np.fft.fft(f_ref)                 # (K,)
    azn_ref = (4.0 * np.sin(phi)) * (F_ref[n_list] / K)  # (3,)

    kz1 = np.sqrt(Eps1) * np.cos(phi)
    sphi = np.sin(phi)

    for i, ReVal in enumerate(ReEps2):
        # вектор по Im(ε2) при фикс. Re(ε2)
        eps2 = ReVal + 1j * ImEps2                 # (M,)

        kz2 = np.sqrt(eps2 - Eps1*(np.sin(phi)**2))  # (M,)
        rp  = (eps2 / kz2 - Eps1 / kz1) / (eps2 / kz2 + Eps1 / kz1)
        pref = (1.0 + rp)**2 * sphi                 # (M,)
        beta = (eps2 - Eps1) / (eps2 + Eps1)        # (M,)

        denom = 1.0 - C[:, None] * beta[None, :]    # (K, M)
        f_mat = 1.0 / denom

        F_mat = np.fft.fft(f_mat, axis=0)           # (K, M)
        a_n = F_mat[n_list, :] / K                  # (3, M)

        azn = pref[None, :] * a_n                   # (3, M)
        ratio = azn / azn_ref[:, None]              # (3, M) — комплексные гармоники

        # Реальная и мнимая части нормированных гармоник
        h2_r = np.real(ratio[0]); h2_i = np.imag(ratio[0])
        h3_r = np.real(ratio[1]); h3_i = np.imag(ratio[1])
        h4_r = np.real(ratio[2]); h4_i = np.imag(ratio[2])

        block = pd.DataFrame({
            "R": np.full(M, R),
            "eps_r": np.full(M, ReVal),
            "eps_i": ImEps2,
            "h2_r": h2_r, "h2_i": h2_i,
            "h3_r": h3_r, "h3_i": h3_i,
            "h4_r": h4_r, "h4_i": h4_i,
        })

        block.to_csv(
            out_path,
            index=False,
            mode=("w" if write_header else "a"),
            header=write_header,
            float_format="%.10g",
        )
        write_header = False

        if (i % 100) == 0:
            print(f"[info] {i+1}/{N}  eps_r={ReVal:.6g}")

print(f"[ok] карта сохранена: {out_path.resolve()}")
