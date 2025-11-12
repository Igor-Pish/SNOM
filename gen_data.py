# Генерация синтетических данных s-SNOM (гармоники n=2,3,4) и сохранение в CSV:
# колонки: lam, H2_R, H2_I, H3_R, H3_I, H4_R, H4_I

import math
import numpy as np
import pandas as pd
import torch

# -----------------------------
# Параметры эксперимента
# -----------------------------
R    = 25e-9        # радиус кривизны, м
H0   = 1.0e-9       # минимальный зазор, м
A    = 30e-9        # амплитуда осцилляции, м
phi  = np.pi/4      # угол падения (рад)
Eps1 = 1.0          # диэл. константа суперстрата (воздух)
K    = 1024         # отсчетов по периоду для FFT (endpoint=False)

# -----------------------------
# Сетка по длине волны
# -----------------------------
lam_min  = 1e-6    # м
lam_max  = 120e-6   # м
df = pd.read_csv('SiO2_nk.csv')
f_df = df[(df['wl'] >= lam_min*1e6) & (df['wl'] <= lam_max*1e6)]
N_lambda = len(f_df['wl'])
# N_lambda = 1000
lam = np.linspace(lam_min, lam_max, N_lambda).astype(float)  # строго по возрастанию

# -----------------------------
# Истинная ε(λ) для генерации
# -----------------------------
def eps_true(lmbd: np.ndarray) -> np.ndarray:
    re = f_df['n'].to_numpy() ** 2 - f_df['k'].to_numpy() ** 2
    im = 2 * f_df['n'].to_numpy() * f_df['k'].to_numpy()
    print(f'Re = {re}, Im = {im}')
    # eps_inf = 5
    # w_p, gamma_p = 500, 150                  # Drude (см^-1)
    # A1, w_1, gamma_1 = 1200, 1000, 60        # Lorentz 1 (см^-1)
    # A2, w_2, gamma_2 = 500, 1800, 30         # Lorentz 2 (см^-1)
    # nu = 1e-2 / lmbd                         # волновое число в см^-1
    # drude   = w_p**2 / (nu**2 + 1j * gamma_p * nu)
    # lorentz1 = A1**2 / (w_1**2 - nu**2 - 1j * gamma_1 * nu)
    # lorentz2 = A2**2 / (w_2**2 - nu**2 - 1j * gamma_2 * nu)
    # eps = eps_inf * (1 - drude) + lorentz1 + lorentz2
    # re = eps.real
    # im = eps.imag
    return (re + 1j*im) * np.ones_like(lmbd, dtype=np.complex128)

# -----------------------------
# Реализация forward оператора
# -----------------------------
def make_forward_operator_from_script(
    R: float, H0: float, A: float, phi: float, Eps1: float = 1.0, K: int = 1024
):
    # x ∈ [0, 2π), endpoint=False
    x = (2*math.pi) * torch.arange(K, dtype=torch.float64) / K  # (K,)

    g = R + H0 + A * (1.0 - torch.cos(x))         # (K,)
    C = (R**3) / (4.0 * g**3)                     # (K,)
    f_ref = 1.0 / (1.0 - C)                       # (K,)
    F_ref = torch.fft.fft(f_ref)                  # (K,)
    sphi  = math.sin(phi)
    azn_ref = (4.0 * sphi) * (F_ref / K)          # (K,) комплексные опорные коэффициенты

    kz1 = math.sqrt(Eps1) * math.cos(phi)

    def fwd(eps_vec: torch.Tensor, lam_vec: torch.Tensor):
        """
        eps_vec: complex128, (N,)
        lam_vec: float64,   (N,) — не используется в формуле, передаётся для совместимости API
        Возврат: (H2, H3, H4) комплексные, (N,)
        """
        N = eps_vec.numel()
        eps = eps_vec

        kz2 = torch.sqrt(eps - Eps1*(math.sin(phi)**2))   # (N,)
        rp  = (eps / kz2 - Eps1 / kz1) / (eps / kz2 + Eps1 / kz1)
        pref = (1.0 + rp)**2 * sphi                       # (N,)

        beta = (eps - Eps1) / (eps + Eps1)                # (N,)

        C_mat    = C[:, None]                              # (K,1)
        beta_mat = beta[None, :]                           # (1,N)
        f_mat = 1.0 / (1.0 - C_mat * beta_mat)            # (K,N)

        F_mat = torch.fft.fft(f_mat, dim=0)               # (K,N)
        a_n   = F_mat / K                                  # (K,N)

        a2 = a_n[2, :]
        a3 = a_n[3, :]
        a4 = a_n[4, :]

        H2 = pref * a2 / azn_ref[2]
        H3 = pref * a3 / azn_ref[3]
        H4 = pref * a4 / azn_ref[4]
        return H2.to(torch.complex128), H3.to(torch.complex128), H4.to(torch.complex128)

    return fwd

# -----------------------------
# Генерация данных
# -----------------------------
def generate_and_save_csv(csv_path: str):
    # Истинная ε(λ)
    eps_np = eps_true(lam).astype(np.complex128)  # (N,)
    # В torch
    eps_t = torch.from_numpy(eps_np).to(torch.complex128)
    lam_t = torch.from_numpy(lam).to(torch.float64)

    # Оператор
    fwd = make_forward_operator_from_script(R=R, H0=H0, A=A, phi=phi, Eps1=Eps1, K=K)
    H2_t, H3_t, H4_t = fwd(eps_t, lam_t)  # (N,)

    H2 = H2_t.cpu().numpy()
    H3 = H3_t.cpu().numpy()
    H4 = H4_t.cpu().numpy()

    # Формируем массив для сохранения
    out = np.column_stack([
        lam,
        H2.real, H2.imag,
        H3.real, H3.imag,
        H4.real, H4.imag,
        eps_t.real, eps_t.imag
    ])

    header = "lam,H2_R,H2_I,H3_R,H3_I,H4_R,H4_I,eps_R,eps_I"
    np.savetxt(csv_path, out, delimiter=",", header=header, comments="", fmt="%.18e")
    print(f"Saved: {csv_path}  |  rows={out.shape[0]}")

# -----------------------------
# Точка входа
# -----------------------------
if __name__ == "__main__":
    generate_and_save_csv("snom_synthetic.csv")