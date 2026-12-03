"""Демонстрація на захисті.
python demo.py --a 2        стійкий фокус
python demo.py --a 3        граничний цикл
python demo.py --a 3 --k 0.5     g = -k x
python demo.py --a 3 --pmp       оптимальне керування
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from kaldor import Params, rhs, hopf_a
from kaldor.control import pmp, k_star

ap = argparse.ArgumentParser()
ap.add_argument("--a", type=float, default=3.0)
ap.add_argument("--sigma", type=float, default=0.5)
ap.add_argument("--delta", type=float, default=1.2)
ap.add_argument("--k", type=float, default=0.0)
ap.add_argument("--pmp", action="store_true")
ap.add_argument("--T", type=float, default=40.0)
A = ap.parse_args()
p = Params(A.a, A.sigma, A.delta)
print(f"a_H = {hopf_a(p):.4f},  k* = {k_star(p):.4f}")
z0 = [1.0, 0.3]
s = solve_ivp(lambda t, z: rhs(t, z, p), (0, A.T), z0, max_step=0.02)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot(*s.y, c="0.6", label="g = 0"); ax[1].plot(s.t, s.y[0], c="0.6")
if A.k:
    s2 = solve_ivp(lambda t, z: rhs(t, z, p, -A.k * z[0]), (0, A.T), z0, max_step=0.02)
    ax[0].plot(*s2.y, "C0", label=f"g = -{A.k} x"); ax[1].plot(s2.t, s2.y[0], "C0")
if A.pmp:
    _, t, W, G = pmp(p, z0, 20.0)
    ax[0].plot(W[0], W[1], "C3", label="ПМП"); ax[1].plot(t, W[0], "C3")
xs = np.linspace(-2, 2, 300)
ax[0].plot(xs, np.tanh(xs) - p.sigma * xs, "C0:", xs, np.tanh(xs) / p.delta, "C1:")
ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].legend(); ax[1].set_xlabel("t"); ax[1].set_ylabel("x")
fig.suptitle(f"a={p.a}, sigma={p.sigma}, delta={p.delta}")
plt.show()
