"""Спектр показників Ляпунова (Беннетін, ортогоналізація Грама--Шмідта)."""
import numpy as np
from .ode import dopri
from .model import rhs, jac


def gram_schmidt(V):
    Q = np.zeros_like(V); r = np.zeros(V.shape[1])
    for j in range(V.shape[1]):
        v = V[:, j].copy()
        for i in range(j):
            v -= (Q[:, i] @ V[:, j]) * Q[:, i]
        r[j] = np.linalg.norm(v); Q[:, j] = v / r[j]
    return Q, r


def spectrum(p, z0, t_total=2000.0, dt=1.0, t_skip=200.0, feedback=(0.0, 0.0)):
    kx, ky = feedback
    def f(t, w):
        z, V = w[:2], w[2:].reshape(2, 2)
        g = -kx * z[0] - ky * z[1]
        return np.concatenate([rhs(t, z, p, g), (jac(z, p, kx, ky) @ V).ravel()])
    w = np.concatenate([z0, np.eye(2).ravel()])
    S = np.zeros(2); t = 0.0; n = 0
    while t < t_total:
        _, W, _ = dopri(f, (t, t + dt), w, rtol=1e-9, atol=1e-11)
        w = W[-1]
        Q, r = gram_schmidt(w[2:].reshape(2, 2))
        w[2:] = Q.ravel()
        t += dt
        if t > t_skip:
            S += np.log(r); n += 1
    return S / (n * dt)
