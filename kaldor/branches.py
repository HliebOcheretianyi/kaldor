"""Продовження за параметром: рівноваги (Ньютон) і граничний цикл (стрільба)."""
import numpy as np
from scipy.integrate import solve_ivp
from .model import rhs, jac


def eq_branch(p, name, values, z0):
    """Продовження рівноваги за параметром name методом Ньютона з лінійним передиктором."""
    out = []
    z = np.asarray(z0, float)
    for v in values:
        q = p.with_(**{name: v})
        if len(out) >= 2:
            z = 2 * out[-1][1] - out[-2][1]
        for _ in range(50):
            dz = np.linalg.solve(jac(z, q), -rhs(0, z, q))
            z = z + dz
            if np.linalg.norm(dz) < 1e-12:
                break
        out.append((v, z.copy(), np.linalg.eigvals(jac(z, q))))
    return out


def _flow(z, T, q):
    s = solve_ivp(lambda t, w: rhs(t, w, q), (0, T), z, method="DOP853", rtol=1e-11, atol=1e-12)
    return s.y[:, -1]


def cycle_shoot(q, y0, T0, tol=1e-10):
    """Цикл через переріз x = 0 (x' > 0): невідомі (y0, T). Ньютон з різницевим якобіаном."""
    u = np.array([y0, T0])
    for _ in range(40):
        F = lambda u: _flow(np.array([0.0, u[0]]), u[1], q) - np.array([0.0, u[0]])
        F0 = F(u)
        J = np.empty((2, 2))
        for j in range(2):
            e = np.zeros(2); e[j] = 1e-7
            J[:, j] = (F(u + e) - F0) / 1e-7
        du = np.linalg.solve(J, -F0)
        u += du
        if np.linalg.norm(du) < tol:
            break
    return u


def cycle_branch(p, a_values, y0, T0):
    res = []
    for a in a_values:
        q = p.with_(a=a)
        y0, T0 = cycle_shoot(q, y0, T0)
        s = solve_ivp(lambda t, w: rhs(t, w, q), (0, T0), [0, y0], method="DOP853",
                      rtol=1e-10, atol=1e-12, dense_output=True)
        tt = np.linspace(0, T0, 4000)
        x = s.sol(tt)[0]
        res.append((a, x.max(), x.min(), T0, y0))
    return np.array(res)


def brute_extrema(p, a, t_end=400.0, t_cut=300.0, z0=(0.3, 0.0)):
    """Пряме моделювання: відкидаємо перехідний процес, шукаємо локальні екстремуми x."""
    q = p.with_(a=a)
    s = solve_ivp(lambda t, w: rhs(t, w, q), (0, t_end), z0, method="RK45",
                  rtol=1e-9, atol=1e-11, max_step=0.05)
    m = s.t > t_cut
    x = s.y[0, m]
    d = np.diff(x)
    i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0] + 1
    ext = x[i]
    return ext if len(ext) else np.array([x[-1]])
