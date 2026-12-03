"""Безрозмірна модель Калдора.

x' = a (tanh x - sigma x - y + g)
y' = tanh x - delta y

x -- відхилення доходу, y -- відхилення капіталу, g -- держвидатки (керування).
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Params:
    a: float = 3.0       # швидкість підстроювання доходу
    sigma: float = 0.5   # нахил заощаджень / нахил інвестицій
    delta: float = 1.2   # 1 + амортизація / чутливість інвестицій до капіталу

    def with_(self, **kw):
        return replace(self, **kw)


def rhs(t, z, p, g=0.0):
    x, y = z[0], z[1]
    th = np.tanh(x)
    return np.array([p.a * (th - p.sigma * x - y + g), th - p.delta * y])


def jac(z, p, kx=0.0, ky=0.0):
    """Якобіан; kx, ky -- коефіцієнти зворотного зв'язку g = -kx x - ky y."""
    s2 = 1.0 / np.cosh(z[0]) ** 2
    return np.array([[p.a * (s2 - p.sigma - kx), -p.a * (1 + ky)],
                     [s2, -p.delta]])


def equilibria(p):
    """Усі рівноваги: y = tanh(x)/delta, tanh(x)(1 - 1/delta) = sigma x."""
    pts = [np.zeros(2)]
    c = 1.0 - 1.0 / p.delta
    if c > p.sigma:  # нетривіальні рівноваги після вил
        xs = brentq(lambda x: c * np.tanh(x) / x - p.sigma, 1e-8, c / p.sigma + 1.0)
        for s in (1, -1):
            pts.append(np.array([s * xs, s * np.tanh(xs) / p.delta]))
    return pts


def hopf_a(p):
    b = 1 - p.sigma
    return p.delta / b if p.delta * b < 1 else np.nan


def hopf_omega(p):
    b = 1 - p.sigma
    return np.sqrt(p.delta * (1 - p.delta * b) / b)


def hopf_c1(p):
    """Re c1 нормальної форми (q1 = 1, <p,q> = 1); l1 = Re c1 / omega."""
    return -p.delta / (2 * (1 - p.sigma))


def amp_predicted(p):
    """Амплітуда x на циклі поблизу a_H: 2(1-sigma) sqrt((a-a_H)/delta)."""
    return 2 * (1 - p.sigma) * np.sqrt(max(p.a - hopf_a(p), 0.0) / p.delta)
