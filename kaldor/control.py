"""Керування держвидатками: зворотний зв'язок і оптимальне керування (ПМП)."""
import numpy as np
from scipy.integrate import solve_ivp, solve_bvp, trapezoid
from .model import rhs


def k_star(p):
    """Поріг для g = -k x: k > 1 - sigma - delta/a (локально і глобально)."""
    return 1 - p.sigma - p.delta / p.a


def simulate_feedback(p, z0, T, kx=0.0, ky=0.0, gmax=np.inf, n=2001):
    g = lambda z: np.clip(-kx * z[0] - ky * z[1], -gmax, gmax)
    t = np.linspace(0, T, n)
    s = solve_ivp(lambda t, z: rhs(t, z, p, g(z)), (0, T), z0, t_eval=t, rtol=1e-9, atol=1e-11)
    G = np.array([g(z) for z in s.y.T])
    return s.t, s.y, G


def cost(t, x, g, c, r):
    return 0.5 * trapezoid(np.exp(-r * t) * (x ** 2 + c * g ** 2), t)


def pmp(p, z0, T, c=0.5, r=0.05, gmax=1.0, guess=None, n=400):
    """max  -J,  J = 1/2 int e^{-rt}(x^2 + c g^2) dt,  |g| <= gmax.
    Гамільтоніан у поточних цінах: H = -(x^2 + c g^2)/2 + l1 a(tanh x - sigma x - y + g) + l2(tanh x - delta y).
    g* = clip(a l1 / c),  l' = r l - dH/dz,  l(T) = 0."""
    a, s, d = p.a, p.sigma, p.delta

    def gstar(l1):
        return np.clip(a * l1 / c, -gmax, gmax)

    def f(t, w):
        x, y, l1, l2 = w
        sech2 = 1 / np.cosh(x) ** 2
        g = gstar(l1)
        return np.vstack([a * (np.tanh(x) - s * x - y + g),
                          np.tanh(x) - d * y,
                          r * l1 + x - l1 * a * (sech2 - s) - l2 * sech2,
                          r * l2 + a * l1 + d * l2])

    def bc(wa, wb):
        return np.array([wa[0] - z0[0], wa[1] - z0[1], wb[2], wb[3]])

    t = np.linspace(0, T, n)
    w = np.zeros((4, n))
    if guess is None:
        tt, Z, _ = simulate_feedback(p, z0, T, kx=1.0, n=n)
        w[:2] = Z
    else:
        w[:] = guess
    sol = solve_bvp(f, bc, t, w, tol=1e-6, max_nodes=200000)
    tt = np.linspace(0, T, 4001)
    W = sol.sol(tt)
    G = gstar(W[2])
    return sol, tt, W, G
