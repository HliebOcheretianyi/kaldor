import numpy as np
import pytest
from scipy.integrate import solve_ivp
from kaldor import Params, rhs, jac, equilibria, hopf_a, hopf_omega, amp_predicted
from kaldor.ode import dopri
from kaldor.branches import cycle_shoot, eq_branch
from kaldor.lyap import spectrum, gram_schmidt
from kaldor.control import k_star

P = Params()


def test_jacobian_fd():
    z = np.array([0.7, -0.2]); h = 1e-6
    J = np.column_stack([(rhs(0, z + h * e, P) - rhs(0, z - h * e, P)) / (2 * h) for e in np.eye(2)])
    assert np.allclose(J, jac(z, P), atol=1e-7)


def test_hopf_point():
    q = P.with_(a=hopf_a(P))
    ev = np.linalg.eigvals(jac(np.zeros(2), q))
    assert abs(ev.real).max() < 1e-12
    assert np.isclose(abs(ev.imag).max(), hopf_omega(P))


def test_pitchfork_equilibria():
    q = Params(a=1.0, sigma=0.2, delta=1.5)
    E = equilibria(q)
    assert len(E) == 3
    for e in E:
        assert np.linalg.norm(rhs(0, e, q)) < 1e-10
    assert len(equilibria(q.with_(sigma=0.4))) == 1


def test_dopri_vs_exact():
    T, Z, _ = dopri(lambda t, z: np.array([z[1], -z[0]]), (0, 10), [1.0, 0.0], rtol=1e-10, atol=1e-12)
    assert abs(Z[-1, 0] - np.cos(10)) < 1e-8


def test_dopri_vs_scipy():
    _, Z, _ = dopri(lambda t, z: rhs(t, z, P), (0, 20), [0.5, 0.0], rtol=1e-10, atol=1e-12)
    s = solve_ivp(lambda t, z: rhs(t, z, P), (0, 20), [0.5, 0.0], method="DOP853", rtol=1e-12, atol=1e-13)
    assert np.allclose(Z[-1], s.y[:, -1], atol=1e-7)


def test_amplitude_near_hopf():
    q = P.with_(a=2.45)
    y0, T = cycle_shoot(q, -0.1, 6.4)
    s = solve_ivp(lambda t, z: rhs(t, z, q), (0, T), [0, y0], rtol=1e-11, atol=1e-12, max_step=T / 2000)
    A = (s.y[0].max() - s.y[0].min()) / 2
    assert abs(A - amp_predicted(q)) / amp_predicted(q) < 0.02


def test_gram_schmidt():
    Q, r = gram_schmidt(np.array([[2.0, 1.0], [0.0, 3.0]]))
    assert np.allclose(Q.T @ Q, np.eye(2)) and np.allclose(np.prod(r), 6.0)


def test_lyapunov_sum_equals_trace_at_focus():
    q = P.with_(a=2.0)
    L = spectrum(q, np.array([0.3, 0.0]), t_total=400, t_skip=100)
    assert np.isclose(L.sum(), np.trace(jac(np.zeros(2), q)), atol=1e-3)


@pytest.mark.parametrize("k,stable", [(k_star(P) + 0.05, True), (k_star(P) - 0.05, False)])
def test_feedback_threshold(k, stable):
    ev = np.linalg.eigvals(jac(np.zeros(2), P, kx=k))
    assert (ev.real.max() < 0) == stable
