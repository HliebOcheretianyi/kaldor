"""Відтворює всі рисунки і figures/results.json.  Запуск: python make_figures.py"""
import json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from kaldor import Params, rhs, jac, equilibria, hopf_a, hopf_omega, hopf_c1, amp_predicted
from kaldor.ode import dopri
from kaldor.branches import eq_branch, cycle_branch, brute_extrema, cycle_shoot
from kaldor.lyap import spectrum
from kaldor.control import k_star, simulate_feedback, cost, pmp

plt.rcParams.update({"font.size": 10, "figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
OUT = "figures/"
R = {}
P = Params()             # базовий режим Хопфа: sigma=0.5, delta=1.2
PP = Params(a=1.0, sigma=0.2, delta=1.5)   # режим вил


def save(fig, name):
    fig.savefig(OUT + name + ".pdf"); fig.savefig(OUT + name + ".png", dpi=150); plt.close(fig)


def traj(q, z0, T, g=lambda z: 0.0, n=4000):
    s = solve_ivp(lambda t, z: rhs(t, z, q, g(z)), (0, T), z0, t_eval=np.linspace(0, T, n),
                  rtol=1e-9, atol=1e-11)
    return s.y


def portrait(ax, q, lim=(-2.5, 2.5, -1.2, 1.2), title=""):
    X, Y = np.meshgrid(np.linspace(*lim[:2], 30), np.linspace(*lim[2:], 30))
    U, V = rhs(0, np.array([X, Y]), q)
    ax.streamplot(X, Y, U, V, color="0.75", density=1.0, linewidth=.6, arrowsize=.7)
    xs = np.linspace(*lim[:2], 400)
    ax.plot(xs, np.tanh(xs) - q.sigma * xs, "C0", lw=1.2, label=r"$\dot x=0$")
    ax.plot(xs, np.tanh(xs) / q.delta, "C1", lw=1.2, label=r"$\dot y=0$")
    for e in equilibria(q):
        st = np.all(np.linalg.eigvals(jac(e, q)).real < 0)
        ax.plot(*e, "o", ms=6, mfc="k" if st else "w", mec="k", zorder=5)
    ax.set_xlim(lim[:2]); ax.set_ylim(lim[2:]); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.set_title(title)


t0 = time.time()
# ---------------------------------------------------------------- аналітика
R["base"] = dict(a=P.a, sigma=P.sigma, delta=P.delta)
R["a_H"] = hopf_a(P); R["omega_H"] = hopf_omega(P); R["T_H"] = 2 * np.pi / hopf_omega(P)
R["Re_c1"] = hopf_c1(P); R["l1"] = hopf_c1(P) / hopf_omega(P)

# ---------------------------------------------------------------- фазові портрети (Хопф)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, a in enumerate([2.0, 3.0]):
    q = P.with_(a=a)
    portrait(ax[i], q, title=f"$a={a}$" + (" (стійкий фокус)" if a < R["a_H"] else " (граничний цикл)"))
    for z0 in ([2.0, 1.0], [0.05, 0.0]):
        Z = traj(q, z0, 60)
        ax[i].plot(*Z, "k", lw=.8)
ax[0].legend(loc="lower right")
save(fig, "phase_hopf")

# ---------------------------------------------------------------- режим вил: сепаратриси
fig, ax = plt.subplots(figsize=(5.5, 4.2))
portrait(ax, PP, lim=(-3, 3, -1, 1), title=r"$\sigma=0.2,\ \delta=1.5,\ a=1$")
J0 = jac(np.zeros(2), PP); ev, V = np.linalg.eig(J0); ev, V = ev.real, V.real
vs, vu = V[:, np.argmin(ev)], V[:, np.argmax(ev)]
for sgn in (1, -1):
    ev_out = lambda t, z: abs(z[0]) - 3.2
    ev_out.terminal = True
    s = solve_ivp(lambda t, z: -rhs(t, z, PP), (0, 60), sgn * 1e-5 * vs, rtol=1e-10, atol=1e-12,
                  events=ev_out, max_step=0.05)
    ax.plot(*s.y, "C3", lw=1.6)
    Z = traj(PP, sgn * 1e-5 * vu, 80)
    ax.plot(*Z, "C2", lw=1.6)
ax.plot([], [], "C3", label="стійка сепаратриса"); ax.plot([], [], "C2", label="нестійка")
ax.legend(loc="lower right", fontsize=8)
save(fig, "phase_pitch")
R["pitch_eq"] = [list(map(float, e)) for e in equilibria(PP)]
R["pitch_saddle_eigs"] = sorted(map(float, ev))

# ---------------------------------------------------------------- біфуркаційна діаграма за a
a_eq = np.linspace(0.5, 6, 120)
br = eq_branch(P, "a", a_eq, [0, 0])
a_cyc = np.concatenate([R["a_H"] + np.geomspace(1e-3, .5, 25), np.linspace(2.95, 6, 40)])
y0, T0 = -0.03, R["T_H"]
cyc = cycle_branch(P, a_cyc, y0, T0)
a_bf = np.linspace(1.5, 6, 46)
bf = [(a, e) for a in a_bf for e in brute_extrema(P, a, t_end=1200, t_cut=1000)]
fig, ax = plt.subplots(figsize=(6.5, 4))
st = a_eq < R["a_H"]
ax.plot(a_eq[st], 0 * a_eq[st], "k", lw=1.5, label="стійка рівновага")
ax.plot(a_eq[~st], 0 * a_eq[~st], "k--", lw=1.2, label="нестійка рівновага")
ax.plot(cyc[:, 0], cyc[:, 1], "C0", lw=1.5, label="цикл (продовження)")
ax.plot(cyc[:, 0], cyc[:, 2], "C0", lw=1.5)
bfa = np.array(bf)
ax.plot(bfa[:, 0], bfa[:, 1], ".", c="C3", ms=3, label="екстремуми (пряме моделювання)")
ax.axvline(R["a_H"], c="0.5", ls=":", lw=1)
ax.set_xlabel("$a$"); ax.set_ylabel("$x$"); ax.legend(fontsize=8)
save(fig, "bif_a")
R["eq_branch_check"] = float(max(abs(z).max() for _, z, _ in br))
R["cycle_T_at_aH"] = float(cyc[0, 3])

# ---------------------------------------------------------------- амплітуда vs теорія
eps = a_cyc - R["a_H"]
A_num = (cyc[:, 1] - cyc[:, 2]) / 2
A_th = np.array([amp_predicted(P.with_(a=a)) for a in a_cyc])
m = eps < 0.2
slope = np.polyfit(np.log(eps[m]), np.log(A_num[m]), 1)[0]
i25 = np.argmin(abs(a_cyc - 2.5))
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.loglog(eps, A_num, "o", ms=3, label="чисельно")
ax.loglog(eps, A_th, "k-", lw=1, label=r"$2(1-\sigma)\sqrt{(a-a_H)/\delta}$")
ax.set_xlabel("$a-a_H$"); ax.set_ylabel("амплітуда $x$"); ax.legend()
save(fig, "amplitude")
R["amp_slope"] = float(slope)
R["amp_a"] = float(a_cyc[i25]); R["amp_num"] = float(A_num[i25]); R["amp_th"] = float(A_th[i25])
R["amp_relerr"] = float(abs(A_num[i25] - A_th[i25]) / A_th[i25])
R["cycle_a3"] = dict(xmax=float(np.interp(3.0, cyc[:, 0], cyc[:, 1])),
                     T=float(np.interp(3.0, cyc[:, 0], cyc[:, 3])))

# ---------------------------------------------------------------- вила за sigma
sg = np.linspace(0.6, 0.02, 200)
eq_triv = [(v, z) for v, z, _ in eq_branch(PP, "sigma", sg, [0, 0])]
sp_ = np.linspace(0.33, 0.02, 150)
start = equilibria(PP.with_(sigma=0.33))[1]
eq_up = eq_branch(PP, "sigma", sp_, start)
fig, ax = plt.subplots(figsize=(5.5, 3.8))
sP = 1 - 1 / PP.delta
ax.plot(sg[sg > sP], 0 * sg[sg > sP], "k", lw=1.5)
ax.plot(sg[sg <= sP], 0 * sg[sg <= sP], "k--", lw=1.2)
xs = np.array([z[0] for _, z, _ in eq_up])
stab = np.array([np.all(e.real < 0) for _, _, e in eq_up])
ax.plot(sp_[stab], xs[stab], "C0", lw=1.5); ax.plot(sp_[stab], -xs[stab], "C0", lw=1.5)
ax.plot(sp_[~stab], xs[~stab], "C0--", lw=1.2); ax.plot(sp_[~stab], -xs[~stab], "C0--", lw=1.2)
ax.axvline(sP, c="0.5", ls=":")
ax.set_ylim(-5, 5); ax.set_xlim(0, 0.6)
ax.set_xlabel(r"$\sigma$"); ax.set_ylabel("$x^*$"); ax.set_title(r"$\delta=1.5,\ a=1$")
save(fig, "bif_sigma")
R["sigma_P"] = sP

# ---------------------------------------------------------------- двопараметрична діаграма (sigma, a)
d = PP.delta
s1 = np.linspace(sP, 0.95, 200)
s2 = np.linspace(0.005, sP - 2e-3, 200)
aH2 = []
for s in s2:
    e = equilibria(PP.with_(sigma=s))[1]
    h = 1 / np.cosh(e[0]) ** 2
    aH2.append(d / (h - s) if h > s else np.nan)
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(s1, d / (1 - s1), "C0", label=r"Хопф у $O$: $a=\delta/(1-\sigma)$")
ax.plot(s2, aH2, "C2", label=r"Хопф у $E_\pm$")
ax.axvline(sP, c="C3", label=r"вила: $\sigma=1-1/\delta$")
ax.plot(sP, d ** 2, "ks", ms=5, label=r"BT: $(1-1/\delta,\ \delta^2)$")
ax.set_ylim(0, 12); ax.set_xlim(0, 0.95)
ax.text(0.7, 1.5, "O стійка"); ax.text(0.65, 9, "цикл"); ax.text(0.03, 1, r"$E_\pm$ стійкі")
ax.set_xlabel(r"$\sigma$"); ax.set_ylabel("$a$"); ax.legend(fontsize=8, loc="upper left")
save(fig, "two_param")

# ---------------------------------------------------------------- жорсткість
stiff = []
for a in [3, 30, 300, 1000, 3000]:
    q = P.with_(a=a)
    Tend = 50.0
    _, Z, info = dopri(lambda t, z: rhs(t, z, q), (0, Tend), [0.5, 0.0], rtol=1e-6, atol=1e-9)
    r45 = solve_ivp(lambda t, z: rhs(t, z, q), (0, Tend), [0.5, 0.0], method="RK45", rtol=1e-6, atol=1e-9)
    rad = solve_ivp(lambda t, z: rhs(t, z, q), (0, Tend), [0.5, 0.0], method="Radau", rtol=1e-6, atol=1e-9)
    lam = [np.linalg.eigvals(jac(z, q)) for z in Z[::5]]
    ratio = max(abs(l).max() / max(abs(l).min(), 1e-12) for l in lam if np.all(np.isreal(l)) and abs(l).min() > 1e-3) if any(np.all(np.isreal(l)) for l in lam) else 1.0
    stiff.append(dict(a=a, dopri_nfev=info["nfev"], dopri_rej=info["nrej"], rk45_nfev=int(r45.nfev),
                      radau_nfev=int(rad.nfev), radau_njev=int(rad.njev), ratio=float(ratio),
                      diff=float(abs(r45.y[:, -1] - rad.y[:, -1]).max())))
R["stiffness"] = stiff
q = P.with_(a=100)
Z = traj(q, [0.5, 0], 30, n=6000)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
portrait(ax[0], q, lim=(-2.5, 2.5, -1, 1), title="$a=100$: релаксаційний цикл")
ax[0].plot(*Z, "k", lw=1)
ax[1].plot(np.linspace(0, 30, 6000), Z[0], "k", lw=1); ax[1].set_xlabel(r"$\tau$"); ax[1].set_ylabel("$x$")
save(fig, "relax")

# ---------------------------------------------------------------- спектр Ляпунова
R["lyap"] = {}
for name, q, fb in [("a=2", P.with_(a=2.0), (0, 0)), ("a=3", P, (0, 0)),
                    ("a=3, g=-1.0x", P, (1.0, 0)), ("a=3, g=-1.0y", P, (0, 1.0))]:
    L = spectrum(q, np.array([0.5, 0.0]), t_total=1500, t_skip=200, feedback=fb)
    R["lyap"][name] = list(map(float, L))

# ---------------------------------------------------------------- зворотний зв'язок
R["k_star"] = k_star(P)
z0 = np.array([1.0, 0.3])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, c in [(0.0, "0.6"), (0.2, "C0"), (0.5, "C2")]:
    t, Z, _ = simulate_feedback(P, z0, 40, kx=k)
    ax[0].plot(t, Z[0], c=c, lw=1.2, label=f"$k_x={k}$")
for k, c in [(0.0, "0.6"), (1.0, "C1"), (3.0, "C3")]:
    t, Z, _ = simulate_feedback(P, z0, 40, ky=k)
    ax[1].plot(t, Z[0], c=c, lw=1.2, label=f"$k_y={k}$")
ax[0].set_title(r"$g=-k_x x$ ($k^*=%.2f$)" % R["k_star"]); ax[1].set_title(r"$g=-k_y y$")
for A_ in ax: A_.set_xlabel(r"$\tau$"); A_.set_ylabel("$x$"); A_.legend(fontsize=8)
save(fig, "feedback")

# ---------------------------------------------------------------- оптимальне керування
c, r, gmax, T = 0.5, 0.05, 1.0, 20.0
qc = P
yc, Tc = cycle_shoot(qc, -0.5, 6.0)
s = solve_ivp(lambda t, z: rhs(t, z, qc), (0, Tc), [0, yc], dense_output=True, rtol=1e-10, atol=1e-12)
tt = np.linspace(0, Tc, 2000); Zc = s.sol(tt)
z0 = Zc[:, np.argmax(Zc[0])]
R["pmp_setup"] = dict(c=c, r=r, gmax=gmax, T=T, z0=list(map(float, z0)))
J = lambda k: cost(*(lambda t, Z, G: (t, Z[0], G))(*simulate_feedback(qc, z0, T, kx=k, gmax=gmax, n=4001)), c, r)
J0_ = J(0.0)
best = minimize_scalar(J, bounds=(0, 5), method="bounded", options={"xatol": 1e-4})
sol, tp, W, G = pmp(qc, z0, T, c=c, r=r, gmax=gmax)
Jp = cost(tp, W[0], G, c, r)
R["J_none"] = float(J0_); R["J_prop"] = float(best.fun); R["k_best"] = float(best.x)
R["J_pmp"] = float(Jp); R["pmp_status"] = int(sol.status); R["pmp_nodes"] = int(sol.x.size)
R["pmp_gain"] = float(1 - Jp / best.fun)
R["pmp_sat_time"] = float(np.mean(abs(G) >= gmax - 1e-6) * T)
# перевірка: H_g = 0 там, де обмеження не активне
tk, Zk, Gk = simulate_feedback(qc, z0, T, kx=best.x, gmax=gmax, n=4001)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
t, Z, _ = simulate_feedback(qc, z0, T, n=4001)
ax[0].plot(t, Z[0], c="0.6", label="$g=0$")
ax[0].plot(tk, Zk[0], "C0", label=f"$g=-{best.x:.2f}x$")
ax[0].plot(tp, W[0], "C3", label="ПМП")
ax[0].set_ylabel("$x$")
ax[1].plot(tk, Gk, "C0"); ax[1].plot(tp, G, "C3"); ax[1].set_ylabel("$g$")
ax[2].plot(tp, W[2], "C3", label=r"$\lambda_1$"); ax[2].plot(tp, W[3], "C3--", label=r"$\lambda_2$")
for A_ in ax: A_.set_xlabel(r"$\tau$")
ax[0].legend(fontsize=8); ax[2].legend(fontsize=8)
save(fig, "pmp")
fig, ax = plt.subplots(figsize=(5, 4))
portrait(ax, qc, lim=(-1.5, 1.5, -0.8, 0.8))
ax.plot(*Z, c="0.5", lw=1); ax.plot(Zk[0], Zk[1], "C0", lw=1.3); ax.plot(W[0], W[1], "C3", lw=1.6)
save(fig, "pmp_phase")

# чутливість J* (логарифмічна, центральні різниці 1%)
sens = {}
guess = sol.sol(np.linspace(0, T, 400))
for name in ["a", "sigma", "delta"]:
    v = getattr(qc, name); h = 0.01 * v
    Jpm = []
    for vv in (v + h, v - h):
        q2 = qc.with_(**{name: vv})
        s2, t2, W2, G2 = pmp(q2, z0, T, c=c, r=r, gmax=gmax, guess=guess)
        Jpm.append(cost(t2, W2[0], G2, c, r))
    sens[name] = float((Jpm[0] - Jpm[1]) / (2 * h) * v / Jp)
R["sensitivity"] = sens
R["runtime_s"] = round(time.time() - t0, 1)
json.dump(R, open(OUT + "results.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))
