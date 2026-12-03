"""Власний адаптивний метод Дорманда--Прінса 5(4)."""
import numpy as np

C = np.array([0, 1/5, 3/10, 4/5, 8/9, 1, 1])
A = [[],
     [1/5],
     [3/40, 9/40],
     [44/45, -56/15, 32/9],
     [19372/6561, -25360/2187, 64448/6561, -212/729],
     [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
     [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]]
B5 = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0])
B4 = np.array([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])


def dopri(f, t_span, z0, rtol=1e-8, atol=1e-10, h0=1e-2, hmax=np.inf, t_eval=None):
    t, tend = t_span
    z = np.asarray(z0, float)
    h = h0
    T, Z = [t], [z.copy()]
    nfev, nrej = 0, 0
    k = [None] * 7
    k[0] = f(t, z); nfev += 1
    while t < tend:
        h = min(h, tend - t, hmax)
        for i in range(1, 7):
            k[i] = f(t + C[i] * h, z + h * sum(A[i][j] * k[j] for j in range(i)))
        nfev += 6
        z5 = z + h * sum(B5[i] * k[i] for i in range(7))
        z4 = z + h * sum(B4[i] * k[i] for i in range(7))
        sc = atol + rtol * np.maximum(abs(z), abs(z5))
        err = np.sqrt(np.mean(((z5 - z4) / sc) ** 2))
        if err <= 1:
            t += h; z = z5; k[0] = k[6]  # FSAL
            T.append(t); Z.append(z.copy())
        else:
            nrej += 1
        h *= min(5.0, max(0.2, 0.9 * (err + 1e-16) ** -0.2))
    T, Z = np.array(T), np.array(Z)
    if t_eval is not None:
        Z = np.column_stack([np.interp(t_eval, T, Z[:, i]) for i in range(Z.shape[1])])
        T = np.asarray(t_eval)
    return T, Z, {"nfev": nfev, "nrej": nrej, "nsteps": len(T) - 1}
