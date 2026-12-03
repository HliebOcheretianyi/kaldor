"""Символьна перевірка формул звіту (sympy)."""
import random
import sympy as sp

a, s, d, x, y, g, k = sp.symbols("a sigma delta x y g k", real=True)
f = sp.Matrix([a * (sp.tanh(x) - s * x - y + g), sp.tanh(x) - d * y])
J0 = f.jacobian([x, y]).subs({x: 0, y: 0, g: 0})
print("J(0) =", J0)
print("tr =", sp.simplify(J0.trace()), "  det =", sp.factor(J0.det()))
aH = d / (1 - s)
print("tr(a_H) =", sp.simplify(J0.trace().subs(a, aH)))
print("omega^2 =", sp.factor(sp.simplify(J0.det().subs(a, aH))))
print("dRe(lambda)/da =", sp.diff(J0.trace() / 2, a))

# зворотний зв'язок
Jx = f.subs(g, -k * x).jacobian([x, y]).subs({x: 0, y: 0})
Jy = f.subs(g, -k * y).jacobian([x, y]).subs({x: 0, y: 0})
print("g=-kx: tr =", sp.expand(Jx.trace()), " det =", sp.factor(Jx.det()))
print("g=-ky: tr =", sp.expand(Jy.trace()), " det =", sp.factor(Jy.det()))
print("div f (g=-kx) =", sp.simplify(sp.diff(f[0].subs(g, -k * x), x) + sp.diff(f[1], y)))

# перша ляпуновська величина: формула Кузнєцова, перевірка в 5 випадкових точках
def c1_num(sv, dv):
    A = J0.subs({s: sv, d: dv, a: aH.subs({s: sv, d: dv})})
    w = sp.sqrt(A.det())
    q = sp.Matrix([1, (A[0, 0] - sp.I * w) / (-A[0, 1])])
    P = sp.Matrix([1, -(A[0, 0] + sp.I * w) / A[1, 0]])
    P = P / sp.conjugate((P.H * q)[0])
    C = sp.Matrix([-2 * aH.subs({s: sv, d: dv}), -2])
    return sp.N(sp.re((P.H * C)[0]) / 2)

random.seed(1)
for _ in range(5):
    sv = sp.Rational(random.randint(10, 80), 100)
    dv = sp.Rational(random.randint(101, int(100 / (1 - sv)) - 1), 100)
    print(f"sigma={sv}, delta={dv}:  Re c1 = {float(c1_num(sv, dv)):+.6f},"
          f"  formula -delta/(2(1-sigma)) = {float(-dv / (2 * (1 - sv))):+.6f}")
