# -*- coding: utf-8 -*-
"""Evaluacion DIRECTA (doble precision, dominio del tiempo) de mu y D en el minimizador de mu + lam*D,
para comparar con los valores de alta precision guardados en par_*.jsonl.
Base: (1-s^2)^4 * Jacobi_k^{(8,8)}(s) en cada componente, ortonormalizada numericamente.
mu = int_{-inf}^0 |F|^2 dt,  D = int_0^inf t |F|^2 dt,  F(t) = int phi(x) exp(2 pi i x t) dx.
"""
import sys, json
import numpy as np
from scipy.special import eval_jacobi

name, deg = sys.argv[1], int(sys.argv[2])
T = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0
NX = int(sys.argv[4]) if len(sys.argv) > 4 else 900
jfile = sys.argv[5]

KS = {"A": [(0, 3 / 7), (4 / 7, 8 / 7)], "B": [(0, 1 / 3), (1 / 2, 5 / 6), (1, 4 / 3)], "0": [(0.0, 1.0)]}
K = KS[name]
xg, wg = np.polynomial.legendre.leggauss(NX)

# funciones base ortonormales por componente
X, W, PHI = [], [], []
for (a, b) in K:
    c, h = (a + b) / 2, (b - a) / 2
    x = c + h * xg; w = h * wg; s = xg
    P = np.array([(1 - s ** 2) ** 4 * eval_jacobi(k, 8, 8, s) for k in range(deg)])
    # Gram numerica y ortonormalizacion (Cholesky) para evitar mal condicionamiento
    G = (P * w) @ P.T
    L = np.linalg.cholesky(G)
    P = np.linalg.solve(L, P)
    X.append(x); W.append(w); PHI.append(P)
n = deg * len(K)

# nodos de tiempo: paneles Gauss-Legendre en [-T,0] y [0,T]
tg, tw = np.polynomial.legendre.leggauss(16)
panel = 0.5
def panels(lo, hi):
    edges = np.arange(lo, hi + 1e-9, panel)
    t = np.concatenate([(e0 + e1) / 2 + (e1 - e0) / 2 * tg for e0, e1 in zip(edges[:-1], edges[1:])])
    w = np.concatenate([(e1 - e0) / 2 * tw for e0, e1 in zip(edges[:-1], edges[1:])])
    return t, w
tneg, wneg = panels(-T, 0.0)
tpos, wpos = panels(0.0, T)

def Fmat(t):
    out = []
    for x, w, P in zip(X, W, PHI):
        E = np.exp(2j * np.pi * np.outer(x, t))      # NX x Nt
        out.append((P * w) @ E)                        # deg x Nt
    return np.vstack(out)                              # n x Nt

def accum(t, w, weight_t):
    M = np.zeros((n, n), dtype=complex)
    CH = 3000
    for i in range(0, len(t), CH):
        tt = t[i:i + CH]; ww = w[i:i + CH] * (tt if weight_t else 1.0)
        F = Fmat(tt)
        M += (F.conj() * ww) @ F.T
    return (M + M.conj().T) / 2

Mmu = accum(tneg, wneg, False)
MD = accum(tpos, wpos, True)
print('n', n, 'T', T, 'NX', NX)

R = [json.loads(l) for l in open(jfile)]
R = [r for r in R if r['relres'] < 1e-25]
R.sort(key=lambda r: -r['lam'])
rows = []
for r in R:
    lam = r['lam']
    ev, V = np.linalg.eigh(Mmu + lam * MD)
    v = V[:, 0]; mu = (v.conj() @ Mmu @ v).real; D = (v.conj() @ MD @ v).real
    rows.append((lam, float(r['mu']), mu, r['D'], D))
rows = np.array(rows)
muH, mud, DH, Dd = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
print(f"conjunto {name}, grado {deg}, T={T}, NX={NX}, registros {len(rows)}")
for lo in (1e-6, 1e-9, 1e-12):
    m = muH >= lo
    print(f"  mu_HP >= {lo:.0e}: {m.sum():3d} registros | max |dmu| = {np.abs(mud-muH)[m].max():.1e} | max rel(mu) = {(np.abs(mud-muH)/muH)[m].max():.1e} | max |dD| = {np.abs(Dd-DH)[m].max():.1e} | max rel(D) = {(np.abs(Dd-DH)/DH)[m].max():.1e}")
m = muH < 1e-12
print(f"  mu_HP < 1e-12: {m.sum()} registros | max |dmu| = {np.abs(mud-muH)[m].max():.1e} (piso de la doble precision)")
