"""NumPy mirror of dqn.md, with the TD gradient written by hand."""
import numpy as np

gm, lr, ku, CAP = 0.99, 0.01, 4, 6
TOL = {"dqn": 1e-6}


def qv(o, w):
    return o @ w


def tdloss(w, wt, o, ac, r, o2, dn):
    tg = r + gm * (1 - dn) * qv(o2, wt).max(-1)
    return ((qv(o, w)[np.arange(len(ac)), ac] - tg) ** 2).mean()


def tdloss_bwd(w, wt, o, ac, r, o2, dn):
    tg = r + gm * (1 - dn) * qv(o2, wt).max(-1)
    e = qv(o, w)[np.arange(len(ac)), ac] - tg
    g = np.zeros_like(w)
    for i in range(len(ac)):
        g[:, ac[i]] += 2 * e[i] * o[i] / len(ac)
    return g


def dqn(w0, no, na, nr, n2, nd, ix):
    F = no.shape[1]
    ob, ab, rb = np.zeros((CAP, F)), np.zeros(CAP, int), np.zeros(CAP)
    b2, db = np.zeros((CAP, F)), np.zeros(CAP)
    w = tn = w0
    for s in range(len(no)):
        c = s % CAP
        ob[c], ab[c], rb[c], b2[c], db[c] = no[s], na[s], nr[s], n2[s], nd[s]
        if s % ku == 0:
            tn = w
        j = ix[s]
        w = w - lr * tdloss_bwd(w, tn, ob[j], ab[j], rb[j], b2[j], db[j])
    return w



# ---------------------------------------------------------------- tests
def CASES(r):
    S, F, A, M = 10, 3, 2, 4
    ix = np.stack([r.integers(0, min(s + 1, CAP), M) for s in range(S)])
    return {"dqn": (r.normal(size=(F, A)), r.normal(size=(S, F)),
                    r.integers(0, A, S), r.normal(size=S),
                    r.normal(size=(S, F)), (r.random(S) > 0.8) * 1.0, ix)}
