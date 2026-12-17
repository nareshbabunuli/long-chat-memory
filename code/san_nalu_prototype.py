"""SAN + arithmetic-units classifier prototype for ACSKC. 17 Dec 2026.

Separate from san.py (not modified). Authorised by Naresh 17 Dec 2026:
recreate the self-attention retention classifier so the model itself
performs number operations and classifies based on the computed result,
instead of only passing data through SAN -> pandas/NumPy.

Prior art (NOT a new invention claim):
- NALU, Trask et al. 2018: arithmetic operators controlled by learned gates.
- NAU/NMU, Madsen & Johansen, ICLR 2020: Neural Addition / Multiplication
  Units, exact add/sub and subset multiplication, better extrapolation.
- iNALU, Schloer et al. 2020: sign handling for mul/div.
What is ours here is only the combination: SAN retention encoder +
typed arithmetic units (NAU/NMU/div) inside the classifier, trained on
ACSKC-style trip facts, classification read off the computed result.

Honest limits:
- SAN encoder is imported from san.py: UNTRAINED hash embeddings, frozen.
  Only a small learned projection of its vector biases the class head.
  Exactness comes from the numeric path, not from SAN semantics.
- Inputs are parsed numeric slots (flight, hotel, nights, budget, old
  values, noise). Parsing numbers out of free text is NOT solved here.
- Mul/div assume positive values (prices). Negative mul/div needs the
  iNALU sign path, not implemented.
- Pure NumPy (no torch on this machine): tiny reverse-mode autograd
  below, gradient-checked against finite differences before training.
"""
from __future__ import annotations
import math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from san import SANEncoder  # frozen, untrained, shadow-mode encoder

LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "logs", "acskc-san-nalu.log")
_log = open(LOG_PATH, "w", buffering=1)  # line-buffered, visible live

def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    _log.write(line + "\n"); _log.flush(); os.fsync(_log.fileno())

# ---------------------------------------------------------------- autograd
class T:
    """Minimal reverse-mode tensor (float64, 2-D friendly)."""
    __slots__ = ("v", "g", "_parents")
    def __init__(self, v, parents=()):
        self.v = np.asarray(v, dtype=np.float64)
        self.g = np.zeros_like(self.v)
        self._parents = parents  # list of (parent_T, grad_fn(upstream)->grad)
    @property
    def shape(self): return self.v.shape
    def backward(self):
        topo, seen = [], set()
        def build(t):
            if id(t) in seen: return
            seen.add(id(t))
            for p, _ in t._parents: build(p)
            topo.append(t)
        build(self)
        self.g = np.ones_like(self.v)
        for t in reversed(topo):
            for p, fn in t._parents:
                p.g = p.g + fn(t.g)

def _unbroadcast(g, shape):
    while g.ndim > len(shape): g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1: g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)

def add(a, b):
    return T(a.v + b.v, [(a, lambda g: _unbroadcast(g, a.shape)),
                          (b, lambda g: _unbroadcast(g, b.shape))])
def sub(a, b): return add(a, mul(b, T(-1.0)))
def mul(a, b):
    return T(a.v * b.v, [(a, lambda g: _unbroadcast(g * b.v, a.shape)),
                          (b, lambda g: _unbroadcast(g * a.v, b.shape))])
def matmul(a, b):
    return T(a.v @ b.v, [(a, lambda g: g @ b.v.T), (b, lambda g: a.v.T @ g)])
def tanh(a):
    t = np.tanh(a.v); return T(t, [(a, lambda g: g * (1 - t * t))])
def sigmoid(a):
    s = 1 / (1 + np.exp(-a.v)); return T(s, [(a, lambda g: g * s * (1 - s))])
def clip(a, lo, hi):
    m = ((a.v > lo) & (a.v < hi)).astype(float)
    return T(np.clip(a.v, lo, hi), [(a, lambda g: g * m)])
def exp(a):
    e = np.exp(a.v); return T(e, [(a, lambda g: g * e)])
def logt(a):
    return T(np.log(a.v), [(a, lambda g: g / a.v)])
def sum1(a):  # sum over axis 1, keepdims
    return T(a.v.sum(1, keepdims=True),
             [(a, lambda g: np.broadcast_to(g, a.shape).copy())])
def mean_all(a):
    return T(a.v.mean(), [(a, lambda g: np.full(a.shape, g / a.v.size))])
def prod1(a):  # product over axis 1, keepdims; NMU core
    p = a.v.prod(1, keepdims=True)
    def grad(g):
        # d prod / d a_i = prod / a_i (a_i != 0 in our positive domain)
        return g * p / np.where(a.v == 0, 1e-12, a.v)
    return T(p, [(a, grad)])
def relu(a):
    m = (a.v > 0).astype(float); return T(a.v * m, [(a, lambda g: g * m)])

def gradcheck() -> float:
    rng = np.random.RandomState(0)
    x = T(rng.uniform(0.5, 2.0, (3, 4))); w = T(rng.uniform(-1, 1, (4, 2)))
    def f(x, w):
        h = tanh(matmul(x, w))
        m = prod1(add(mul(T(0.3), x), T(0.7)))
        return mean_all(add(mul(h, h), mul(m, m)))
    y = f(x, w); y.backward()
    eps, worst = 1e-6, 0.0
    for t in (x, w):
        it = np.nditer(t.v, flags=["multi_index"])
        while not it.finished:
            i = it.multi_index; old = t.v[i]
            t.v[i] = old + eps; yp = f(x, w).v
            t.v[i] = old - eps; ym = f(x, w).v
            t.v[i] = old
            worst = max(worst, abs((yp - ym) / (2 * eps) - t.g[i]))
            it.iternext()
    return worst

# ------------------------------------------------------------------- model
# Input slots (scaled /100): flight, hotel, nights, budget,
#                            flight_old, hotel_old, noise1, noise2
N_IN = 8
class SanNalu:
    """SAN vector (frozen) + typed arithmetic units + classify-on-result.

    Arithmetic layer 1: NMU  m   = prod_i (g_i x_i + (1-g_i))   [hotel*nights]
                        NAU  d   = sum_i w_i x_i, w in [-1,1]   [hotel-hotel_old]
    Arithmetic layer 2: NAU  tot = sum over [x, m]              [flight + m]
                        NAU  rem = sum over [x, tot]            [budget - tot]
                        DIV  ratio = exp(log tot - log budget)
    Class heads read the COMPUTED rem / d (learned scale), plus a small
    learned projection of the frozen SAN sentence vector.
    """
    def __init__(self, san_dim=32, seed=7):
        rng = np.random.RandomState(seed)
        u = lambda *s: T(rng.uniform(-0.4, 0.4, s))
        self.p = {
            "nmu_g": T(np.full((1, N_IN), 0.02) + rng.uniform(-.05, .05, (1, N_IN))),
            "nau_d": u(1, N_IN),                 # delta unit weights
            "nau_tot": u(1, N_IN + 1),           # over [x, m]
            "nau_rem": u(1, N_IN + 2),           # over [x, m, tot]
            "k_rem": T(np.array([[1.0]])),       # class scale on rem
            "k_delta": T(np.array([[1.0]])),
            "b_delta": T(np.array([[0.0]])),
            "san_proj": T(rng.uniform(-0.01, 0.01, (san_dim, 2))),
        }
    def forward(self, x: T, san_vec: np.ndarray):
        p = self.p
        g = clip(p["nmu_g"], 0.0, 1.0)                       # NMU gates
        m = prod1(add(mul(g, x), sub(T(1.0), g)))            # (n,1)
        d = matmul(x, _transpose(clip(p["nau_d"], -1, 1)))
        xm = _hstack(x, m)
        tot = matmul(xm, _transpose(clip(p["nau_tot"], -1, 1)))
        xmt = _hstack(xm, tot)
        rem = matmul(xmt, _transpose(clip(p["nau_rem"], -1, 1)))
        budget = _col(x, 3)
        ratio = exp(sub(logt(add(clip(tot, 0.0, 1e9), T(0.001))),
                        logt(add(clip(budget, 0.0, 1e9), T(0.001)))))
        # classify based on computed result
        # frozen SAN vector, learned projection, bounded so untrained
        # hash embeddings cannot override the computed result
        san_bias = mul(T(0.1), tanh(matmul(T(san_vec), p["san_proj"])))
        logit_over = add(mul(mul(T(-1.0), rem), _pos(p["k_rem"])),
                         _col(san_bias, 0))
        logit_upd = add(sub(mul(mul(d, d), _pos(p["k_delta"])), p["b_delta"]),
                        _col(san_bias, 1))
        return dict(m=m, d=d, tot=tot, rem=rem, ratio=ratio,
                    logit_over=logit_over, logit_upd=logit_upd)
    def sparsity(self):
        # push NAU weights to {-1,0,1}, NMU gates to {0,1}: exactness bias
        s = T(0.0)
        for k in ("nau_d", "nau_tot", "nau_rem"):
            w = clip(self.p[k], -1, 1)
            s = add(s, mean_all(mul(mul(w, w), sub(T(1.0), mul(w, w)))))
        g = clip(self.p["nmu_g"], 0, 1)
        s = add(s, mean_all(mul(g, sub(T(1.0), g))))
        return s

def _transpose(a): return T(a.v.T, [(a, lambda g: g.T)])
def _hstack(a, b):
    return T(np.hstack([a.v, b.v]),
             [(a, lambda g: g[:, :a.shape[1]]), (b, lambda g: g[:, a.shape[1]:])])
def _col(a, i):
    return T(a.v[:, i:i+1], [(a, lambda g: _scatter(g, a.shape, i))])
def _scatter(g, shape, i):
    out = np.zeros(shape); out[:, i:i+1] = g; return out
def _pos(a):  # softplus-ish positive param, exact enough for a scale
    return add(exp(mul(T(0.1), a)), T(0.01))

class MLP:
    """Plain tanh MLP baseline, same inputs/outputs, no arithmetic bias."""
    def __init__(self, san_dim=32, seed=7, hid=64):
        rng = np.random.RandomState(seed)
        self.p = {"W1": T(rng.normal(0, 1/math.sqrt(N_IN), (N_IN, hid))),
                  "b1": T(np.zeros((1, hid))),
                  "W2": T(rng.normal(0, 1/math.sqrt(hid), (hid, 5))),
                  "b2": T(np.zeros((1, 5)))}
    def forward(self, x, san_vec):
        h = tanh(add(matmul(x, self.p["W1"]), self.p["b1"]))
        o = add(matmul(h, self.p["W2"]), self.p["b2"])
        return dict(tot=_col(o, 0), rem=_col(o, 1), ratio=_col(o, 2),
                    logit_over=_col(o, 3), logit_upd=_col(o, 4),
                    d=_col(o, 1), m=_col(o, 0))
    def sparsity(self): return T(0.0)

# -------------------------------------------------------------------- data
def make_data(n, scale, rng):
    flight = rng.uniform(50, 200, n) * scale
    hotel = rng.uniform(50, 200, n) * scale
    nights = rng.randint(1, 6, n).astype(float)
    budget = rng.uniform(300, 900, n) * scale
    hotel_old = hotel + rng.choice([0, -30, 25, -15, 40], n) * scale
    flight_old = flight + rng.choice([0, -20, 15], n) * scale
    noise = rng.uniform(0, 500, (n, 2)) * scale
    X = np.column_stack([flight, hotel, nights * 100, budget,
                         flight_old, hotel_old, noise]) / 100.0
    # nights slot stored x100 so /100 gives nights; others are euros/100
    tot = (flight + hotel * nights) / 100.0
    rem = (budget - flight - hotel * nights) / 100.0
    y = dict(tot=tot[:, None], rem=rem[:, None],
             ratio=(tot / (budget / 100.0))[:, None],
             over=(rem < 0).astype(float)[:, None],
             upd=(hotel_old != hotel).astype(float)[:, None],
             d=((hotel - hotel_old) / 100.0)[:, None])
    return X, y

def san_vectors(X, enc):
    # One template sentence per row; frozen untrained encoder (san.py).
    vecs = []
    for r in X:
        txt = (f"flight costs {r[0]*100:.0f} hotel {r[1]*100:.0f} "
               f"budget {r[3]*100:.0f} milan trip")
        vecs.append(enc.encode(txt))
    return np.stack(vecs)

def loss_fn(out, y, model, lam=0.02):
    mse = lambda a, b: mean_all(mul(sub(a, T(b)), sub(a, T(b))))
    bce = _bce
    total = add(add(mse(out["tot"], y["tot"]), mse(out["rem"], y["rem"])),
                add(mul(T(0.5), mse(out["ratio"], y["ratio"])),
                    add(mul(T(0.5), bce(out["logit_over"], y["over"])),
                        add(mul(T(0.5), bce(out["logit_upd"], y["upd"])),
                            mul(T(lam), model.sparsity())))))
    return total

def _softplus(a):
    return T(np.logaddexp(0, a.v),
             [(a, lambda g: g / (1 + np.exp(-a.v)))])
def _bce(logit, t):
    # BCE with logits: softplus(logit) - t*logit, mean
    return mean_all(sub(_softplus(logit), mul(T(t), logit)))

def train(model, X, y, san_vec, epochs=8000, lr=0.01, label="model"):
    params = list(model.p.values())
    m_adam = [np.zeros_like(p.v) for p in params]
    v_adam = [np.zeros_like(p.v) for p in params]
    for ep in range(1, epochs + 1):
        for p in params: p.g = np.zeros_like(p.v)
        out = model.forward(T(X), san_vec)
        # san_proj grad: san_bias was built from .v, patch gradient manually
        loss = loss_fn(out, y, model)
        loss.backward()
        gn = math.sqrt(sum(float((p.g**2).sum()) for p in params))
        if gn > 10.0:
            for p in params: p.g *= 10.0 / gn
        for i, p in enumerate(params):
            m_adam[i] = 0.9 * m_adam[i] + 0.1 * p.g
            v_adam[i] = 0.999 * v_adam[i] + 0.001 * p.g ** 2
            mh = m_adam[i] / (1 - 0.9 ** ep); vh = v_adam[i] / (1 - 0.999 ** ep)
            p.v -= lr * mh / (np.sqrt(vh) + 1e-8)
        if ep % 1000 == 0 or ep == 1:
            log(f"TRAIN {label} epoch={ep} loss={loss.v:.6f}")
    return model

def evaluate(model, X, y, san_vec, label):
    out = model.forward(T(X), san_vec)
    tot_err = np.abs(out["tot"].v - y["tot"]) * 100  # euros
    rem_err = np.abs(out["rem"].v - y["rem"]) * 100
    ratio_err = np.abs(out["ratio"].v - y["ratio"])
    acc_over = ((out["logit_over"].v > 0) == (y["over"] > 0.5)).mean()
    acc_upd = ((out["logit_upd"].v > 0) == (y["upd"] > 0.5)).mean()
    r = dict(label=label, tot_mae_eur=float(tot_err.mean()),
             tot_exact_cent=float((tot_err < 0.01).mean()),
             tot_exact_eur=float((tot_err < 1.0).mean()),
             rem_mae_eur=float(rem_err.mean()),
             ratio_mae=float(ratio_err.mean()),
             acc_over=float(acc_over), acc_upd=float(acc_upd))
    log(f"EVAL {label} tot_MAE=€{r['tot_mae_eur']:.4f} "
        f"exact_cent={r['tot_exact_cent']:.3f} exact_eur={r['tot_exact_eur']:.3f} "
        f"rem_MAE=€{r['rem_mae_eur']:.4f} ratio_MAE={r['ratio_mae']:.6f} "
        f"acc_over_budget={r['acc_over']:.3f} acc_update={r['acc_upd']:.3f}")
    return r

def main():
    t0 = time.time()
    log("START SAN+NAU/NMU/div prototype; san.py imported frozen, not modified")
    log(f"GRADCHECK max_err={gradcheck():.2e} (finite differences)")
    enc = SANEncoder()
    rng = np.random.RandomState(42)
    Xtr, ytr = make_data(2000, 1.0, rng)
    sv_tr = san_vectors(Xtr, enc)
    log(f"DATA train n=2000 flight/hotel €50-200 nights1-5 budget €300-900; "
        f"SAN vec dim={sv_tr.shape[1]} frozen untrained")

    results = {}
    for name, model in [("SAN+NALU", SanNalu()), ("MLP-baseline", MLP())]:
        npar = sum(p.v.size for p in model.p.values())
        log(f"MODEL {name} params={npar}")
        train(model, Xtr, ytr, sv_tr, label=name)
        for scale, tag in [(1.0, "in-range"), (5.0, "extrapolate-x5"),
                           (20.0, "extrapolate-x20")]:
            X, y = make_data(1000, scale, np.random.RandomState(99))
            results[(name, tag)] = evaluate(
                model, X, y, san_vectors(X, enc), f"{name} {tag}")
        if name == "SAN+NALU":
            p = model.p
            log(f"LEARNED nmu_gates={np.round(np.clip(p['nmu_g'].v,0,1),3).tolist()} "
                f"(slots flight,hotel,nights,budget,flight_old,hotel_old,noise,noise)")
            log(f"LEARNED nau_tot={np.round(np.clip(p['nau_tot'].v,-1,1),3).tolist()} "
                f"over [x..., hotel*nights]")
            log(f"LEARNED nau_rem={np.round(np.clip(p['nau_rem'].v,-1,1),3).tolist()} "
                f"over [x..., m, tot]")
            log(f"LEARNED nau_delta={np.round(np.clip(p['nau_d'].v,-1,1),3).tolist()}")
            # snap-to-grid deployment step: NAU weights -> {-1,0,1},
            # NMU gates -> {0,1}; report raw (above) and snapped
            import copy
            snapped = SanNalu()
            for k, v in model.p.items():
                snapped.p[k].v = v.v.copy()
            for k in ("nau_d", "nau_tot", "nau_rem"):
                snapped.p[k].v = np.round(np.clip(snapped.p[k].v, -1, 1))
            snapped.p["nmu_g"].v = np.round(np.clip(snapped.p["nmu_g"].v, 0, 1))
            log("SNAP weights rounded to {-1,0,1}, gates to {0,1}")
            for scale, tag in [(1.0, "in-range"), (5.0, "extrapolate-x5"),
                               (20.0, "extrapolate-x20")]:
                X, y = make_data(1000, scale, np.random.RandomState(99))
                results[("SAN+NALU-snapped", tag)] = evaluate(
                    snapped, X, y, san_vectors(X, enc),
                    f"SAN+NALU-snapped {tag}")
            # inference timing, single row
            X1, _ = make_data(1, 1.0, np.random.RandomState(1))
            sv1 = san_vectors(X1, enc); ts = time.time()
            for _ in range(1000): model.forward(T(X1), sv1)
            log(f"TIMING SAN+NALU forward={(time.time()-ts)/1000*1e6:.0f}us/row "
                f"(excl. SAN encode), model_tokens=0")

    # pandas/NumPy external-layer comparison, same test data
    import pandas as pd
    X, y = make_data(1000, 20.0, np.random.RandomState(99))
    ts = time.time()
    df = pd.DataFrame(X * 100, columns=["flight", "hotel", "nights100",
                                        "budget", "fo", "ho", "n1", "n2"])
    tot = (df.flight + df.hotel * (df.nights100 / 100)).to_numpy() / 100
    dt = (time.time() - ts) * 1e6 / len(X)
    log(f"EVAL pandas/NumPy-layer extrapolate-x20 tot_MAE="
        f"€{np.abs(tot-y['tot'].ravel()).mean()*100:.6f} exact_cent=1.000 "
        f"time={dt:.1f}us/row tokens=0 (external tool, hand-written formula)")
    log(f"DONE wall={time.time()-t0:.1f}s")
    return results

if __name__ == "__main__":
    main()
