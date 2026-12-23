"""STAGE G -- architecture bake-off.  Is the ceiling MOMENT, or the architecture?

Stage E tested exactly one from-scratch design (my causal streaming CNN) and it lost to
the frozen encoder.  That is not enough to conclude "from-scratch does not work" -- it may
just be the wrong architecture.  Stage G trains SEVEN different models from scratch on the
identical windows, labels, subject-grouped folds and event metric, so the comparison is
about architecture and nothing else.

    cnn1d       multi-scale 1D CNN (the family that won the Kaggle FoG contest)
    resnet1d    1D ResNet, the standard time-series classification baseline
    inception   InceptionTime-lite (parallel multi-kernel branches)
    gru         causal 2-layer GRU over the window
    transformer small transformer encoder over 16-sample patches
    spec2d      STFT -> 2D CNN                <- the spectral hypothesis
    specmlp     band-power features -> MLP    <- cheap spectral control

Motivation for the spectral arms: the strongest hand-crafted feature in this whole project
is the freeze index, a 3-8 Hz / 0.5-3 Hz band-power RATIO (AUC 0.67-0.82).  That is a
frequency-domain quantity, and a time-domain convolution is not guaranteed to discover it.

Reference arms carried over from Stage E: frozen MOMENT + MLP, frozen MOMENT + context.

Run:  python fog_stageG.py [cohort ...] [epochs]
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import fog_common as F
import fog_stageB as B
import fog_stageE as E

DEV = F.DEV
FS = 64
L = 8 * FS                     # 512-sample (8 s) window, the grid used everywhere
COH = ["daphnet", "turning", "fogstar", "zhang", "tdcsfog"]


# --------------------------------------------------------------------------- #
# windows
# --------------------------------------------------------------------------- #
def make_windows(cohort):
    recs = E.load_raw(cohort)
    for r in recs:
        r["k"] = E.subj_key(cohort, r["subj"])
    cnt = {}
    for r in recs:
        cnt[r["k"]] = cnt.get(r["k"], 0) + int(r["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= E.MIN_FOG_WIN]
    recs = [r for r in recs if r["k"] in subs]
    out = []
    for r in recs:
        acc = r["acc"]                                   # [3,N]
        idx = (np.arange(len(r["t"])) * FS + FS - 1).astype(int)
        keep = idx >= L - 1
        idx = idx[keep]
        if len(idx) < 5:
            continue
        W = np.stack([acc[:, e - L + 1:e + 1] for e in idx]).astype(np.float32)
        W = W - W.mean(2, keepdims=True)                 # remove gravity per window
        out.append(dict(k=r["k"], t=r["t"][keep], W=W, y_on=r["y_on"][keep],
                        y_maj=r["y_maj"][keep], drop=r["drop"][keep],
                        ivs=r["ivs"], nonfog_h=r["nonfog_h"]))
    return out, subs


def spectro(W, nper=64, hop=32):
    """[B,3,L] -> [B,3,Fbins,T] log-magnitude STFT."""
    x = torch.tensor(W) if not torch.is_tensor(W) else W
    B_, C, N = x.shape
    win = torch.hann_window(nper, device=x.device)
    z = torch.stft(x.reshape(B_ * C, N), n_fft=nper, hop_length=hop, win_length=nper,
                   window=win, return_complex=True, center=False)
    z = torch.log1p(z.abs())
    return z.reshape(B_, C, z.shape[-2], z.shape[-1])


def bandfeats(W):
    """[B,3,L] -> band powers + the freeze-index ratio, as an explicit spectral control."""
    x = torch.tensor(W) if not torch.is_tensor(W) else W
    P = torch.fft.rfft(x, dim=2).abs() ** 2
    fr = torch.fft.rfftfreq(x.shape[2], 1 / FS).to(x.device)
    bands = [(0.2, 0.5), (0.5, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 8.0),
             (8.0, 12.0), (12.0, 20.0), (20.0, 32.0)]
    f = []
    for lo, hi in bands:
        m = (fr >= lo) & (fr < hi)
        f.append(torch.log1p(P[:, :, m].sum(2)))
    f = torch.cat(f, 1)
    loco = torch.log1p(P[:, :, (fr >= 0.5) & (fr < 3.0)].sum(2))
    frz = torch.log1p(P[:, :, (fr >= 3.0) & (fr < 8.0)].sum(2))
    return torch.cat([f, frz - loco, x.std(2)], 1)       # + explicit freeze index


# --------------------------------------------------------------------------- #
# architectures
# --------------------------------------------------------------------------- #
class CNN1D(nn.Module):
    def __init__(s, c=3, h=64):
        super().__init__()
        def blk(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o),
                                 nn.GELU(), nn.MaxPool1d(2))
        s.net = nn.Sequential(blk(c, h, 7), blk(h, h, 5), blk(h, 2 * h, 5),
                              blk(2 * h, 2 * h, 3), blk(2 * h, 4 * h, 3),
                              nn.AdaptiveAvgPool1d(1), nn.Flatten())
        s.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * h, 1))

    def forward(s, x):
        return s.fc(s.net(x)).squeeze(-1)


class ResBlock(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.a = nn.Sequential(nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o), nn.GELU(),
                            nn.Conv1d(o, o, 5, padding=2), nn.BatchNorm1d(o), nn.GELU(),
                            nn.Conv1d(o, o, 3, padding=1), nn.BatchNorm1d(o))
        s.sc = nn.Sequential(nn.Conv1d(i, o, 1), nn.BatchNorm1d(o))

    def forward(s, x):
        return Fn.gelu(s.a(x) + s.sc(x))


class ResNet1D(nn.Module):
    def __init__(s, c=3, h=64):
        super().__init__()
        s.net = nn.Sequential(ResBlock(c, h), nn.MaxPool1d(2), ResBlock(h, 2 * h),
                              nn.MaxPool1d(2), ResBlock(2 * h, 2 * h),
                              nn.AdaptiveAvgPool1d(1), nn.Flatten())
        s.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * h, 1))

    def forward(s, x):
        return s.fc(s.net(x)).squeeze(-1)


class IncBlock(nn.Module):
    def __init__(s, i, o=32):
        super().__init__()
        s.b = nn.Conv1d(i, o, 1)
        s.k = nn.ModuleList([nn.Conv1d(o, o, k, padding=k // 2) for k in (9, 19, 39)])
        s.p = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(i, o, 1))
        s.n = nn.Sequential(nn.BatchNorm1d(4 * o), nn.GELU())

    def forward(s, x):
        z = s.b(x)
        return s.n(torch.cat([k(z) for k in s.k] + [s.p(x)], 1))


class InceptionTime(nn.Module):
    def __init__(s, c=3, o=32):
        super().__init__()
        s.a = IncBlock(c, o); s.b = IncBlock(4 * o, o); s.c = IncBlock(4 * o, o)
        s.sc = nn.Sequential(nn.Conv1d(c, 4 * o, 1), nn.BatchNorm1d(4 * o))
        s.fc = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                             nn.Dropout(0.3), nn.Linear(4 * o, 1))

    def forward(s, x):
        z = s.c(s.b(s.a(x)) )
        return s.fc(Fn.gelu(z + s.sc(x))).squeeze(-1)


class GRUNet(nn.Module):
    def __init__(s, c=3, h=128):
        super().__init__()
        s.pre = nn.Sequential(nn.Conv1d(c, 64, 7, stride=4, padding=3), nn.GELU())
        s.rnn = nn.GRU(64, h, 2, batch_first=True, dropout=0.2)
        s.fc = nn.Linear(h, 1)

    def forward(s, x):
        z = s.pre(x).transpose(1, 2)
        o, _ = s.rnn(z)
        return s.fc(o[:, -1]).squeeze(-1)


class PatchTransformer(nn.Module):
    def __init__(s, c=3, h=128, patch=16, nl=3):
        super().__init__()
        s.emb = nn.Conv1d(c, h, patch, stride=patch)
        s.pos = nn.Parameter(torch.randn(1, 512 // patch, h) * 0.02)
        lay = nn.TransformerEncoderLayer(h, 4, 4 * h, 0.15, batch_first=True,
                                         norm_first=True, activation="gelu")
        s.tr = nn.TransformerEncoder(lay, nl)
        s.fc = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 1))

    def forward(s, x):
        z = s.emb(x).transpose(1, 2) + s.pos
        return s.fc(s.tr(z).mean(1)).squeeze(-1)


class Spec2D(nn.Module):
    def __init__(s, c=3, h=32):
        super().__init__()
        s.net = nn.Sequential(
            nn.Conv2d(c, h, 3, padding=1), nn.BatchNorm2d(h), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(h, 2 * h, 3, padding=1), nn.BatchNorm2d(2 * h), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * h, 4 * h, 3, padding=1), nn.BatchNorm2d(4 * h), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * h, 1))

    def forward(s, x):
        return s.fc(s.net(spectro(x))).squeeze(-1)


class SpecMLP(nn.Module):
    def __init__(s, d=30, h=128):
        super().__init__()
        s.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Dropout(0.2),
                              nn.Linear(h, h), nn.GELU(), nn.Dropout(0.2), nn.Linear(h, 1))

    def forward(s, x):
        return s.net(bandfeats(x)).squeeze(-1)


ARCHS = {"cnn1d": CNN1D, "resnet1d": ResNet1D, "inception": InceptionTime,
         "gru": GRUNet, "transformer": PatchTransformer, "spec2d": Spec2D,
         "specmlp": SpecMLP}


# --------------------------------------------------------------------------- #
# train / eval
# --------------------------------------------------------------------------- #
def run_arch(recs, folds, arch, epochs=25, bs=256, lr=1e-3, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    bundles = []
    for te in folds:
        tr = [r for r in recs if r["k"] not in te]
        ts = [r for r in recs if r["k"] in te]
        if not tr or not ts:
            continue
        Xtr = np.concatenate([r["W"] for r in tr])
        ytr = np.concatenate([r["y_on"] for r in tr]).astype(np.float32)
        keep = ~np.concatenate([r["drop"] for r in tr])
        Xtr, ytr = Xtr[keep], ytr[keep]
        if ytr.sum() < 5:
            continue
        sc = float(Xtr.std()) + 1e-6
        m = ARCHS[arch]().to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2)
        steps = max(epochs * (len(ytr) // bs + 1), 10)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 3, total_steps=steps)
        pw = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1)],
                          device=DEV).clamp(1, 200)
        X = torch.tensor(Xtr / sc)
        Y = torch.tensor(ytr)
        m.train()
        for _ in range(epochs):
            p = torch.randperm(len(Y))
            for i in range(0, len(Y), bs):
                idx = p[i:i + bs]
                xb = X[idx].to(DEV, non_blocking=True)
                yb = Y[idx].to(DEV, non_blocking=True)
                opt.zero_grad()
                Fn.binary_cross_entropy_with_logits(m(xb), yb, pos_weight=pw).backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                try:
                    sch.step()
                except Exception:
                    pass
        m.eval()
        with torch.no_grad():
            for sb in te:
                rl = []
                for r in ts:
                    if r["k"] != sb:
                        continue
                    o = []
                    for i in range(0, len(r["W"]), 1024):
                        xb = torch.tensor(r["W"][i:i + 1024] / sc).to(DEV)
                        o.append(torch.sigmoid(m(xb)).float().cpu().numpy())
                    rl.append(dict(t=r["t"], sc=np.concatenate(o), ivs=r["ivs"],
                                   nonfog_h=r["nonfog_h"]))
                if rl:
                    bundles.append(rl)
        del m
        torch.cuda.empty_cache()
    return bundles


def main(cohorts, epochs=25):
    allr = {}
    for c in cohorts:
        t0 = time.time()
        print(f"\n{'='*100}\n==== {F.NAME[c]} ====", flush=True)
        recs, subs = make_windows(c)
        folds = E.make_folds([dict(r, y_maj=r["y_maj"]) for r in recs], subs)
        n_on = sum(int(r["y_on"].sum()) for r in recs)
        print(f"  recordings={len(recs)} subjects={len(subs)} windows="
              f"{sum(len(r['t']) for r in recs)} onset-positive={n_on}  "
              f"({time.time()-t0:.0f}s)", flush=True)
        row = {}
        seqs = B.make_seqs(c)
        for s in seqs:
            s["k"] = E.subj_key(c, s["subj"])
        seqs = [s for s in seqs if s["k"] in subs]
        for arm, nm in [("E0", "frozen MOMENT + MLP"), ("E1", "frozen MOMENT + context")]:
            b = E.run_frozen(seqs, folds, arm)
            if b:
                row[nm] = E.score(b)
        for a in ARCHS:
            b = run_arch(recs, folds, a, epochs=epochs)
            if b:
                row[a] = E.score(b)
            print(f"  {a:<22} timely@2s={row.get(a,{}).get(2.0,np.nan):.3f}  "
                  f"timely@4s={row.get(a,{}).get(4.0,np.nan):.3f}  "
                  f"monitor recall={row.get(a,{}).get('recall',np.nan):.3f}"
                  f"   [{time.time()-t0:.0f}s]", flush=True)
        for nm in ("frozen MOMENT + MLP", "frozen MOMENT + context"):
            if nm in row:
                print(f"  {nm:<22} timely@2s={row[nm][2.0]:.3f}  "
                      f"timely@4s={row[nm][4.0]:.3f}  monitor recall={row[nm]['recall']:.3f}")
        allr[c] = row
        np.savez(os.path.join(F.CODE, "stageG_results.npz"), res=np.array(allr, dtype=object))

    print(f"\n\n{'='*116}\nSTAGE G -- architecture bake-off, subject-grouped 5-fold, "
          f"FA <= 10/h\n{'='*116}")
    keys = ["frozen MOMENT + MLP", "frozen MOMENT + context"] + list(ARCHS)
    for metric, lbl in [(2.0, "CUEING timely recall @ 2 s"),
                        (4.0, "CUEING timely recall @ 4 s"),
                        ("recall", "MONITORING episode recall")]:
        print(f"\n--- {lbl} ---")
        hdr = f"{'model':<26}" + "".join(f"{F.NAME[c]:>11}" for c in cohorts) + f"{'MEAN':>9}"
        print(hdr); print("-" * len(hdr))
        for k in keys:
            v = [allr.get(c, {}).get(k, {}).get(metric, np.nan) for c in cohorts]
            print(f"{k:<26}" + "".join(f"{x:>11.3f}" for x in v) + f"{np.nanmean(v):>9.3f}")
    print("\nsaved stageG_results.npz")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x in COH]
    e = [int(x) for x in sys.argv[1:] if x.isdigit()]
    main(a or COH, epochs=e[0] if e else 25)
