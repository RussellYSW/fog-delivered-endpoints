"""STAGE F -- change the model, not the head.

F-scale : frozen MOMENT small (512-d) vs base (768-d) vs large (1024-d).
          Cached for Daphnet only, so this isolates "does a bigger frozen encoder help?"
          with everything else held fixed.

F-tune  : UNFREEZE MOMENT.  The last K transformer blocks plus the head are trained
          end-to-end on raw 8 s windows with onset-aligned labels.  This is the one
          constraint the paper never relaxes, and the only lever with real headroom
          left (the Kaggle contest winners all trained end-to-end).

Same subject-grouped folds and the same event metrics as Stage E.

Run:  python fog_stageF.py scale
      python fog_stageF.py tune <cohort> [epochs] [n_unfrozen_blocks]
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


# --------------------------------------------------------------------------- #
# F-scale : frozen encoder size
# --------------------------------------------------------------------------- #
def scale_test(cohort="daphnet", epochs=40):
    z0 = np.load(os.path.join(F.CODE, "daph_anticip_emb_small.npz"), allow_pickle=True)
    meta = z0["meta"].item()
    seqs_ref = B.make_seqs(cohort)                 # gives labels / episodes / grid
    print(f"{'encoder':<22}{'dim':>6}{'timely@2s':>12}{'timely@4s':>12}{'monitor R':>12}")
    out = {}
    for tag, fn in [("MOMENT-small", "daph_anticip_emb_small.npz"),
                    ("MOMENT-base", "daph_anticip_emb_base.npz"),
                    ("MOMENT-large", "daph_anticip_emb_large.npz")]:
        feat = np.load(os.path.join(F.CODE, f"{fn}"), allow_pickle=True)["feat"].astype(np.float32)
        rid = np.asarray(meta["fidx"]).astype(int)
        t_end = np.asarray(meta["endsamp"]).astype(float) / FS
        seqs = []
        for s in seqs_ref:
            sel = None
            for r in np.unique(rid):
                m = rid == r
                tt = np.sort(t_end[m])
                if len(tt) == len(s["t"]) and abs(tt[0] - s["t"][0]) < 1e-6:
                    sel = np.where(m)[0][np.argsort(t_end[m])]
                    break
            if sel is None:
                continue
            seqs.append(dict(s, X=feat[sel]))
        for s in seqs:
            s["k"] = E.subj_key(cohort, s["subj"])
        subs = sorted({s["k"] for s in seqs})
        folds = E.make_folds([dict(s, y_maj=s["y_maj"]) for s in seqs], subs)
        b = E.run_frozen(seqs, folds, "E0")
        r = E.score(b) if b else {}
        out[tag] = r
        print(f"{tag:<22}{feat.shape[1]:>6}{r.get(2.0,np.nan):>12.3f}"
              f"{r.get(4.0,np.nan):>12.3f}{r.get('recall',np.nan):>12.3f}")
    np.savez(os.path.join(F.CODE, "stageF_scale.npz"), res=np.array(out, dtype=object))
    return out


# --------------------------------------------------------------------------- #
# F-tune : unfreeze the encoder
# --------------------------------------------------------------------------- #
class TunedMoment(nn.Module):
    def __init__(s, n_unfrozen=2, h=128):
        super().__init__()
        from momentfm import MOMENTPipeline
        m = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small",
                                           model_kwargs={"task_name": "embedding"})
        m.init()
        s.enc = m
        for p in s.enc.parameters():
            p.requires_grad = False
        blocks = s._blocks()
        for blk in blocks[-n_unfrozen:] if n_unfrozen else []:
            for p in blk.parameters():
                p.requires_grad = True
        s.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, h), nn.GELU(),
                               nn.Dropout(0.2), nn.Linear(h, 1))

    def _blocks(s):
        for name in ("encoder.block", "encoder.encoder.block", "encoder.blocks"):
            o = s.enc
            try:
                for p in name.split("."):
                    o = getattr(o, p)
                return list(o)
            except AttributeError:
                continue
        mods = [m for m in s.enc.modules() if m.__class__.__name__.endswith("Block")]
        return mods

    def forward(s, x):                     # x [B,3,512]
        e = s.enc(x_enc=x).embeddings
        return s.head(e).squeeze(-1)


def windows_from(recs, win=8):
    """Rebuild raw 8 s windows on the same 1 s grid used everywhere else."""
    L = win * FS
    out = []
    for r in recs:
        acc = r["acc"]                     # [3,N]
        n = acc.shape[1]
        idx = (np.arange(len(r["t"])) * FS + FS - 1).astype(int)
        keep = idx >= L - 1
        out.append(dict(r, widx=idx[keep], y_on=r["y_on"][keep],
                        y_maj=r["y_maj"][keep], drop=r["drop"][keep],
                        t=r["t"][keep]))
    return out


def tune_cohort(cohort, epochs=6, n_unfrozen=2, bs=64, lr=2e-5):
    recs = E.load_raw(cohort)
    for r in recs:
        r["k"] = E.subj_key(cohort, r["subj"])
    cnt = {}
    for r in recs:
        cnt[r["k"]] = cnt.get(r["k"], 0) + int(r["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= E.MIN_FOG_WIN]
    recs = [r for r in recs if r["k"] in subs]
    recs = windows_from(recs)
    folds = E.make_folds(recs, subs)
    print(f"  {F.NAME[cohort]}: {len(recs)} recordings, {len(subs)} subjects, "
          f"{len(folds)} folds, unfreezing last {n_unfrozen} blocks", flush=True)
    L = 8 * FS
    bundles = []
    for fi, te in enumerate(folds):
        tr = [r for r in recs if r["k"] not in te]
        ts = [r for r in recs if r["k"] in te]
        if not tr or not ts:
            continue
        Xtr, ytr = [], []
        for r in tr:
            keep = ~r["drop"]
            for i, e in zip(np.where(keep)[0], r["widx"][keep]):
                Xtr.append((r, int(e)))
                ytr.append(int(r["y_on"][i]))
        ytr = np.array(ytr, np.float32)
        if ytr.sum() < 5:
            continue
        m = TunedMoment(n_unfrozen).to(DEV)
        ps = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(ps, lr, weight_decay=1e-2)
        opt_h = torch.optim.AdamW(m.head.parameters(), 1e-3, weight_decay=1e-4)
        pw = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1)],
                          device=DEV).clamp(1, 200)
        order = np.arange(len(Xtr))
        m.train()
        t0 = time.time()
        for ep in range(epochs):
            np.random.shuffle(order)
            for i in range(0, len(order), bs):
                sl = order[i:i + bs]
                xb = np.stack([Xtr[j][0]["acc"][:, Xtr[j][1] - L + 1:Xtr[j][1] + 1]
                               for j in sl])
                xb = xb - xb.mean(2, keepdims=True)
                x = torch.tensor(xb, dtype=torch.float32).to(DEV)
                y = torch.tensor(ytr[sl]).to(DEV)
                opt.zero_grad(); opt_h.zero_grad()
                Fn.binary_cross_entropy_with_logits(m(x), y, pos_weight=pw).backward()
                nn.utils.clip_grad_norm_(ps + list(m.head.parameters()), 1.0)
                opt.step(); opt_h.step()
            print(f"    fold {fi} epoch {ep+1}/{epochs}  ({time.time()-t0:.0f}s)", flush=True)
        m.eval()
        with torch.no_grad():
            for sb in te:
                rl = []
                for r in ts:
                    if r["k"] != sb:
                        continue
                    sc = []
                    for i in range(0, len(r["widx"]), 256):
                        xb = np.stack([r["acc"][:, e - L + 1:e + 1]
                                       for e in r["widx"][i:i + 256]])
                        xb = xb - xb.mean(2, keepdims=True)
                        x = torch.tensor(xb, dtype=torch.float32).to(DEV)
                        sc.append(torch.sigmoid(m(x)).float().cpu().numpy())
                    rl.append(dict(t=r["t"], sc=np.concatenate(sc), ivs=r["ivs"],
                                   nonfog_h=r["nonfog_h"]))
                if rl:
                    bundles.append(rl)
        del m
        torch.cuda.empty_cache()
    return E.score(bundles) if bundles else {}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "scale":
        scale_test()
    elif len(sys.argv) > 2 and sys.argv[1] == "tune":
        c = sys.argv[2]
        ep = int(sys.argv[3]) if len(sys.argv) > 3 else 6
        nb = int(sys.argv[4]) if len(sys.argv) > 4 else 2
        r = tune_cohort(c, epochs=ep, n_unfrozen=nb)
        print(f"\nFINE-TUNED MOMENT on {F.NAME[c]}: timely@2s={r.get(2.0,np.nan):.3f}  "
              f"timely@4s={r.get(4.0,np.nan):.3f}  monitor recall={r.get('recall',np.nan):.3f}")
        np.savez(os.path.join(F.CODE, f"stageF_tune_{c}.npz"), res=np.array({c: r}, dtype=object))
    else:
        print(__doc__)
