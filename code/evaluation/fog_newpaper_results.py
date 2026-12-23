"""Every number the new figures need, computed once and saved.

The results driving the rewritten paper were, until now, scattered across throwaway
scripts in a temp directory.  This recomputes all of them in one pass and writes
../../data/newpaper.npz, so the figures are built from a saved result file rather than from
whatever happened to still be lying around.

Sections, matching the argument of the paper:

  A  the AUC illusion       window AUROC against event recall at a real budget, six cohorts
  B  personal calibration   group vs personal thresholds, and what a short walk costs
  C  sensor physics         the truth table read from force, neural drive and motion
  D  episode duration       why a confirmation window and a 2 s freeze cannot coexist
  E  per patient            the honesty panel: episodes and hits, patient by patient

    python fog_newpaper_results.py
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections
import os
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

import fog_common as F
import fog_personal_fa as PF

warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(DATA, "newpaper.npz")

BUDGET = 20.0
I_SHIFT, I_STUCK = 31, 34          # load_shift_rate, unloaded_foot_force in the insole set
CONF = {(1, 1): 0.0, (8, 12): 2.0, (12, 16): 3.0, (16, 20): 4.0, (24, 32): 6.0}
R = {}


# --------------------------------------------------------------------------- #
# A.  the AUC illusion
# --------------------------------------------------------------------------- #
def section_A():
    """Window-level AUROC beside event recall at 20 alarms/h, on the same detector."""
    au = np.load(os.path.join(DATA, "auroc_ci.npz"), allow_pickle=True)["res"].item()
    raw = np.load(os.path.join(DATA, "stats_axis.npz"), allow_pickle=True)["raw"].item()
    arm = "K1 per-axis features"
    rows = []
    for c in PF.COH:
        if c not in raw or arm not in raw[c]:
            continue
        T = raw[c][arm][2.0]
        j = PF.group_index(T, BUDGET)
        rec = T["det"][:, j].sum() / T["n_ep"].sum() if j >= 0 else np.nan
        tim = raw[c][arm][4.0]
        jt = PF.group_index(tim, BUDGET)
        cue = tim["tim"][:, jt].sum() / tim["n_ep"].sum() if jt >= 0 else np.nan
        # auroc_ci stores {'frozen': (auc, ci, n), 'mag': (auc, ci), 'axis': (auc, ci), ...}
        # 'axis' is the per-axis arm, which is the detector these event metrics come from.
        a = dict(au.get(c, []))
        auroc = a["axis"][0] if "axis" in a else np.nan
        rows.append((PF.NAME[c], float(auroc) if auroc == auroc else np.nan,
                     float(rec), float(cue), int(T["n_ep"].sum())))
    R["A_auc_illusion"] = rows
    print(f"A  {len(rows)} cohorts")
    for nm, au_, rc, cu, ne in rows:
        print(f"     {nm:<10} AUROC {au_:.3f}   monitor {rc:.3f}   cue4 {cu:.3f}   "
              f"{ne} episodes")


# --------------------------------------------------------------------------- #
# shared WearGait construction
# --------------------------------------------------------------------------- #
def weargait():
    import fog_two_device_weargait as W
    recs = W.build()
    fold = W.loso(recs)
    bysub = collections.defaultdict(list)
    for r in recs:
        bysub[r["subj"]].append(r)
    for subj, rs in bysub.items():
        w = [r["Xi"][(r["ge"] == "Walk") & ~r["fog"]] for r in rs]
        w = np.concatenate([x for x in w if len(x)]) if any(len(x) for x in w) else None
        for r in rs:
            r["ok"] = w is not None and len(w) >= 30
            if not r["ok"]:
                continue
            for nm, i in (("shift", I_SHIFT), ("stuck", I_STUCK)):
                mu = np.median(w[:, i])
                sd = np.median(np.abs(w[:, i] - mu)) * 1.4826 + 1e-9
                r[nm] = (r["Xi"][:, i] - mu) / sd
    sig = lambda z: 1 / (1 + np.exp(-z))
    by = collections.defaultdict(list)
    for te, rows in fold.items():
        for r in rows:
            src = next((x for x in bysub[te] if x["task"] == r["task"]), None)
            if src is None or not src.get("ok"):
                continue
            r["direct"] = sig(src["shift"]) * sig(src["stuck"])
            r["shift"], r["stuck"] = src["shift"], src["stuck"]
            by[te].append(r)
    return W, recs, by


def counts(rows, key, th, nofm, tol, min_dur, WIN):
    det = fp = 0.0
    ep = 0
    hrs = 0.0
    for r in rows:
        s = F.alarm_starts(r[key], r["t"], th, n_of_m=nofm, thr_lo=th * 0.9, refractory=3.0)
        hrs += r["nonfog_h"]
        ok = np.zeros(len(s), bool)
        for on, off in r["ivs"]:
            if len(s):
                ok |= (s >= on - 0.5) & (s <= off + WIN)
            if off - on < min_dur:
                continue
            ep += 1
            hit = (len(s) and np.any((s >= on - 0.5) & (s <= off + WIN))) if tol is None \
                  else (len(s) and np.any((s >= on - 0.5) & (s <= on + tol)))
            det += int(bool(hit))
        fp += int((~ok).sum()) if len(s) else 0
    return det, ep, fp, hrs


def grid_for(rows, key, n=30):
    pooled = np.concatenate([r[key] for r in rows])
    q = np.unique(np.concatenate([np.geomspace(1e-3, 0.5, n - 8), np.linspace(0.5, 1.0, 8)]))
    return np.quantile(pooled, 1 - q)


def operate(by, key, nofm, tol, min_dur, bud, personal, WIN):
    allrows = [r for v in by.values() for r in v]
    G = grid_for(allrows, key)
    if not personal:
        prev = None
        for th in G:
            d, ep, fp, h = counts(allrows, key, th, nofm, tol, min_dur, WIN)
            if h > 0 and fp / h > bud:
                break
            prev = th
        return counts(allrows, key, prev if prev is not None else G[0], nofm, tol, min_dur, WIN)
    D = E = FP = H = 0.0
    for te, rows in by.items():
        prev = None
        for th in G:
            d, ep, fp, h = counts(rows, key, th, nofm, tol, min_dur, WIN)
            if h > 0 and fp / h > bud:
                break
            prev = th
        d, ep, fp, h = counts(rows, key, prev if prev is not None else G[0],
                              nofm, tol, min_dur, WIN)
        D += d; E += ep; FP += fp; H += h
    return D, E, FP, H


# --------------------------------------------------------------------------- #
def main():
    section_A()
    W, recs, by = weargait()
    WIN = W.WIN
    allrows = [r for v in by.values() for r in v]

    # ---- C. truth table, WearGait (force) ---------------------------------- #
    ge = np.concatenate([r["ge"] for r in allrows])
    fog = np.concatenate([r["fog"] for r in allrows])
    sh = np.concatenate([r["shift"] for r in allrows])
    st = np.concatenate([r["stuck"] for r in allrows])
    sc = np.concatenate([r["direct"] for r in allrows])
    still = W.is_stationary(ge) & ~fog
    walk = (ge == "Walk") & ~fog
    turn = np.isin(ge, ["Turn", "TurnToSit"]) & ~fog
    tt = []
    for nm, m in [("walking", walk), ("turning", turn), ("standing still", still),
                  ("FREEZE", fog)]:
        tt.append((nm, float(np.median(sh[m])), float(np.median(st[m])),
                   float(np.median(sc[m])), int(m.sum())))
    R["C_truth_weargait"] = tt
    y = np.concatenate([np.ones(int(fog.sum())), np.zeros(int(still.sum()))])
    R["C_auc_weargait"] = (float(roc_auc_score(y, np.concatenate([sc[fog], sc[still]]))),
                           float(roc_auc_score(
                               np.concatenate([np.ones(int(fog.sum())),
                                               np.zeros(int(walk.sum()))]),
                               np.concatenate([sc[fog], sc[walk]]))))
    print(f"C  WearGait truth table; freeze vs still AUC {R['C_auc_weargait'][0]:.3f}")

    # ---- D. episode duration and the confirmation trap ---------------------- #
    durs = np.array([off - on for r in allrows for on, off in r["ivs"]])
    R["D_durations"] = durs
    trap = []
    for nofm, secs in CONF.items():
        room = float((durs > secs).mean())
        d, ep, fp, h = operate(by, "direct", nofm, None, 0.0, BUDGET, False, WIN)
        trap.append((secs, room, d / max(ep, 1), fp / max(h, 1e-9)))
    R["D_confirmation"] = trap
    print("D  confirmation window vs recall")
    for s_, room, rc, fa in trap:
        print(f"     {s_:.0f}s  episodes with room {room:.0%}   recall {rc:.3f}  {fa:.1f} FA/h")

    bylen = []
    for md in (0.0, 3.0, 5.0, 8.0):
        dd, ed, fpd, hd = operate(by, "direct", (16, 20), None, md, BUDGET, False, WIN)
        dc, ec, fpc, hc = operate(by, "p_conv", (1, 1), None, md, BUDGET, False, WIN)
        bylen.append((md, int(ed), dd / max(ed, 1), dc / max(ec, 1)))
    R["D_by_length"] = bylen
    print("D  recall by minimum episode length")
    for md, n, rd, rc in bylen:
        print(f"     >= {md:.0f}s  n={n:3d}   direct {rd:.3f}   conventional {rc:.3f}")

    # ---- B. personal thresholds -------------------------------------------- #
    pers = []
    for nm, key, nofm in [("conventional", "p_conv", (1, 1)),
                          ("direct + 4 s", "direct", (16, 20))]:
        for personal in (False, True):
            mo = operate(by, key, nofm, None, 0.0, BUDGET, personal, WIN)
            cu = operate(by, key, nofm, 4.0, 0.0, BUDGET, personal, WIN)
            pers.append((nm, "personal" if personal else "group",
                         mo[0] / max(mo[1], 1), cu[0] / max(cu[1], 1),
                         mo[2] / max(mo[3], 1e-9)))
    R["B_personal"] = pers
    print("B  group vs personal thresholds")
    for nm, reg, mo, cu, fa in pers:
        print(f"     {nm:<14}{reg:<10} monitor {mo:.3f}  cue4 {cu:.3f}  {fa:.1f} FA/h")

    # ---- E. per patient ----------------------------------------------------- #
    G = grid_for(allrows, "p_conv")
    prev = None
    for th in G:
        d, ep, fp, h = counts(allrows, "p_conv", th, (1, 1), 4.0, 0.0, WIN)
        if h > 0 and fp / h > BUDGET:
            break
        prev = th
    th_c = prev if prev is not None else G[0]
    G = grid_for(allrows, "direct")
    prev = None
    for th in G:
        d, ep, fp, h = counts(allrows, "direct", th, (16, 20), 4.0, 0.0, WIN)
        if h > 0 and fp / h > BUDGET:
            break
        prev = th
    th_d = prev if prev is not None else G[0]
    pp = []
    for s_, rows in sorted(by.items()):
        dc, ec, _, _ = counts(rows, "p_conv", th_c, (1, 1), 4.0, 0.0, WIN)
        dd, ed, _, _ = counts(rows, "direct", th_d, (16, 20), 4.0, 0.0, WIN)
        pp.append((s_, int(ec), int(dc), int(dd)))
    R["E_per_patient"] = pp
    print("E  per patient (cue within 4 s)")
    for s_, ne, dc, dd in pp:
        print(f"     {s_:<10}{ne:>4} episodes   conventional {dc:>3}   direct {dd:>3}")

    np.savez(OUT, **{k: np.array(v, dtype=object) for k, v in R.items()})
    print(f"\nsaved {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
