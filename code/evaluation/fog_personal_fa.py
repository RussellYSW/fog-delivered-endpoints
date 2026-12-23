"""Who pays the false alarms?  -- the personalisation question, answered from the
per-subject count tables already saved by fog_stats.py.

The manuscript reports one operating point per cohort: the threshold whose POOLED
false-alarm rate meets the budget.  A pooled rate is an average over people, and the
average hides the thing a wearable lives or dies by, that one patient is being buzzed
twenty times more often than the median one.  That dispersion is the entire motivation
for the per-patient calibration the collaborator's pipeline implements.  This script
measures the dispersion, then measures what removing it is worth.

Three ways to choose the threshold, all scored on the same events and hours:

  GROUP     one threshold for everybody.  Swept down until the POOLED false-alarm rate
            reaches the budget.  What a shipped device without calibration does.
  PERSONAL  every patient sweeps the threshold down until THEIR OWN false-alarm rate
            reaches the budget, and stops.  Needs no freezing labels: during a
            freeze-free calibration period every alarm is a false alarm, so the rate is
            observable.  This is the collaborator's scheme with a perfectly estimated
            personal rate curve.
  ORACLE    every patient keeps the feasible threshold that maximises THEIR OWN recall,
            chosen with the test labels.  Not deployable.  Reported only to show how
            much of PERSONAL's headroom is left on the table.

A note on the sweep.  det[i,j] and fp[i,j] count alarm STARTS, and lowering a threshold
merges neighbouring alarms into one, so neither is monotone in the threshold (verified
below: almost every patient curve has at least one inversion).  Both GROUP and PERSONAL
therefore stop at the first budget crossing rather than picking the best point behind
it, which is what a real calibration procedure can do and removes any label-driven
selection.  ORACLE deliberately does not.

PERSONAL is still optimistic: it assumes each patient's own alarm-rate curve is known
exactly.  Every real scheme -- a 30 s onboarding walk, a per-donning prefix, an ECDF of
the first N minutes -- estimates that curve from a short sample.  So PERSONAL is the
CEILING of that family of methods, not a deployable number.

Input:  ../../data/stats_axis.npz   (written by fog_stats.py)
Output: ../../data/personal_fa.log, ../../data/personal_fa.npz
"""
import os
import itertools

import numpy as np


def wilcoxon_exact(d):
    """Two-sided exact Wilcoxon signed-rank p, by enumeration over sign assignments.

    Ranks of |d| use mid-ranks, so that tied magnitudes receive the same rank. Assigning
    them distinct ranks by sort order, as an earlier version did, makes the p value depend
    on the order of the input array, and ties in |d| are common here because event recall
    computed on a few dozen episodes takes a small number of distinct values.

    Zero differences are dropped, which is the standard treatment but has a consequence
    worth stating: the smallest attainable two-sided p is 2 / 2**n on the REDUCED n, so a
    comparison in which many participants tie can be incapable of reaching significance.
    Callers that report significance should also report that floor.
    """
    d = np.asarray([x for x in d if x == x and x != 0.0], float)
    n = len(d)
    if n == 0:
        return np.nan
    a = np.abs(d)
    order = np.argsort(a, kind="mergesort")
    rank = np.empty(n)
    i = 0
    while i < n:                                   # mid-ranks within each tied block
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        rank[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    w = float(rank[d > 0].sum())
    tot = n * (n + 1) / 2.0
    stat = min(w, tot - w)
    hits = 0
    for signs in itertools.product([0, 1], repeat=n):
        ws = float(rank[np.array(signs, bool)].sum())
        if min(ws, tot - ws) <= stat + 1e-12:
            hits += 1
    return min(hits / 2 ** n, 1.0)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
NPZ = os.path.join(DATA, "stats_axis.npz")   # overridable: see __main__

NAME = {"daphnet": "Daphnet", "turning": "Turning", "fogstar": "FoG-STAR",
        "zhang": "Zhang", "tdcsfog": "tdcsFOG", "defog": "deFOG"}
COH = ["daphnet", "turning", "fogstar", "zhang", "tdcsfog", "defog"]
ARMS = ["K0 magnitude only (all prior stages)", "K1 per-axis features",
        "K2 K1 + explicit ML-vs-AP mismatch"]
SHORT = {ARMS[0]: "K0 magnitude", ARMS[1]: "K1 per-axis", ARMS[2]: "K2 +mismatch"}
OUT = "personal_fa"
BUDGETS = [5.0, 10.0, 20.0]
BURDEN_MAX = 0.5


def sweep_stop(fa, burden, budget):
    """Largest threshold index reachable by sweeping down from the strictest one and
    stopping at the first budget violation.  -1 if even the strictest is illegal."""
    ok = (fa <= budget) & (burden <= BURDEN_MAX) & np.isfinite(fa)
    bad = np.flatnonzero(~ok)
    return (len(fa) - 1) if len(bad) == 0 else int(bad[0] - 1)


def group_index(T, budget):
    fa = T["fp"].sum(0) / max(T["hrs"].sum(), 1e-9)
    burden = T["wal"].sum(0) / max(T["wtot"].sum(), 1.0)
    return sweep_stop(fa, burden, budget)


def group_oracle(T, budget, key):
    """The manuscript's own rule: best pooled recall anywhere in the feasible set.
    Reported so the group arm is handicapped no more than the personal one."""
    fa = T["fp"].sum(0) / max(T["hrs"].sum(), 1e-9)
    burden = T["wal"].sum(0) / max(T["wtot"].sum(), 1.0)
    ok = (fa <= budget) & (burden <= BURDEN_MAX) & np.isfinite(fa)
    if not ok.any():
        return -1
    idx = np.flatnonzero(ok)
    rec = T[key].sum(0) / max(T["n_ep"].sum(), 1e-9)
    return int(idx[np.argmax(rec[idx])])


def subject_index(T, i, budget):
    if T["hrs"][i] <= 0:
        return -1
    fa = T["fp"][i] / T["hrs"][i]
    burden = T["wal"][i] / max(T["wtot"][i], 1.0)
    return sweep_stop(fa, burden, budget)


def subject_oracle(T, i, budget, key):
    if T["hrs"][i] <= 0:
        return -1
    fa = T["fp"][i] / T["hrs"][i]
    burden = T["wal"][i] / max(T["wtot"][i], 1.0)
    ok = (fa <= budget) & (burden <= BURDEN_MAX) & np.isfinite(fa)
    if not ok.any():
        return -1
    idx = np.flatnonzero(ok)
    return int(idx[np.argmax(T[key][i][idx])])


def score(T, js, key):
    """js[i] = threshold index for patient i, or -1 for 'stays silent'."""
    S = len(T["n_ep"])
    det = np.zeros(S); fpc = np.zeros(S)
    for i in range(S):
        if js[i] >= 0:
            det[i] = T[key][i, js[i]]
            fpc[i] = T["fp"][i, js[i]]
    ep, h = T["n_ep"].sum(), T["hrs"].sum()
    has = T["n_ep"] > 0
    per_rec = np.where(has, det / np.maximum(T["n_ep"], 1e-9), np.nan)
    per_fa = np.where(T["hrs"] > 0, fpc / np.maximum(T["hrs"], 1e-9), np.nan)
    return dict(recall=det.sum() / max(ep, 1e-9),
                macro=float(np.nanmean(per_rec[has])),
                fa=fpc.sum() / max(h, 1e-9),
                per_rec=per_rec, per_fa=per_fa,
                silent=int((js < 0).sum()))


def fa_for_recall(T, target, key, personal):
    """False alarms per hour needed to reach a given episode recall.

    Both variants sweep down and take the FIRST threshold reaching the target, so the
    reported cost is what the sweep actually pays, not a best-of-179 pick."""
    if not personal:
        rec = T[key].sum(0) / max(T["n_ep"].sum(), 1e-9)
        fa = T["fp"].sum(0) / max(T["hrs"].sum(), 1e-9)
        hit = np.flatnonzero(rec >= target)
        return float(fa[hit[0]]) if len(hit) else np.inf
    S = len(T["n_ep"]); fpc = np.zeros(S); reached = 0; n = 0
    for i in range(S):
        if T["n_ep"][i] <= 0 or T["hrs"][i] <= 0:
            continue
        n += 1
        hit = np.flatnonzero(T[key][i] / T["n_ep"][i] >= target)
        if len(hit):
            reached += 1
            fpc[i] = T["fp"][i, hit[0]]
        else:
            fpc[i] = T["fp"][i, -1]          # pays the full cost, still misses
    if reached < n:
        return np.inf if reached == 0 else float(fpc.sum() / T["hrs"].sum())
    return float(fpc.sum() / T["hrs"].sum())


def main():
    raw = np.load(NPZ, allow_pickle=True)["raw"].item()
    log = []

    def P(s=""):
        print(s, flush=True)
        log.append(s)

    # ------------------------------------------------------------------ #
    inv_det = inv_fp = cells = 0
    for c in raw:
        for a in raw[c]:
            T = raw[c][a][2.0]
            for i in range(len(T["n_ep"])):
                cells += 1
                inv_det += int(np.any(np.diff(T["det"][i]) < 0))
                inv_fp += int(np.any(np.diff(T["fp"][i]) < 0))
    P("=" * 118)
    P("WHO PAYS THE FALSE ALARMS")
    P("=" * 118)
    P(f"\nAlarm-start counts are not monotone in the threshold: {inv_det}/{cells} "
      f"per-patient recall curves and {inv_fp}/{cells} false-alarm curves contain at "
      f"least one inversion,\nbecause lowering a threshold merges neighbouring alarms "
      f"into a single start.  GROUP and PERSONAL therefore stop at the first budget\n"
      f"crossing instead of searching behind it; only ORACLE searches, and it uses the "
      f"test labels to do so.")

    # ------------------------------------------------------------------ #
    P("\n" + "=" * 118)
    P("1.  DISPERSION AT THE PUBLISHED OPERATING POINT")
    P("    One threshold for everybody, swept to the pooled budget.  What does each "
      "patient actually experience?")
    P("=" * 118)
    disp = {}
    for bud in BUDGETS:
        P(f"\n--- pooled budget {int(bud)} false alarms/hour ---")
        P(f"{'cohort':<10}{'arm':<14}{'n':>4}{'pooled':>9}{'median':>9}{'p90':>9}"
          f"{'max':>9}{'max/med':>9}{'over budget':>14}{'zero alarms':>13}")
        P("-" * 118)
        for c in COH:
            if c not in raw:
                continue
            for a in ARMS:
                if a not in raw[c]:
                    continue
                T = raw[c][a][2.0]
                j = group_index(T, bud)
                if j < 0:
                    P(f"{NAME[c]:<10}{SHORT[a]:<14}  no legal threshold")
                    continue
                fa = T["fp"][:, j] / np.maximum(T["hrs"], 1e-9)
                fa = fa[T["hrs"] > 0]
                med = float(np.median(fa)); mx = float(fa.max())
                p90 = float(np.percentile(fa, 90))
                ratio = mx / med if med > 0 else np.inf
                over = int((fa > bud + 1e-9).sum())
                zero = int((fa == 0).sum())
                disp[(c, a, bud)] = dict(med=med, p90=p90, mx=mx, over=over,
                                         zero=zero, n=len(fa))
                rs = f"{ratio:.0f}x" if np.isfinite(ratio) else "inf"
                P(f"{NAME[c]:<10}{SHORT[a]:<14}{len(fa):>4}"
                  f"{T['fp'][:, j].sum() / T['hrs'].sum():>9.1f}{med:>9.1f}"
                  f"{p90:>9.1f}{mx:>9.0f}{rs:>9}"
                  f"{f'{over}/{len(fa)}':>14}{f'{zero}/{len(fa)}':>13}")
            P("-" * 118)

    # ------------------------------------------------------------------ #
    res = {}
    for key, tol, lbl in [("det", 2.0, "MONITORING  (episode caught at all)"),
                          ("tim", 4.0, "CUEING  (caught within 4 s of onset)")]:
        P("\n" + "=" * 118)
        P(f"2.  WHAT PERSONALISATION IS WORTH   --   {lbl}")
        P("=" * 118)
        for bud in BUDGETS:
            P(f"\n--- budget {int(bud)} false alarms/hour, per patient ---")
            P(f"{'cohort':<10}{'arm':<14}"
              f"{'--- sweep to the budget ---':>40}"
              f"{'--- best point behind it (oracle) ---':>44}"
              f"{'PERS-GROUP':>22}")
            P(f"{'':<10}{'':<14}{'GROUP rec  FA/h':>22}{'PERSONAL rec  FA/h':>18}"
              f"{'GROUP rec  FA/h':>24}{'PERSONAL rec  FA/h':>20}"
              f"{'sweep      oracle':>22}")
            P("-" * 128)
            for c in COH:
                if c not in raw:
                    continue
                for a in ARMS:
                    if a not in raw[c]:
                        continue
                    T = raw[c][a][tol]
                    S = len(T["n_ep"])
                    jg = group_index(T, bud)
                    if jg < 0:
                        P(f"{NAME[c]:<10}{SHORT[a]:<14}  no legal group threshold")
                        continue
                    jgo = group_oracle(T, bud, key)
                    g = score(T, np.full(S, jg), key)
                    go = score(T, np.full(S, jgo), key)
                    p = score(T, np.array([subject_index(T, i, bud)
                                           for i in range(S)]), key)
                    o = score(T, np.array([subject_oracle(T, i, bud, key)
                                           for i in range(S)]), key)
                    res[(c, a, key, bud)] = dict(group=g, group_oracle=go,
                                                 personal=p, oracle=o)
                    P(f"{NAME[c]:<10}{SHORT[a]:<14}"
                      f"{g['recall']:>14.3f}{g['fa']:>8.1f}"
                      f"{p['recall']:>10.3f}{p['fa']:>8.1f}"
                      f"{go['recall']:>16.3f}{go['fa']:>8.1f}"
                      f"{o['recall']:>12.3f}{o['fa']:>8.1f}"
                      f"{p['recall'] - g['recall']:>+13.3f}"
                      f"{o['recall'] - go['recall']:>+9.3f}")
                P("-" * 118)

    # ------------------------------------------------------------------ #
    P("\n" + "=" * 118)
    P("3.  DOES THE REPRESENTATION ABSORB THE PERSONALISATION?")
    P("    If an arm's features already remove the between-patient offset, the gain "
      "from giving every")
    P("    patient their own threshold should be SMALLER for that arm than for the "
      "plainer one it is")
    P("    compared against.")
    P("=" * 118)
    for key, lbl in [("det", "MONITORING"), ("tim", "CUEING 4 s")]:
        for bud in BUDGETS:
            P(f"\n--- {lbl}, budget {int(bud)} FA/h:  PERSONAL minus GROUP "
              f"episode recall, then the worst patient's FA/h under each arm ---")
            P(f"{'cohort':<12}" + "".join(SHORT[a][:15].rjust(16) for a in ARMS)
              + "  |" + "".join(("max " + SHORT[a][:9]).rjust(15) for a in ARMS))
            P("-" * (12 + 31 * len(ARMS) + 2))
            rows, mxs = [], []
            for c in COH:
                v, m = [], []
                for a in ARMS:
                    r = res.get((c, a, key, bud))
                    d = disp.get((c, a, bud))
                    v.append(np.nan if r is None
                             else r["personal"]["recall"] - r["group"]["recall"])
                    m.append(np.nan if d is None else d["mx"])
                if all(np.isnan(x) for x in v):
                    continue
                rows.append(v); mxs.append(m)
                P(f"{NAME[c]:<12}"
                  + "".join(("--" if x != x else f"{x:+.3f}").rjust(16) for x in v)
                  + "  |"
                  + "".join(("--" if x != x else f"{x:.0f}").rjust(15) for x in m))
            if rows:
                mv = np.nanmean(np.array(rows, float), 0)
                mm = np.nanmean(np.array(mxs, float), 0)
                P("-" * (12 + 31 * len(ARMS) + 2))
                P(f"{'MEAN':<12}"
                  + "".join(f"{x:+.3f}".rjust(16) for x in mv)
                  + "  |" + "".join(f"{x:.0f}".rjust(15) for x in mm))

    # ------------------------------------------------------------------ #
    P("\n" + "=" * 118)
    P("4.  HOW MANY PATIENTS ARE ACTUALLY SERVED")
    P("    Patients reaching episode recall >= 0.50 at the stated budget, and the "
      "hours of freeze-free")
    P("    recording each one has -- the ceiling on how long any calibration walk "
      "could possibly be.")
    P("=" * 118)
    for bud in BUDGETS:
        P(f"\n--- budget {int(bud)} FA/h ---")
        P(f"{'cohort':<12}{'n':>4}{'non-FoG h/patient':>20}"
          + "".join((SHORT[a][:9] + " g/p").rjust(18) for a in ARMS))
        P("-" * (36 + 18 * len(ARMS)))
        for c in COH:
            if c not in raw:
                continue
            cells_, hrs = [], None
            for a in ARMS:
                if a not in raw[c]:
                    cells_.append("-"); continue
                T = raw[c][a][2.0]
                hrs = T["hrs"]
                S = len(T["n_ep"]); has = T["n_ep"] > 0
                jg = group_index(T, bud)
                jp = np.array([subject_index(T, i, bud) for i in range(S)])
                rg = np.where(has, T["det"][:, jg] / np.maximum(T["n_ep"], 1e-9), 0)
                rp = np.array([T["det"][i, jp[i]] / max(T["n_ep"][i], 1e-9)
                               if jp[i] >= 0 and has[i] else 0.0 for i in range(S)])
                n = int(has.sum())
                cells_.append(f"{int((rg[has] >= 0.5).sum())}/{n}"
                              f" -> {int((rp[has] >= 0.5).sum())}/{n}")
            if hrs is None:
                continue
            hs = f"{np.median(hrs):.2f} med, {hrs.max():.1f} max"
            P(f"{NAME[c]:<12}{len(hrs):>4}{hs:>20}"
              + "".join(x.rjust(18) for x in cells_))

    # ------------------------------------------------------------------ #
    P("\n" + "=" * 118)
    P("5.  HOW LONG MUST THE CALIBRATION WALK BE?")
    P("    PERSONAL above assumes each patient's false-alarm curve is known exactly. "
      "A real onboarding walk")
    P("    estimates it from a few minutes.  Here the calibration period is simulated "
      "as a random thinning of that")
    P("    patient's own alarms: each alarm is kept with probability T/(their non-FoG "
      "hours), using ONE inclusion")
    P("    draw per patient per replicate so the nesting of alarm sets across "
      "thresholds is preserved.  The")
    P("    threshold is chosen from the NOISY curve and scored on the TRUE one.  "
      "200 replicates.")
    P("")
    P("    Read the pairs as recall / realised FA per hour.  A short walk buys recall "
      "by UNDERSHOOTING the")
    P("    threshold, so the budget is silently broken; that is the failure, not the "
      "recall.")
    P("=" * 118)
    rng = np.random.default_rng(0)
    CAL_MIN = [0.5, 1.0, 2.0, 5.0, 15.0, 60.0]
    R = 200
    cal = {}
    for bud in [5.0, 20.0]:
        P(f"\n--- MONITORING, budget {int(bud)} FA/h.  recall / realised FA per hour "
          f"(bold breach = FA above budget) ---")
        hdr = "".join((f"{m:g} min").rjust(16) for m in CAL_MIN)
        P(f"{'cohort':<10}{'arm':<14}{'GROUP':>16}" + hdr + f"{'PERFECT':>16}")
        P("-" * 130)
        for c in COH:
            if c not in raw:
                continue
            for a_ in ARMS:
                if a_ not in raw[c]:
                    continue
                T = raw[c][a_][2.0]
                S = len(T["n_ep"]); ep = T["n_ep"].sum(); H = T["hrs"].sum()
                jg = group_index(T, bud)
                gcell = f"{T['det'][:, jg].sum() / ep:.3f}/{T['fp'][:, jg].sum() / H:.1f}"
                jperf = np.array([subject_index(T, i, bud) for i in range(S)])
                pd_ = sum(T["det"][i, jperf[i]] for i in range(S) if jperf[i] >= 0)
                pf_ = sum(T["fp"][i, jperf[i]] for i in range(S) if jperf[i] >= 0)
                pcell = f"{pd_ / ep:.3f}/{pf_ / H:.1f}"
                cells_ = []
                for m in CAL_MIN:
                    Th = m / 60.0
                    sd = sf = 0.0; breach = 0.0
                    for _ in range(R):
                        d = f = 0.0; br = 0
                        for i in range(S):
                            if T["hrs"][i] <= 0:
                                continue
                            fpm = np.maximum.accumulate(T["fp"][i]).astype(int)
                            tot = int(fpm[-1])
                            # a walk cannot be longer than the freeze-free recording
                            # that exists; the exposure the rate is divided by is the
                            # exposure that was actually observed
                            exp_h = min(Th, float(T["hrs"][i]))
                            pr = exp_h / float(T["hrs"][i])
                            if tot > 0:
                                inc = np.cumsum(rng.random(tot) < pr)
                                obs = np.where(fpm > 0, inc[np.maximum(fpm - 1, 0)], 0)
                            else:
                                obs = np.zeros(len(fpm))
                            burden = T["wal"][i] / max(T["wtot"][i], 1.0)
                            j = sweep_stop(obs / exp_h, burden, bud)
                            if j < 0:
                                continue
                            d += T["det"][i, j]; f += T["fp"][i, j]
                            br += int(T["fp"][i, j] / T["hrs"][i] > bud + 1e-9)
                        sd += d; sf += f; breach += br
                    rec = sd / R / ep; fa = sf / R / H
                    nsub = int((T["hrs"] > 0).sum())
                    cal[(c, a_, bud, m)] = (rec, fa, breach / R / nsub)
                    cells_.append(f"{rec:.3f}/{fa:.1f}"
                                  + ("*" if fa > bud + 1e-9 else ""))
                P(f"{NAME[c]:<10}{SHORT[a_]:<14}{gcell:>16}"
                  + "".join(x.rjust(16) for x in cells_) + f"{pcell:>16}")
            P("-" * 130)
        P("  * realised pooled false-alarm rate is ABOVE the budget the calibration "
          "was asked to hit.")
        P("\n  share of patients individually over budget, averaged over replicates:")
        P(f"{'cohort':<10}{'arm':<14}" + "".join((f"{m:g} min").rjust(11)
                                                 for m in CAL_MIN))
        for c in COH:
            if c not in raw:
                continue
            for a_ in ARMS:
                if (c, a_, bud, CAL_MIN[0]) not in cal:
                    continue
                P(f"{NAME[c]:<10}{SHORT[a_]:<14}"
                  + "".join(f"{cal[(c, a_, bud, m)][2] * 100:>10.0f}%"
                            for m in CAL_MIN))

    # ------------------------------------------------------------------ #
    P("\n" + "=" * 118)
    P("6.  SIGNIFICANCE ACROSS THE SIX COHORTS  (exact Wilcoxon signed-rank, n = 6;")
    P("    the smallest attainable two-sided p is 0.031)")
    P("=" * 118)
    for key, lbl in [("det", "MONITORING"), ("tim", "CUEING 4 s")]:
        for bud in BUDGETS:
            P(f"\n--- {lbl}, budget {int(bud)} FA/h ---")
            gains = {}
            for a in ARMS:
                d = [res[(c, a, key, bud)]["personal"]["recall"]
                     - res[(c, a, key, bud)]["group"]["recall"]
                     for c in COH if (c, a, key, bud) in res]
                do = [res[(c, a, key, bud)]["oracle"]["recall"]
                      - res[(c, a, key, bud)]["group_oracle"]["recall"]
                      for c in COH if (c, a, key, bud) in res]
                gains[a] = np.array(d)
                if len(d) >= 5:
                    P(f"  PERSONAL > GROUP, {SHORT[a]:<14} sweep  median "
                      f"{np.median(d):+.3f}  p = {wilcoxon_exact(d):.3f}"
                      f"   |  oracle-vs-oracle  median {np.median(do):+.3f}"
                      f"  p = {wilcoxon_exact(do):.3f}")
            if (len(ARMS) >= 2 and
                    len(gains[ARMS[0]]) == len(gains[ARMS[1]]) >= 5):
                dd = gains[ARMS[0]] - gains[ARMS[1]]
                P(f"  gain(K0) - gain(K1): median {np.median(dd):+.3f}   "
                  f"p = {wilcoxon_exact(dd):.3f}   "
                  f"[{int((dd > 0).sum())}/{len(dd)} cohorts need less "
                  f"personalisation with per-axis features]")

    out = os.path.join(DATA, OUT + ".log")
    with open(out, "w") as fh:
        fh.write("\n".join(log) + "\n")
    np.savez(os.path.join(DATA, OUT + ".npz"), res=np.array(res, dtype=object),
             disp=np.array(disp, dtype=object), cal=np.array(cal, dtype=object))
    P(f"\nsaved {out} and {OUT}.npz")


if __name__ == "__main__":
    import sys
    # fog_personal_fa.py [stats_npz] [out_stem] [arm ...]
    # with no arguments it runs the six-cohort axis tables written by fog_stats.py
    if len(sys.argv) > 1:
        NPZ = sys.argv[1]
        _z = np.load(NPZ, allow_pickle=True)["raw"].item()
        COH = list(_z.keys())
        NAME = {c: c for c in COH}
        ARMS = list(dict.fromkeys(a for c in COH for a in _z[c]))
        SHORT = {a: a[:14] for a in ARMS}
        BUDGETS = [5.0, 10.0, 20.0]
    if len(sys.argv) > 2:
        OUT = sys.argv[2]
    main()
