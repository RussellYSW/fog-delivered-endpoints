"""Which wearable sensors earn their place, and which do not.

WearGait-PD instruments each participant with thirteen inertial units and a pair of
pressure sensing insoles. No one would wear fourteen devices, so the question a device
designer needs answered is not whether more sensors help but which few to keep. This file
answers it three ways, in increasing order of how much selection each involves, so that a
reader can judge how much of the result is search.

    single device     each of the fourteen scored on its own. No selection at all.
    drop one          each removed from the full set in turn. No selection either, and it
                      identifies sensors that contribute nothing that the rest do not.
    forward search    devices added one at a time, each step keeping whichever addition
                      most improves the primary endpoint. This does select on the scored
                      data and is reported as an upper bound, together with the order in
                      which sensors entered, which is the part a designer can use.

Everything is leave-one-subject-out, thresholds are swept per participant and stopped at
the last value before a cap of eight false alarms per non-freezing hour, and both endpoints
are reported: episode recall for a monitor, and a cue delivered within four seconds of
onset for a cueing device.

    python fog_sensor_sites.py
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections
import os
import sys
import time
import warnings

import numpy as np

import fog_common as F
import fog_multimodal_weargait as W

warnings.filterwarnings("ignore")

CAP = 8.0
KEEP = 6                    # depth of the forward search
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                   "sensor_sites.txt")


def devices(names):
    """Map each sensor to the feature columns it owns."""
    d = collections.OrderedDict()
    d["Insoles"] = np.array([n.startswith("pr_") for n in names])
    locs = sorted({n.split("_", 1)[1].rsplit("_", 2)[0] for n in names
                   if n.startswith("imu_")})
    for L in locs:
        d[L] = np.array([n.startswith("imu_" + L + "_") for n in names])
    return d


def evaluate(recs, sel, subs):
    """Leave-one-subject-out, then sweep each participant's threshold to the cap."""
    for r in recs:
        r.pop("p", None)
    W.run(recs, sel)
    by = collections.defaultdict(list)
    for r in recs:
        by[r["subj"]].append(r)
    pooled = np.concatenate([r["p"] for r in recs])
    q = np.unique(np.concatenate([np.geomspace(1e-4, 0.5, 40), np.linspace(0.5, 1.0, 10)]))
    G = np.quantile(pooled, 1 - q)
    det = tim = ep = 0
    fp = 0.0
    hrs = 0.0
    for s, rows in by.items():
        best = None
        for th in G:
            d = t = e = f = 0
            h = 0.0
            for r in rows:
                a = F.alarm_starts(r["p"], r["t"], th, n_of_m=W.CONF,
                                   thr_lo=th * 0.9, refractory=3.0)
                h += r["nonfog_h"]
                ok = np.zeros(len(a), bool)
                for on, off in r["ivs"]:
                    e += 1
                    if len(a):
                        m = (a >= on - 0.5) & (a <= off + W.WIN)
                        ok |= m
                        if m.any():
                            d += 1
                            t += int(a[m].min() - on <= 4.0)
                f += int((~ok).sum()) if len(a) else 0
            if h > 0 and f / h > CAP:
                break
            best = (d, t, e, f, h)
        if best is None:
            continue
        det += best[0]; tim += best[1]; ep += best[2]
        fp += best[3]; hrs += best[4]
    return (det / max(ep, 1), tim / max(ep, 1), fp / max(hrs, 1e-9))


def main():
    log = []
    def say(x=""):
        log.append(x)
        print(x, flush=True)

    recs, names, owner = W.load(False)
    recs = W.normalise(recs)
    ep = collections.Counter()
    for r in recs:
        ep[r["subj"]] += len(r["ivs"])
    recs = [r for r in recs if ep[r["subj"]] >= W.MIN_EP]
    subs = sorted({r["subj"] for r in recs})
    D = devices(names)
    say(f"WearGait-PD: {len(subs)} participants, {sum(len(r['ivs']) for r in recs)} "
        f"episodes, {len(D)} wearable devices, {len(names)} features")
    say(f"All arms swept to a cap of {CAP:.0f} false alarms per non-freezing hour.")

    t0 = time.time()
    say("\n" + "=" * 74)
    say("EACH DEVICE ALONE")
    say("=" * 74)
    say(f"{'device':<18}{'features':>9}{'episode recall':>16}{'cue within 4 s':>16}{'FA/h':>8}")
    single = {}
    for nm, sel in D.items():
        mo, cu, fa = evaluate(recs, sel, subs)
        single[nm] = (mo, cu)
        say(f"{nm:<18}{int(sel.sum()):>9}{mo:>16.3f}{cu:>16.3f}{fa:>8.1f}")

    full = np.ones(len(names), bool)
    fmo, fcu, ffa = evaluate(recs, full, subs)
    say("\n" + "=" * 74)
    say("REMOVING ONE DEVICE FROM THE FULL SET")
    say("=" * 74)
    say(f"all fourteen: episode recall {fmo:.3f}, cue within 4 s {fcu:.3f}, {ffa:.1f} FA/h")
    say(f"{'device removed':<18}{'episode recall':>16}{'change':>9}"
        f"{'cue within 4 s':>16}{'change':>9}")
    drop = {}
    for nm, sel in D.items():
        mo, cu, fa = evaluate(recs, full & ~sel, subs)
        drop[nm] = (mo - fmo, cu - fcu)
        say(f"{nm:<18}{mo:>16.3f}{mo - fmo:>+9.3f}{cu:>16.3f}{cu - fcu:>+9.3f}")

    say("\n" + "=" * 74)
    say("FORWARD SEARCH, selected on the scored data and therefore an upper bound")
    say("=" * 74)
    say(f"{'step':<6}{'device added':<18}{'episode recall':>16}{'cue within 4 s':>16}{'FA/h':>8}")
    chosen, cur = [], np.zeros(len(names), bool)
    for step in range(KEEP):
        best = None
        for nm, sel in D.items():
            if nm in chosen:
                continue
            mo, cu, fa = evaluate(recs, cur | sel, subs)
            if best is None or cu > best[1] or (cu == best[1] and mo > best[2]):
                best = (nm, cu, mo, fa, sel)
        nm, cu, mo, fa, sel = best
        chosen.append(nm)
        cur = cur | sel
        say(f"{step + 1:<6}{nm:<18}{mo:>16.3f}{cu:>16.3f}{fa:>8.1f}")
    say(f"\nfour devices reach cue within 4 s of "
        f"{evaluate(recs, np.zeros(len(names), bool) | np.logical_or.reduce([D[c] for c in chosen[:4]]), subs)[1]:.3f} "
        f"against {fcu:.3f} for all fourteen")
    say(f"({time.time() - t0:.0f}s)")
    open(OUT, "w").write("\n".join(log) + "\n")
    print("saved", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
