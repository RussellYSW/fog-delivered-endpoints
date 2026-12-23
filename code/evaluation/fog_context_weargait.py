"""Activity context in WearGait-PD: where false alarms arise, which freezes are caught, and what
activity-specific thresholds could add.

Uses the cached all-device detector scores (data/outcome_cache.npz, thresholds swept per participant
to 8 false alarms per non-freezing hour) and the GeneralEvent activity annotation of each recording.

  1. False alarms per hour of freeze-free time spent in each activity.
  2. Detection and cueing of episodes by the activity at onset.
  3. Two thresholds per participant (turning against everything else): (a) label-free, each context
     swept to the same false-alarm rate per hour of its own time; (b) oracle, the pair with the most
     detected episodes within the total budget, an upper bound.

    python fog_context_weargait.py
-> data/context_weargait.txt
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections, glob, os, warnings
import numpy as np, pandas as pd
import fog_common as F
import fog_multimodal_weargait as M
import fog_two_device_weargait as WG
import fog_predict_common as P

warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
CAP = 8.0
CTX = {"Turn": "turning", "TurnToSit": "turning", "Walk": "walking", "TandemWalk": "walking",
       "SitToStand": "transfer", "Sitting": "sitting", "Standing": "standing"}
q = np.unique(np.concatenate([np.geomspace(1e-4, .5, 40), np.linspace(.5, 1., 10)]))


def context_of(labels):
    out = np.array([CTX.get(l, "balance or unlabelled" if l not in ("nan", "unlabeled") else "unlabelled") for l in labels], dtype=object)
    return out


def load():
    z = np.load(os.path.join(DATA, "outcome_cache.npz"), allow_pickle=True)
    files = [f for f in sorted(glob.glob(os.path.join(WG.ROOT, "*.csv"))) if "_mat" not in os.path.basename(f) and "Demographic" not in os.path.basename(f)]
    by_subj = collections.defaultdict(list)
    for f in files: by_subj[os.path.basename(f).split("_")[0]].append(f)
    nrows = {}
    recs = []
    for r in z["traces"]:
        t = r["t"].astype(float); p = r["p"].astype(float)
        cands = []
        for f in by_subj[r["subj"]]:
            if f not in nrows:
                with open(f) as fh: nrows[f] = sum(1 for _ in fh) - 1
            if abs(nrows[f] / M.SR - (t[-1] + M.HOP)) < 1.0: cands.append(f)
        if len(cands) != 1: continue
        ge = pd.read_csv(cands[0], usecols=["GeneralEvent"])["GeneralEvent"].astype(str).to_numpy()
        ctx_s = context_of(ge)                                    # per sample
        idx = np.clip(np.round(t * M.SR).astype(int), 0, len(ge) - 1)
        recs.append(dict(subj=r["subj"], t=t, p=p, ivs=[tuple(map(float, iv)) for iv in r["ivs"]], thr=float(r["thr"]),
                         ctx=ctx_s[idx], ctx_s=ctx_s, nonfog_h=float(r["nonfog_h"]) if "nonfog_h" in r else np.nan))
    return recs


def alarms_ctx(r, th_fn):
    """Alarm starts with a threshold that may depend on the window's context (score divided by its threshold)."""
    thr = np.array([th_fn(c) for c in r["ctx"]], float)
    qn = r["p"] / thr
    return F.alarm_starts(qn, r["t"], 1.0, n_of_m=M.CONF, thr_lo=0.9, refractory=3.0)


def score_rows(rows, th_fn):
    fp_by = collections.Counter(); lat, dur, onset_ctx = [], [], []
    for r in rows:
        a = alarms_ctx(r, th_fn)
        ok = np.zeros(len(a), bool)
        for on, off in r["ivs"]:
            hit = ((a >= on - .5) & (a <= off + M.WIN)) if len(a) else np.zeros(0, bool)
            if len(a): ok |= hit
            lat.append(float(a[hit].min() - on) if hit.any() else np.nan); dur.append(off - on)
            i0 = int(round(on * M.SR)); seg = r["ctx_s"][max(i0 - int(M.SR), 0): i0 + int(M.SR)]
            seg = [c for c in seg if c != "unlabelled"]
            onset_ctx.append(collections.Counter(seg).most_common(1)[0][0] if seg else "unlabelled")
        for x in (a[~ok] if len(a) else []):
            fp_by[r["ctx"][int(np.argmin(np.abs(r["t"] - x)))]] += 1
    return np.array(lat), np.array(dur), np.array(onset_ctx, dtype=object), fp_by


def freezefree_hours(rows):
    h = collections.Counter()
    for r in rows:
        infog = np.zeros(len(r["ctx_s"]), bool)
        for on, off in r["ivs"]:
            infog[int(on * M.SR):int(off * M.SR)] = True
        for c, n in collections.Counter(r["ctx_s"][~infog]).items():
            h[c] += n / M.SR / 3600
    return h


def main():
    recs = load()
    by = collections.defaultdict(list)
    for r in recs: by[r["subj"]].append(r)
    G_ALL = np.quantile(np.concatenate([r["p"] for r in recs]), 1 - q)
    L = [f"WearGait-PD, all-device detector, {len(by)} participants, {sum(len(r['ivs']) for r in recs)} episodes, "
         f"{len(recs)} recordings; per-participant thresholds from the main analysis (cap {CAP:g} false alarms per non-freezing hour)", ""]

    # 1 and 2: the published operating point, split by activity
    lat, dur, octx, fp_by = [], [], [], collections.Counter()
    for s, rows in by.items():
        th = rows[0]["thr"]
        l, d, oc, fb = score_rows(rows, lambda c, th=th: th)
        lat.append(l); dur.append(d); octx.append(oc); fp_by.update(fb)
    lat = np.concatenate(lat); dur = np.concatenate(dur); octx = np.concatenate(octx)
    hrs = freezefree_hours(recs)
    fp20 = collections.Counter()
    for s_, rows in by.items():
        chosen = None
        for th in G_ALL:
            _, _, _, fb = score_rows(rows, lambda c, th=th: th)
            hh = sum(freezefree_hours(rows).values())
            if hh > 0 and sum(fb.values()) / hh > 20.0:
                chosen = chosen if chosen is not None else th; break
            chosen = th
        _, _, _, fb = score_rows(rows, lambda c, th=chosen: th); fp20.update(fb)
    L.append("1. False alarms by the activity in progress when the alarm started (caps 8 and 20 per non-freezing hour)")
    L.append(f"   {'activity':<24}{'freeze-free h':>14}{'FA, cap 8':>10}{'per hour':>9}{'FA, cap 20':>12}{'per hour':>9}")
    for c in sorted(hrs, key=lambda k: -hrs[k]):
        r8 = fp_by.get(c, 0) / hrs[c] if hrs[c] > 0 else float("nan"); r20 = fp20.get(c, 0) / hrs[c] if hrs[c] > 0 else float("nan")
        L.append(f"   {c:<24}{hrs[c]:>14.2f}{fp_by.get(c, 0):>10d}{r8:>9.1f}{fp20.get(c, 0):>12d}{r20:>9.1f}")
    Hh = sum(hrs.values())
    L.append(f"   {'all':<24}{Hh:>14.2f}{sum(fp_by.values()):>10d}{sum(fp_by.values()) / Hh:>9.1f}{sum(fp20.values()):>12d}{sum(fp20.values()) / Hh:>9.1f}")
    L.append("")
    L.append("2. Episodes by the activity at onset")
    L.append(f"   {'activity':<24}{'episodes':>9}{'median dur':>11}{'recall':>8}{'cue<=4 s':>9}{'cue<end':>8}{'med lat':>8}")
    ep_ctx = {}
    for c in sorted(set(octx), key=lambda k: -(octx == k).sum()):
        m = octx == c; e = P.endpoints(lat[m], dur[m])
        L.append(f"   {c:<24}{int(m.sum()):>9}{np.median(dur[m]):>11.1f}{e['recall']:>8.3f}{e['cue4']:>9.3f}{np.mean(lat[m] <= dur[m]):>8.3f}{e['lat_med']:>8.1f}")
        ep_ctx[c] = (int(m.sum()), e["recall"], e["cue4"])
    e = P.endpoints(lat, dur)
    L.append(f"   {'all':<24}{len(lat):>9}{np.median(dur):>11.1f}{e['recall']:>8.3f}{e['cue4']:>9.3f}{np.mean(lat <= dur):>8.3f}{e['lat_med']:>8.1f}")
    L.append("")

    # 3: two thresholds per participant, turning against everything else
    G = G_ALL
    def total(rows, th_fn):
        l, d, _, fb = score_rows(rows, th_fn); return l, d, sum(fb.values())
    out = {}
    for mode in ("one threshold", "label-free, equal rate per context", "oracle pair, upper bound"):
        lat_all, dur_all, fp_all, hrs_all = [], [], 0, 0.0
        for s, rows in by.items():
            hrs_s = freezefree_hours(rows); H = sum(hrs_s.values()); hrs_all += H
            h_turn = hrs_s.get("turning", 0.0); h_other = H - h_turn
            if mode == "one threshold":
                th_fn = lambda c, th=rows[0]["thr"]: th
            elif mode.startswith("label-free"):
                # greedy, false alarms only: start both contexts at the strictest threshold, and at each step
                # lower the threshold of the context currently delivering the lower false-alarm rate per hour of
                # its own time; stop before the pooled rate would exceed the cap
                ii = {"turning": 0, "other": 0}
                def fn_of(ii):
                    return lambda c, a=G[ii["turning"]], b=G[ii["other"]]: a if c == "turning" else b
                def fa_split(fn):
                    _, _, _, fb = score_rows(rows, fn)
                    ft = fb.get("turning", 0); return ft, sum(fb.values()) - ft, sum(fb.values())
                while True:
                    ft, fo, tot = fa_split(fn_of(ii))
                    rt = ft / h_turn if h_turn > 0 else np.inf; ro = fo / h_other if h_other > 0 else np.inf
                    nxt = "turning" if rt <= ro else "other"
                    if ii[nxt] + 1 >= len(G): nxt = "other" if nxt == "turning" else "turning"
                    if ii[nxt] + 1 >= len(G): break
                    trial = dict(ii); trial[nxt] += 1
                    _, _, tot2 = fa_split(fn_of(trial))
                    if H > 0 and tot2 / H > CAP: break
                    ii = trial
                th_fn = fn_of(ii)
            else:
                best = None
                for th_t in G[::2]:
                    for th_o in G[::2]:
                        fn = lambda c, a=th_t, b=th_o: a if c == "turning" else b
                        l, d, fp = total(rows, fn)
                        if H > 0 and fp / H > CAP: continue
                        det = int(np.isfinite(l).sum())
                        if best is None or det > best[0]: best = (det, fn)
                th_fn = best[1] if best else (lambda c, th=rows[0]["thr"]: th)
            l, d, fp = total(rows, th_fn)
            lat_all.append(l); dur_all.append(d); fp_all += fp
        l = np.concatenate(lat_all); d = np.concatenate(dur_all); e = P.endpoints(l, d)
        out[mode] = dict(e, fa=fp_all / hrs_all, cue_end=float(np.mean(l <= d)))
    L.append("3. Two thresholds per participant, turning against everything else, total budget unchanged")
    L.append(f"   {'policy':<38}{'recall':>8}{'cue<=4 s':>9}{'cue<end':>8}{'FA/h':>6}   short recall/cue  long recall/cue")
    for mode, e in out.items():
        L.append(f"   {mode:<38}{e['recall']:>8.3f}{e['cue4']:>9.3f}{e['cue_end']:>8.3f}{e['fa']:>6.1f}   "
                 f"{e['recall_short']:.2f}/{e['cue4_short']:.2f} (n={e['n_short']})   {e['recall_long']:.2f}/{e['cue4_long']:.2f} (n={e['n_long']})")
    txt = "\n".join(L); open(os.path.join(DATA, "context_weargait.txt"), "w").write(txt + "\n"); print(txt)


if __name__ == "__main__":
    main()
