"""Turning detected from the gyroscope, not from annotation, and what it buys the detector.

Turning is taken from the lower-back (WearGait-PD, FoG-STAR) or shank (Turning cohort) gyroscope as the
angular velocity about the gravity axis: yaw = gyro . g_hat, with g_hat the low-passed accelerometer
direction. A window is 'turning' when |yaw| smoothed over 0.5 s exceeds YAW_THR deg/s, a fixed rule set
before looking at any label (El-Gohary et al. used 15 deg/s). No freezing or activity annotation is used
to derive the context.

  WearGait-PD  agreement of detected turning with the GeneralEvent labels; the two-threshold policy of
               fog_context_weargait.py rerun with detected instead of annotated turning
  FoG-STAR,    per-axis detector (six-cohort pipeline, 20 false alarms per non-freezing hour): one
  Turning      threshold against a label-free turning/other pair chosen from false alarms alone

    python fog_context_gyro.py
-> data/context_gyro.txt, data/context_gyro.npz
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections, glob, os, time, warnings
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
import fog_common as F
import fog_stageK as K
import fog_stageK6 as K6
import fog_predict_common as P
import fog_multimodal_weargait as M
import fog_context_weargait as CW
import rec_extra as RE

warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
YAW_THR = 15.0          # deg/s
SMOOTH_S = 0.5
CAP_WG, BUDGET6 = 8.0, 20.0
q = np.unique(np.concatenate([np.geomspace(1e-4, .5, 40), np.linspace(.5, 1., 10)]))


def yaw_rate(acc, gyr, sr):
    """Angular velocity about gravity, deg/s, smoothed over SMOOTH_S."""
    k = max(int(sr * 1.0), 1)
    g = np.stack([np.convolve(acc[:, j], np.ones(k) / k, mode="same") for j in range(3)], 1)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    yaw = np.abs((gyr * g).sum(1))
    if np.nanpercentile(yaw, 99) < 12:          # radians per second
        yaw = np.degrees(yaw)
    k2 = max(int(sr * SMOOTH_S), 1)
    return np.convolve(np.nan_to_num(yaw), np.ones(k2) / k2, mode="same")


def greedy_pair(rows, G, ctx_key, H, h_turn, cap, score_fn):
    """Label-free: both contexts start strict; lower the one with the lower false-alarm rate per hour of its own
    time; stop before the pooled rate would exceed cap. Returns the threshold function."""
    ii = {"turning": 0, "other": 0}
    fn_of = lambda ii: (lambda c, a=G[ii["turning"]], b=G[ii["other"]]: a if c == "turning" else b)
    def fa_split(fn):
        fb = score_fn(rows, fn)
        ft = fb.get("turning", 0); return ft, sum(fb.values()) - ft, sum(fb.values())
    h_other = H - h_turn
    while True:
        ft, fo, tot = fa_split(fn_of(ii))
        rt = ft / h_turn if h_turn > 0 else np.inf; ro = fo / h_other if h_other > 0 else np.inf
        nxt = "turning" if rt <= ro else "other"
        if ii[nxt] + 1 >= len(G): nxt = "other" if nxt == "turning" else "turning"
        if ii[nxt] + 1 >= len(G): break
        trial = dict(ii); trial[nxt] += 1
        if H > 0 and fa_split(fn_of(trial))[2] / H > cap: break
        ii = trial
    return fn_of(ii)


# ------------------------------------------------------------------------------------------ #
def weargait(L, res):
    recs = CW.load()
    files = [f for f in sorted(glob.glob(os.path.join(CW.WG.ROOT, "*.csv"))) if "_mat" not in os.path.basename(f) and "Demographic" not in os.path.basename(f)]
    by_subj = collections.defaultdict(list)
    for f in files: by_subj[os.path.basename(f).split("_")[0]].append(f)
    nrows = {}
    agree = []; example = None; best_turn = -1
    for r in recs:
        t = r["t"]
        cands = []
        for f in by_subj[r["subj"]]:
            if f not in nrows:
                with open(f) as fh: nrows[f] = sum(1 for _ in fh) - 1
            if abs(nrows[f] / M.SR - (t[-1] + M.HOP)) < 1.0: cands.append(f)
        d = pd.read_csv(cands[0], usecols=[f"LowerBack_{k}_{a}" for k in ("Acc", "Gyr") for a in "XYZ"])
        acc = d[[f"LowerBack_Acc_{a}" for a in "XYZ"]].to_numpy(float); gyr = d[[f"LowerBack_Gyr_{a}" for a in "XYZ"]].to_numpy(float)
        yaw = yaw_rate(acc, gyr, M.SR)
        det_s = yaw > YAW_THR
        idx = np.clip(np.round(t * M.SR).astype(int), 0, len(yaw) - 1)
        lab_turn_s = (r["ctx_s"] == "turning"); lab_turn_w = (r["ctx"] == "turning")
        r["yaw"] = yaw; r["det_s"] = det_s; r["lab_turn_s"] = lab_turn_s
        r["ctx_det"] = np.where(det_s[idx], "turning", "other").astype(object)
        r["ctx_det_s"] = np.where(det_s, "turning", "other").astype(object)
        known = r["ctx"] != "unlabelled"
        agree.append((det_s[idx][known], lab_turn_w[known], yaw[idx][known]))
        if lab_turn_s.sum() > best_turn:
            best_turn = int(lab_turn_s.sum()); example = dict(file=os.path.basename(cands[0]), yaw=yaw, lab=lab_turn_s, det=det_s, sr=M.SR)
    det = np.concatenate([a[0] for a in agree]); lab = np.concatenate([a[1] for a in agree]); yv = np.concatenate([a[2] for a in agree])
    sens = (det & lab).sum() / lab.sum(); spec = (~det & ~lab).sum() / (~lab).sum()
    L += [f"WearGait-PD: turning from the lower-back gyroscope, |yaw| > {YAW_THR:g} deg/s smoothed over {SMOOTH_S:g} s, "
          f"against GeneralEvent Turn/TurnToSit on {len(lab)} labelled 0.25 s windows ({len(recs)} recordings)",
          f"  sensitivity {sens:.3f}, specificity {spec:.3f}, labelled turning windows {int(lab.sum())}, detected {int(det.sum())}",
          f"  median |yaw| during labelled turning {np.median(yv[lab]):.1f} deg/s, elsewhere {np.median(yv[~lab]):.1f} deg/s"]
    curve = []
    for thr in (5, 10, 15, 20, 25, 30, 40, 50, 60):
        dd = yv > thr; curve.append((thr, (dd & lab).sum() / lab.sum(), (~dd & ~lab).sum() / (~lab).sum()))
    L.append("  threshold sweep (deg/s: sensitivity, specificity): " + "  ".join(f"{a:g}: {b:.2f}, {c:.2f}" for a, b, c in curve))
    res["wg_curve"] = curve; res["wg_agree"] = (sens, spec); res["wg_example"] = example
    # policies with detected turning
    by = collections.defaultdict(list)
    for r in recs: by[r["subj"]].append(r)
    G = np.quantile(np.concatenate([r["p"] for r in recs]), 1 - q)
    def score_fn_factory(ctx_key):
        def fn(rows, th_fn):
            fb = collections.Counter()
            for r in rows:
                thr = np.array([th_fn(c) for c in r[ctx_key]], float)
                a = F.alarm_starts(r["p"] / thr, r["t"], 1.0, n_of_m=M.CONF, thr_lo=0.9, refractory=3.0)
                ok = np.zeros(len(a), bool)
                for on, off in r["ivs"]:
                    if len(a): ok |= (a >= on - .5) & (a <= off + M.WIN)
                for x in (a[~ok] if len(a) else []):
                    fb[r[ctx_key][int(np.argmin(np.abs(r["t"] - x)))]] += 1
            return fb
        return fn
    def episodes_under(rows, th_fn, ctx_key):
        lat, dur = [], []
        for r in rows:
            thr = np.array([th_fn(c) for c in r[ctx_key]], float)
            a = F.alarm_starts(r["p"] / thr, r["t"], 1.0, n_of_m=M.CONF, thr_lo=0.9, refractory=3.0)
            for on, off in r["ivs"]:
                hit = ((a >= on - .5) & (a <= off + M.WIN)) if len(a) else np.zeros(0, bool)
                lat.append(float(a[hit].min() - on) if hit.any() else np.nan); dur.append(off - on)
        return np.array(lat), np.array(dur)
    L.append(f"  two thresholds per participant at cap {CAP_WG:g}, turning context from labels or from the gyroscope")
    L.append(f"  {'policy':<44}{'recall':>8}{'cue<=4 s':>9}{'cue<end':>8}{'FA/h':>6}  long recall/cue")
    for name, ctx_key in (("one threshold", None), ("pair, annotated turning", "ctx"), ("pair, gyroscope turning", "ctx_det")):
        lat_all, dur_all, fp_all, H_all = [], [], 0, 0.0
        for s, rows in by.items():
            hrs = CW.freezefree_hours(rows); H = sum(hrs.values()); H_all += H
            if ctx_key is None:
                th_fn = lambda c, th=rows[0]["thr"]: th; key = "ctx"
            else:
                key = ctx_key
                if ctx_key == "ctx": h_turn = hrs.get("turning", 0.0)
                else:
                    h_turn = 0.0
                    for r in rows:
                        infog = np.zeros(len(r["ctx_det_s"]), bool)
                        for on, off in r["ivs"]: infog[int(on * M.SR):int(off * M.SR)] = True
                        h_turn += ((r["ctx_det_s"] == "turning") & ~infog).sum() / M.SR / 3600
                th_fn = greedy_pair(rows, G, key, H, h_turn, CAP_WG, score_fn_factory(key))
            l, d_ = episodes_under(rows, th_fn, key); fp_all += sum(score_fn_factory(key)(rows, th_fn).values())
            lat_all.append(l); dur_all.append(d_)
        l = np.concatenate(lat_all); d_ = np.concatenate(dur_all); e = P.endpoints(l, d_)
        res[("wg", name)] = dict(e, fa=fp_all / H_all, cue_end=float(np.mean(l <= d_)))
        L.append(f"  {name:<44}{e['recall']:>8.3f}{e['cue4']:>9.3f}{np.mean(l <= d_):>8.3f}{fp_all / H_all:>6.1f}  {e['recall_long']:.2f}/{e['cue4_long']:.2f}")
    L.append("")


# ------------------------------------------------------------------------------------------ #
def six_cohort(c, L, res):
    """FoG-STAR and Turning: per-axis detector, one threshold against a label-free turning/other pair."""
    t0 = time.time()
    # context per loader record, keyed by (subj, rounded ivs) like the recs K6.build returns
    ctx_by_key = {}
    if c == "fogstar":
        cols_a = [f"back_acc_{a}" for a in "xyz"]; cols_g = [f"back_gyro_{a}" for a in "xyz"]
        df = pd.read_csv(RE.FOG, usecols=cols_a + cols_g + ["fog", "subjectID", "sessionID", "taskID", "activity"])
        for (sid, ses, task), g in df.groupby(["subjectID", "sessionID", "taskID"], sort=True):
            acc = g[cols_a].to_numpy(float); gyr = g[cols_g].to_numpy(float); fog = g["fog"].to_numpy().astype(int)
            if len(fog) < 9 * 60: continue
            acc = resample_poly(acc, 16, 15, axis=0); gyr = resample_poly(gyr, 16, 15, axis=0)
            idx = np.clip(np.round(np.arange(len(acc)) * len(fog) / len(acc)).astype(int), 0, len(fog) - 1)
            lab = (fog[idx] == 1).astype(int)
            yaw = yaw_rate(acc, gyr, F.FS)
            key = (f"F{int(sid):02d}", tuple(np.round(F.episodes(lab), 3).ravel()))
            ctx_by_key[key] = (yaw > YAW_THR, g["activity"].to_numpy()[idx])
    else:
        for fp in sorted(glob.glob(os.path.join(RE.TURN, "SUB*_*.txt"))):
            if "standing" in fp.lower(): continue
            d = np.genfromtxt(fp, delimiter="\t", skip_header=1)
            if d.ndim != 2 or d.shape[1] < 9: continue
            acc = resample_poly(d[:, 2:5].astype(float), 1, 2, axis=0); gyr = resample_poly(d[:, 5:8].astype(float), 1, 2, axis=0)
            lab = d[:, 8].astype(int)[::2][:len(acc)]
            if len(lab) < len(acc): lab = np.pad(lab, (0, len(acc) - len(lab)))
            if len(lab) < 9 * F.FS: continue
            lab = (lab == 1).astype(int)
            yaw = yaw_rate(acc, gyr, F.FS)
            key = ("T" + os.path.basename(fp).split("_")[0], tuple(np.round(F.episodes(lab), 3).ravel()))
            ctx_by_key[key] = (yaw > YAW_THR, None)
    recs = K6.build(c)
    cnt = {}
    for r in recs: cnt[r["subj"]] = cnt.get(r["subj"], 0) + int(r["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= K.MIN_FOG_WIN]
    recs = [r for r in recs if r["subj"] in subs]
    matched = 0
    for r in recs:
        key = (r["subj"], tuple(np.round(r["ivs"], 3).ravel()))
        hit = ctx_by_key.get(key)
        if hit is None: r["ctx"] = None; continue
        det_s, act = hit; matched += 1
        idx = np.clip(np.round(r["t"] * F.FS).astype(int), 0, len(det_s) - 1)
        r["ctx"] = np.where(det_s[idx], "turning", "other").astype(object)
        r["det_s"] = det_s; r["act_s"] = act
    recs = [r for r in recs if r["ctx"] is not None]
    f = lambda r: np.concatenate([r[k] for k in ("X_mag", "X_ax")], 1)
    for te in subs:
        tr = [r for r in recs if r["subj"] != te]
        X = np.concatenate([f(r)[~r["drop"]] for r in tr]); y = np.concatenate([r["y_on"][~r["drop"]] for r in tr])
        if y.sum() < 5: continue
        w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=2.0, random_state=0).fit(X, y, sample_weight=w)
        for r in recs:
            if r["subj"] == te: r["p"] = clf.predict_proba(f(r))[:, 1]
    rows = [r for r in recs if "p" in r]
    turn_frac = np.mean(np.concatenate([r["ctx"] == "turning" for r in rows]))
    L.append(f"{F.NAME[c]}: {len(subs)} participants, {sum(len(r['ivs']) for r in rows)} episodes, {matched}/{len(recs) + (len(recs) - matched)} recordings matched; "
             f"gyroscope turning in {turn_frac * 100:.0f}% of decision windows  ({time.time() - t0:.0f}s)")
    if c == "fogstar":
        act = np.concatenate([r["act_s"] for r in rows]); det = np.concatenate([r["det_s"] for r in rows])
        L.append("  share of samples flagged as turning by activity code: " + ", ".join(f"{int(a)}: {det[act == a].mean():.2f}" for a in sorted(set(act))))
        fog_act = collections.Counter()
        for r in rows:
            for on, off in r["ivs"]:
                seg = r["act_s"][int(on * F.FS):int(off * F.FS)]
                if len(seg): fog_act[int(np.bincount(seg.astype(int)).argmax())] += 1
        L.append("  episodes by activity code: " + ", ".join(f"{a}: {n}" for a, n in sorted(fog_act.items())))
    # time per context, freeze-free hours
    # exposure as in the six-cohort analysis (recording hours minus freezing hours); turning share from windows
    H = sum(r["nonfog_h"] for r in rows); n_ff = n_turn = 0
    for r in rows:
        infog = np.zeros(len(r["t"]), bool)
        for on, off in r["ivs"]: infog |= (r["t"] >= on) & (r["t"] <= off)
        n_ff += (~infog).sum(); n_turn += ((r["ctx"] == "turning") & ~infog).sum()
    h_turn = H * n_turn / max(n_ff, 1)
    pooled = np.sort(np.concatenate([r["p"] for r in rows]))
    al = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, 160), np.linspace(0.5, 1.0, 20)]))
    G = np.array([float(np.quantile(pooled, 1 - min(a, 1.0))) for a in al])
    def score_fn(rows_, th_fn):
        fb = collections.Counter()
        for r in rows_:
            thr = np.array([th_fn(cc) for cc in r["ctx"]], float)
            a = F.alarm_starts(r["p"] / thr, r["t"], 1.0)
            ok = np.zeros(len(a), bool)
            for on, off in r["ivs"]:
                if len(a): ok |= (a >= on - .5) & (a <= off + F.WIN_S)
            for x in (a[~ok] if len(a) else []): fb[r["ctx"][int(np.argmin(np.abs(r["t"] - x)))]] += 1
        return fb
    def episodes_under(th_fn):
        lat, dur = [], []
        for r in rows:
            thr = np.array([th_fn(cc) for cc in r["ctx"]], float)
            a = F.alarm_starts(r["p"] / thr, r["t"], 1.0)
            for on, off in r["ivs"]:
                hit = ((a >= on - .5) & (a <= off + F.WIN_S)) if len(a) else np.zeros(0, bool)
                lat.append(float(a[hit].min() - on) if hit.any() else np.nan); dur.append(off - on)
        return np.array(lat), np.array(dur)
    # one threshold, published rule: best recall within budget
    best = None
    for th in G:
        fn = lambda cc, th=th: th
        fp = sum(score_fn(rows, fn).values())
        if fp / H > BUDGET6: continue
        l, d_ = episodes_under(fn); rec = np.isfinite(l).mean()
        if best is None or rec > best[0]: best = (rec, fn, fp)
    L.append(f"  {'policy, budget %g per hour' % BUDGET6:<44}{'recall':>8}{'cue<=4 s':>9}{'cue<end':>8}{'FA/h':>6}  long recall/cue")
    for name, fn, fp in (("one threshold", best[1], best[2]),
                         ("pair, gyroscope turning, label-free", None, None)):
        if fn is None:
            fn = greedy_pair(rows, G, "ctx", H, h_turn, BUDGET6, score_fn); fp = sum(score_fn(rows, fn).values())
        l, d_ = episodes_under(fn); e = P.endpoints(l, d_)
        res[(c, name)] = dict(e, fa=fp / H, cue_end=float(np.mean(l <= d_)))
        L.append(f"  {name:<44}{e['recall']:>8.3f}{e['cue4']:>9.3f}{np.mean(l <= d_):>8.3f}{fp / H:>6.1f}  {e['recall_long']:.2f}/{e['cue4_long']:.2f}")
    L.append("")


def main():
    L, res = [], {}
    weargait(L, res); print("\n".join(L), flush=True)
    for c in ("fogstar", "turning"):
        n0 = len(L); six_cohort(c, L, res); print("\n".join(L[n0:]), flush=True)
    open(os.path.join(DATA, "context_gyro.txt"), "w").write("\n".join(L) + "\n")
    np.savez(os.path.join(DATA, "context_gyro.npz"), results=np.array(res, dtype=object))
    print("saved context_gyro.txt")


if __name__ == "__main__":
    main()
