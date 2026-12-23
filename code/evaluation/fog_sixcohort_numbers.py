"""Numbers quoted in the text for the six-cohort per-axis analysis, read from the saved outputs.

    python fog_sixcohort_numbers.py [data_dir]
Prints a JSON dict and is the single source for the text, so that Results, Summary,
Table 2 and the appendix cannot quote different runs.
"""
import json, os, re, sys
import numpy as np

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
COH = ["Daphnet", "Turning", "FoG-STAR", "Zhang", "tdcsFOG", "deFOG"]


def axis_block(t, title):
    i = t.index(title); j = t.find("\n--- ", i + 10)
    return t[i:j if j > 0 else len(t)]


def numbers(data=DATA):
    t = open(os.path.join(data, "stats_axis.log")).read().replace("\r\n", "\n")
    blk = axis_block(t, "--- MONITORING episode recall, at <= 20 false alarms/hour ---")
    rows = {}
    for m in re.finditer(r"^(\S+)\s+([\d.]+) \(([\d.]+)-([\d.]+)\)\s+([\d.]+) \(([\d.]+)-([\d.]+)\)\s+"
                         r"([+-][\d.]+) \(([+-][\d.]+) to ([+-][\d.]+)\)\s+([\d.]+)$", blk, re.M):
        rows[m.group(1)] = [float(x) for x in m.groups()[1:]]
    k0 = [rows[c][0] for c in COH]; k1 = [rows[c][3] for c in COH]; diff = [rows[c][6] for c in COH]
    crossing = sum(1 for c in COH if rows[c][7] <= 0 <= rows[c][8])
    allrow = re.search(r"ALL 6\s+median ([+-][\d.]+)\s+([\d.]+)", blk)
    loco = [float(np.median([d for j, d in enumerate(diff) if j != i])) for i in range(6)]
    # per-patient threshold gains, section 3 of personal_fa.log, budget 5
    p = open(os.path.join(data, "personal_fa.log")).read().replace("\r\n", "\n")
    i = p.index("--- MONITORING, budget 5 FA/h:  PERSONAL minus GROUP")
    seg = p[i:p.index("--- MONITORING, budget 10", i)]
    g = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in
         re.finditer(r"^(Daphnet|Turning|FoG-STAR|Zhang|tdcsFOG|deFOG)\s+([+-][\d.]+)\s+([+-][\d.]+)", seg, re.M)}
    gain_k0 = [g[c][0] for c in COH]; gain_k1 = [g[c][1] for c in COH]
    # reported against delivered at 20 FA/h (newpaper section A)
    A = {r[0]: r for r in np.load(os.path.join(data, "newpaper.npz"), allow_pickle=True)["A_auc_illusion"]}
    rec = [float(A[c][2]) for c in COH]; cue = [float(A[c][3]) for c in COH]; nep = [int(A[c][4]) for c in COH]
    return dict(k0_mean=float(np.mean(k0)), k1_mean=float(np.mean(k1)), median_diff=float(allrow.group(1)),
                p_all=float(allrow.group(2)), crossing_zero=crossing, loco_min=min(loco), loco_max=max(loco),
                gain_k0_mean=float(np.mean(gain_k0)), gain_k1_mean=float(np.mean(gain_k1)),
                gain_k1_min=min(gain_k1), gain_k1_max=max(gain_k1),
                recall=dict(zip(COH, rec)), cue4=dict(zip(COH, cue)), episodes=dict(zip(COH, nep)),
                recall_min=min(rec), recall_max=max(rec), cue_min=min(cue), cue_max=max(cue),
                recall_mean=float(np.mean(rec)), cue_mean=float(np.mean(cue)), episodes_total=int(sum(nep)),
                cue_max_pct=int(round(max(cue) * 100)))


if __name__ == "__main__":
    print(json.dumps(numbers(), indent=1))
