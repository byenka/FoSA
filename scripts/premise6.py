import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
MIN_GAIN, NI = 0.02, 0.02


def decide(fg: dict, oe: dict) -> dict:
    g1 = bool(fg["diff"] >= MIN_GAIN and fg["lo"] > 0)
    g2 = bool(oe["diff"] >= -NI)
    return dict(G1=g1, G2=g2, PASS=bool(g1 and g2),
                rule=f"FGADR T-loc amil-mean diff >= {MIN_GAIN} and lo > 0; OEFI amil-mean diff >= -{NI}")


def arm_paths(root, arm):
    return sorted(glob.glob(os.path.join(root, "outputs_p6", "pred", arm, "seed*", "pred.csv")))


def read(root=None, n_boot=2000, write=True):
    from j3x import a4 as A
    from j3x import stats as S
    root = root or ROOT
    if not os.path.exists(os.path.join(root, "prereg", "LOCKED_P6")) and os.environ.get("FOSA_REPRODUCE") != "1":
        raise SystemExit("ABORT: prereg/LOCKED_P6 missing")
    summ = os.path.join(root, "results", "j3x_p6", "summary.json")
    if os.path.exists(summ):
        raise SystemExit("ABORT: results/j3x_p6/summary.json exists (P6 is read once)")
    P = {}
    for arm in ("mean", "amil", "lse"):
        ps = arm_paths(root, arm)
        if len(ps) != 3:
            raise SystemExit(f"ABORT: arm {arm}: {len(ps)} of 3 seeds")
        P[arm] = A.mean_pred(ps)
    P["fosa_a1"] = A.mean_pred(A.pred_paths(root, "FoSA_dinov3"))
    items = A.read_items(root)
    T, L, R0, ex = A.fgadr_targets(root), A.oefi_labels(root), A.r0_scores(root), A.exclusions(root)
    G = A.fg_groups(root, A.fgadr_population(items, T, ex))
    ids, y, s, g = A.fgadr_table(items, P, T, "loc", excl=ex, groups=G)
    fg = dict(n=len(ids), auc={m: S.auc(y, s[m]) for m in s},
              amil_minus_mean=S.boot_diff(y, s["amil"], s["mean"], g, n_boot=n_boot),
              lse_minus_mean=S.boot_diff(y, s["lse"], s["mean"], g, n_boot=n_boot),
              amil_minus_r0=S.boot_diff(y, s["amil"], np.array([R0[i] for i in ids]), g, n_boot=n_boot),
              mean_minus_fosa_a1=S.boot_diff(y, s["mean"], s["fosa_a1"], g, n_boot=n_boot))
    fg["auc"]["R0"] = S.auc(y, [R0[i] for i in ids])
    ids, y, s, g = A.oefi_table(items, P, L, root, True, excl=ex)
    oe = dict(n=len(ids), auc={m: S.auc(y, s[m]) for m in s},
              amil_minus_mean=S.boot_diff(y, s["amil"], s["mean"], g, n_boot=n_boot),
              lse_minus_mean=S.boot_diff(y, s["lse"], s["mean"], g, n_boot=n_boot),
              mean_minus_fosa_a1=S.boot_diff(y, s["mean"], s["fosa_a1"], g, n_boot=n_boot))
    out = dict(addendum="J3X-P6 (exploratory premise; FGADR and OEFI are SEEN)", n_boot=n_boot, fgadr_loc=fg, oefi_gradable=oe,
               decision=decide(fg["amil_minus_mean"], oe["amil_minus_mean"]),
               pred_sha256={os.path.relpath(p, root).replace("\\", "/"): A.sha(p) for a in ("mean", "amil", "lse") for p in arm_paths(root, a)})
    if write:
        os.makedirs(os.path.dirname(summ), exist_ok=True)
        json.dump(out, open(summ, "w", encoding="utf-8"), indent=1, default=float)
    return out


if __name__ == "__main__":
    from read_a4 import verify_lock
    verify_lock("P6")
    o = read()
    print(json.dumps(dict(decision=o["decision"], fgadr_amil_minus_mean=o["fgadr_loc"]["amil_minus_mean"],
                          oefi_amil_minus_mean=o["oefi_gradable"]["amil_minus_mean"]), indent=1))
