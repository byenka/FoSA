"""Mutation tests (kontrak §6 MUT-1..MUT-18, §11 step 3, gate G1).

Each mutant is applied to a COPY of src/j3x in a temporary folder; the named tests run with J3X_SRC pointing at that
copy (tests assert module.__file__, T-LIB-3). A mutant is KILLED when the tests fail. Target: 18/18.
python tests/mut_j3x.py [--only MUT-3 MUT-7]     -> tests/mut_j3x_stdout.txt
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

CODE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

MUTANTS = [
    ("MUT-1", "frame.py", "return torch.stack([-q[..., 1], x], dim=-1) / s0",
     "return torch.stack([x, -q[..., 1]], dim=-1) / s0", ["test_frame.py", "test_rope.py"]),
    ("MUT-2", "frame.py", "c = torch.stack([points[..., 0], -points[..., 1]], dim=-1)",
     "c = torch.stack([points[..., 0], points[..., 1]], dim=-1)", ["test_frame.py"]),
    ("MUT-3", "frame.py", "mirror = torch.where(v[:, 0] < 0, -torch.ones_like(c), torch.ones_like(c))",
     "mirror = torch.ones_like(c)", ["test_frame.py"]),
    ("MUT-4", "frame.py", " / d.clamp_min(D_OF_MIN)[:, None, None]", "", ["test_frame.py"]),
    ("MUT-5", "fosa.py", "u = rope_coords(q, self.s0, sign)", "u = rope_coords(q, 1.0, sign)", ["test_fosa.py"]),
    ("MUT-6", "fosa.py", "npt = v.num_prefix_tokens                                               # A8", "npt = 0",
     ["test_fosa.py"]),
    ("MUT-7", "fosa.py", "t = torch.cat([t, self.lm_tokens.expand(B, -1, -1).to(t.dtype)], 1)",
     "t = torch.cat([self.lm_tokens.expand(B, -1, -1).to(t.dtype), t], 1)", ["test_fosa.py"]),
    ("MUT-8", "rope_frame.py", "return torch.cat([sin, cos], dim=-1).reshape(B, M, -1).unsqueeze(1)",
     "return torch.cat([sin, cos], dim=-1).reshape(B, M, -1)[:1].expand(B, -1, -1).unsqueeze(1)", ["test_fosa.py", "test_rope.py"]),
    ("MUT-9", "fosa.py", "T = t[:, npt:npt + N]", "T = t[:, npt:]", ["test_fosa.py"]),
    ("MUT-10", "heads.py", 'return torch.einsum("bnk,bnd->bkd", w, T) / (w.sum(1)[:, :, None] + EPS)',
     'return torch.einsum("bnk,bnd->bkd", w, T)', ["test_heads.py"]),
    ("MUT-11", "heads.py", "rho = torch.linalg.norm(q.float(), dim=-1)", "rho = (q.float() ** 2).sum(-1)", ["test_heads.py"]),
    ("MUT-12", "data.py", "lm = transform_lm(lm0, flip, angle)", "lm = transform_lm(lm0, False, angle)", ["test_data.py"]),
    ("MUT-13", "data.py", "if ok and landmark_usable(lm):", "if landmark_usable(lm):", ["test_data.py"]),
    ("MUT-14", "train.py", "warmup_prefix=True, t_in_epochs=False)",
     'warmup_prefix=True, t_in_epochs=False)\n    [g.pop("lr_scale", None) for g in opt.param_groups]', ["test_train.py"]),
    ("MUT-15", "train.py", "template = training_template(groups_tr)", "template = training_template(list(photos.values()))",
     ["test_train.py"]),
    ("MUT-16", "train.py", "w.writerow(list(r[:5]) + [repr(float(v)) for v in r[5]])",
     'w.writerow(list(r[:5]) + [f"{float(v):.4f}" for v in r[5]])', ["test_train.py"]),
    ("MUT-17", "fosa.py", "frame_coords(self.centres, fovea.detach().double(), od.detach().double())",
     "frame_coords(self.centres, fovea.double(), od.double())", ["test_fosa.py"]),
    ("MUT-18", "rope_frame.py", 'if getattr(rope, "aug_active", False):', "if False:", ["test_lib.py"]),
    ("MUT-19", "fosa.py", "u = rope_coords(q, self.s0, sign)", "u = rope_coords(q, self.s0)", ["test_fosa.py"]),
    # reader guards and decision rule (addendum J3X-A1 §6-§8)
    ("MUT-R1", "reader.py", "    if not gate_passed():", "    if False:", ["test_read_j3x.py"]),
    ("MUT-R2", "reader.py", "    if os.path.exists(summ):", "    if False:", ["test_read_j3x.py"]),
    ("MUT-R3", "reader.py", "    c1 = spec[\"lo\"] > 0\n", "    c1 = True\n", ["test_read_j3x.py"]),
    ("MUT-R4", "reader.py", "    a = attr[\"lo\"] > 0 if attr is not None else False", "    a = True", ["test_read_j3x.py"]),
    ("MUT-R5", "reader.py", "    p1 = loc[\"diff\"] >= min_gain and loc[\"lo\"] > 0", "    p1 = loc[\"diff\"] >= 0", ["test_read_j3x.py"]),
    ("MUT-R6", "reader.py", "    return dict(pres=p[1] + p[2], loc=p[2] / max(p[1] + p[2], 1e-12), ref=p[2])",
     "    return dict(pres=p[1] + p[2], loc=p[2], ref=p[2])", ["test_read_j3x.py"]),
    ("MUT-R7", "reader.py", "and all(v < NULL_DEV for v in med.values())", "", ["test_read_j3x.py"]),
    ("MUT-R8", "reader.py", "m2 = sorted(i for i, v in F[\"FoSA_dinov3\"].items() if v[0].startswith(\"M2_\") and v[0] in lab and grad[v[0]] == 1 and v[0] not in excl)",
     "m2 = sorted(i for i, v in F[\"FoSA_dinov3\"].items() if v[0].startswith(\"M2_\") and v[0] in lab)", ["test_read_j3x.py"]),
    # amendment J3X-A1.1 (2026-11-15): the within-source null deviation
    ("MUT-R9", "reader.py", "    return abs(S.auc_within(y, s, src) - 0.5)", "    return abs(S.auc(y, s) - 0.5)", ["test_read_j3x.py"]),
    ("MUT-R10", "stats.py", "        if n1 == 0 or n0 == 0:\n            continue", "        pass", ["test_read_j3x.py"]),
    ("MUT-R11", "stats.py", "        num += auc(y[m], s[m]) * n1 * n0", "        num += auc(y[m], s[m])", ["test_read_j3x.py"]),
    # amendment J3X-A1.2 (2026-11-15): the training-collapse rule
    ("MUT-C1", "scripts/collapse_j3x.py", "    return (r > RATIO), f", "    return (r > 0.95), f", ["test_collapse.py"]),
    ("MUT-C2", "scripts/collapse_j3x.py", "    seed = base_seed(c) + SEED_STEP * k", "    seed = base_seed(c) + SEED_STEP", ["test_collapse.py"]),
    ("MUT-C3", "scripts/collapse_j3x.py", "x[\"archived_attempts\"] < MAX_RERUNS]", "x[\"archived_attempts\"] <= MAX_RERUNS]", ["test_collapse.py"]),
    ("MUT-C4", "scripts/collapse_j3x.py", "    shutil.move(d, arch)", "    shutil.rmtree(d)", ["test_collapse.py"]),
    # amendment J3X-A1.3 (2026-11-16): descriptive sensitivity, M0 fold 4 replaced
    ("MUT-S1", "reader.py", "    base.update(sens)\n", "    pass\n", ["test_read_j3x.py"]),
    ("MUT-S2", "reader.py", "    loc = contrast(T[\"FoSA_dinov3\"], Ts, n_boot=n_boot)", "    loc = contrast(T[\"FoSA_dinov3\"], T[\"M0_dinov3\"], n_boot=n_boot)",
     ["test_read_j3x.py"]),
    ("MUT-S3", "reader.py", "    loc = contrast(Tl[\"FoSA_dinov3\"], Tl[\"M0_dinov3\"], n_boot=n_boot)",
     "    loc = contrast(Tl[\"M0_dinov3\"], Tl[\"FoSA_dinov3\"], n_boot=n_boot)", ["test_read_j3x.py"]),
    # technical correction J3X-A1.4 (2026-11-16): IDRiD test labels from the official table
    ("MUT-R12", "reader.py", "    dme = next(norm[k] for k in norm if \"macular\" in k)", "    dme = next(norm[k] for k in norm if \"retinopathy\" in k)",
     ["test_read_j3x.py"]),
    ("MUT-R13", "reader.py", "    if not ide or len(ide) != n_ide:", "    if not ide:", ["test_read_j3x.py"]),
    # addendum J3X-A2 (stability)
    ("MUT-A2-1", "a2.py", "GO=bool(p < alpha and d >= min_diff)", "GO=bool(p < alpha)", ["test_a2.py"]),
    ("MUT-A2-2", "a2.py", "[x1, n1 - x1]], alternative=\"greater\")", "[x1, n1 - x1]], alternative=\"two-sided\")", ["test_a2.py"]),
    ("MUT-A2-3", "a2.py", "    return h[-1] / h[0]", "    return h[-1] / h[1]", ["test_a2.py"]),
    ("MUT-A2-4", "a2.py", "    if os.path.exists(summ):\n        raise SystemExit(\"ABORT: results/j3x_a2", "    if False:\n        raise SystemExit(\"ABORT: results/j3x_a2",
     ["test_a2.py"]),
    ("MUT-A2-5", "a2.py", "        if int(done.get(\"seed\", -1)) != s or", "        if False and", ["test_a2.py"]),
    ("MUT-A2-6", "scripts/run_a2.py", "    if not a.dry_run and not os.path.exists", "    if False and not os.path.exists", ["test_a2.py"]),
    # addenda J3X-A4 / A3 (external validation, fusion)
    ("MUT-A4-1", "a4.py", "bool(fg[\"E_FG1_loc_rf_vs_m0\"][\"lo\"] > 0)", "bool(fg[\"E_FG1_loc_rf_vs_m0\"][\"diff\"] > 0)", ["test_a4.py"]),
    ("MUT-A4-2", "a4.py", "get(\"lm_valid\") == \"1\"\n                  and r[\"image_id\"] not in excl)", "get(\"lm_valid\") == \"1\")", ["test_a4.py"]),
    ("MUT-A4-3", "a4.py", "    g = np.array([groups[i] for i in ids]) if groups else np.array(ids)", "    g = np.array(ids)", ["test_a4.py"]),
    ("MUT-A4-4", "a4.py", "    return 0.5 * unit_rank(rf) + 0.5 * unit_rank(r0)", "    return 0.5 * np.asarray(rf) + 0.5 * np.asarray(r0)", ["test_a4.py"]),
    ("MUT-A4-5", "a4.py", "fg[\"GO_fusion\"] = bool(fg[\"fusion_minus_rf\"][\"lo\"] > 0 and", "fg[\"GO_fusion\"] = bool(", ["test_a4.py"]),
    ("MUT-A4-6", "a4.py", "    if os.path.exists(summ):\n        raise SystemExit(\"ABORT: results/j3x_a4", "    if False:\n        raise SystemExit(\"ABORT: results/j3x_a4",
     ["test_a4.py"]),
    ("MUT-A4-7", "a4.py", "    return None not in v and int(np.argmax(v)) != 2", "    return None not in v", ["test_a4.py"]),
    ("MUT-A4-8", "a4.py", "and a in pat and b in pat:", "and False:", ["test_a4.py"]),
    ("MUT-L1", "scripts/read_a4.py", "    if bad:\n        raise SystemExit(f\"ABORT: {len(bad)} locked", "    if False:\n        raise SystemExit(f\"ABORT: {len(bad)} locked",
     ["test_a4.py"]),
    # addendum J3X-L1 (pool leakage sensitivity)
    ("MUT-LK1", "leak.py", "if r[\"class\"] == \"CROSS_FOLD\" and r[\"decision\"] in", "if r[\"decision\"] in", ["test_leak.py"]),
    ("MUT-LK2", "leak.py", "keep = {\"E1\": [i for i in pool if items[i][\"image_id\"] not in e1]", "keep = {\"E1\": list(pool)", ["test_leak.py"]),
    ("MUT-LK3", "leak.py", "            if r[\"class\"] == \"CROSS_FOLD\":\n", "            if False:\n", ["test_leak.py"]),
    ("MUT-FG-1", "scripts/fgadr_targets.py", "    near = int((dist <= 1.0).sum())", "    near = int((dist <= 1.5).sum())", ["test_fgadr_targets.py"]),
    ("MUT-FG-2", "scripts/fgadr_targets.py", "    if area < MIN_AREA:", "    if area < 1:", ["test_fgadr_targets.py"]),
    ("MUT-C5", "reader.py","        if h and h[-1] / h[0] > A12_RATIO:", "        if False:", ["test_read_j3x.py"]),
    # contract v0.7 / addendum J3X-A5 (FoSA-D: R0 radial lesion profile as a training target)
    ("MUT-D1", "teacher.py", "    r = np.hypot(p[:, 0] - f[0], p[:, 1] - f[1]) / d\n", "    r = np.hypot(p[:, 0] - f[0], p[:, 1] - f[1])\n",
     ["test_distill.py"]),
    ("MUT-D2", "heads.py", "return self.fc(torch.cat([T.mean(1), R.flatten(1)], 1)), R", "return self.fc(torch.cat([T.mean(1), R.flatten(1)], 1)), R.detach()",
     ["test_distill.py"]),
    ("MUT-D3", "data.py", "radial_profile(pts, sc, lm0[\"fovea_xy\"], lm0[\"od_xy\"])", "radial_profile(pts, sc, r[\"lm\"][\"fovea_xy\"], r[\"lm\"][\"od_xy\"])",
     ["test_distill.py"]),
    ("MUT-D4", "train.py", "                    loss = l_ce + LAMBDA * l_aux\n", "                    loss = l_ce\n", ["test_distill.py"]),
    ("MUT-D5", "teacher.py", "    return (s[:, None] * w).max(0).astype(np.float32)", "    return (s[:, None] * w).mean(0).astype(np.float32)",
     ["test_distill.py"]),
    ("MUT-D6", "a5.py", "    p1 = bool(g1[\"diff\"] >= G1_MIN and g1[\"lo\"] > 0)", "    p1 = bool(g1[\"lo\"] > 0)", ["test_a5.py"]),
    ("MUT-D7", "a5.py", "    p2 = bool(g2[\"diff\"] >= -NI)", "    p2 = True", ["test_a5.py"]),
    ("MUT-D8", "a5.py", "    if len(vp) != 3:", "    if len(vp) < 1:", ["test_a5.py"]),
    # addendum J3X-A6 (SUSTech-SYSU)
    ("MUT-A6-1", "a6.py", "    F1[\"claim\"] = bool(F1[\"lo\"] > 0)", "    F1[\"claim\"] = bool(F1[\"diff\"] > 0)", ["test_a6.py"]),
    ("MUT-A6-2", "a6.py", "            out[t][\"claim\"] = bool(adj[t] < 0.05 and out[t][\"diff\"] > 0)",
     "            out[t][\"claim\"] = bool(out[t][\"diff\"] > 0)", ["test_a6.py"]),
    ("MUT-A6-3", "a6.py", "get(\"lm_valid\") == \"1\" and r[\"image_id\"] not in excl)", "get(\"lm_valid\") == \"1\")", ["test_a6.py"]),
    ("MUT-A6-4", "a6.py", "and a in parent and b in parent:\n                    ra, rb", "and False:\n                    ra, rb", ["test_a6.py"]),
    ("MUT-A6-5", "a6.py", "SOTA6 = [\"S1\", \"S2\", \"S3\", \"S4-z\", \"C1\", \"S6\"]", "SOTA6 = [\"S1\", \"S2\", \"S3\", \"S4-z\", \"C1\", \"S6\", \"S5\"]",
     ["test_a6.py"]),
    ("MUT-A6-6", "a6.py", "    return A.fusion_scores(rf, [R0[i] for i in pop])[keep]",
     "    return A.fusion_scores(np.asarray(rf)[keep], np.asarray([R0[i] for i in pop])[keep])", ["test_a6.py"]),
    ("MUT-A6-7", "scripts/sustech_targets.py", "    g = 2 if (d <= 1.0).any() else 1", "    g = 2 if (d <= 1.2).any() else 1",
     ["test_sustech_targets.py"]),
    ("MUT-A6-8", "scripts/sustech_targets.py", "    dx = max(xmin - x, 0.0, x - xmax)", "    dx = abs((xmin + xmax) / 2 - x)",
     ["test_sustech_targets.py"]),
    # premise J3X-P6 (ring pooling heads on frozen features)
    ("MUT-P6-1", "p6.py", "a = torch.softmax(s + lb.float(), dim=1)", "a = torch.softmax(s + lb.float(), dim=2)", ["test_p6.py"]),
    ("MUT-P6-2", "p6.py", "logw = lb.float() - torch.logsumexp(lb.float(), dim=1, keepdim=True)", "logw = lb.float()", ["test_p6.py"]),
    ("MUT-P6-3", "p6.py", "return self.fc(torch.cat([T.mean(1), self.rings(T, lb).flatten(1)], 1))",
     "return self.fc(torch.cat([T.mean(1) * 0, self.rings(T, lb).flatten(1)], 1))", ["test_p6.py"]),
    ("MUT-P6-4", "scripts/premise6.py", "    g1 = bool(fg[\"diff\"] >= MIN_GAIN and fg[\"lo\"] > 0)", "    g1 = bool(fg[\"lo\"] > 0)", ["test_p6.py"]),
    ("MUT-P6-5", "p6.py", "    return 1.0 / np.sqrt(np.maximum(freq[y], 1.0))", "    return np.ones(len(y))", ["test_p6.py"]),
    ("MUT-D9", "scripts/run_a5.py", "    return collapsed(dict(history=[dict(train_loss=x[\"ce_loss\"]) for x in h]), epochs)",
     "    return collapsed(dict(history=h), epochs)", ["test_run_a5.py"]),
]


def run_one(mid, fname, old, new, tests, log):
    tmp = tempfile.mkdtemp(prefix=f"j3x_{mid}_")
    try:
        dst = os.path.join(tmp, "src", "j3x")
        shutil.copytree(os.path.join(CODE, "src", "j3x"), dst, ignore=shutil.ignore_patterns("__pycache__"))
        extra = {}
        if fname.startswith("scripts/"):                                  # a script mutant: tests read J3X_SCRIPTS
            sdst = os.path.join(tmp, "scripts")
            shutil.copytree(os.path.join(CODE, "scripts"), sdst, ignore=shutil.ignore_patterns("__pycache__"))
            p = os.path.join(tmp, fname)
            extra = dict(J3X_SCRIPTS=sdst)
        else:
            p = os.path.join(dst, fname)
        text = open(p, encoding="utf-8").read()
        if text.count(old) != 1:
            return mid, "INVALID (pattern found %d times)" % text.count(old)
        open(p, "w", encoding="utf-8").write(text.replace(old, new))
        env = dict(os.environ, J3X_SRC=os.path.join(tmp, "src"), PYTHONDONTWRITEBYTECODE="1", **extra)
        cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"] + [os.path.join(CODE, "tests", t) for t in tests]
        r = subprocess.run(cmd, cwd=CODE, env=env, capture_output=True, text=True)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        log.write(f"--- {mid} {fname}: {old[:70]!r} -> {new[:70]!r}\n{tail}\n")
        return mid, "KILLED" if r.returncode != 0 else "SURVIVED"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out = os.path.join(CODE, "tests", "mut_j3x_stdout.txt")
    res = []
    with open(out, "w", encoding="utf-8") as log:
        for m in MUTANTS:
            if a.only and m[0] not in a.only:
                continue
            mid, st = run_one(*m, log)
            res.append((mid, st))
            print(f"{mid}: {st}", flush=True)
        killed = sum(s == "KILLED" for _, s in res)
        line = f"TOTAL {killed}/{len(res)} killed"
        log.write(line + "\n")
    print(line)
    return 0 if killed == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
