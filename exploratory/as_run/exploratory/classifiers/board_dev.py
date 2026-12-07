#!/usr/bin/env python3
"""Development part of the classifier study of 2026-11-27 (PLAN.md, Record entry of that day, D5). The 15 development
configurations, part A as test. Reads the saved development rankings and curves (tournament/out/, exploratory/results/
dev/) and classifiers/results/dev/ (run_clf.py). One value per configuration = mean over its replicates; the tests are
descriptive (15 configurations of 9 datasets). Writes BOARD_DEV.txt and values_dev.json."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
PB = EX.parent
sys.path.insert(0, str(EX))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import board_x as BX  # noqa: E402
import added as A  # noqa: E402,F401
import tourney as T  # noqa: E402

hb = BX.hb
D = T.DATA
CLF = ("ncm", "gnb", "lda")
CN = {"l1": "L1 1-NN", "ncm": "nearest class mean", "gnb": "naive Bayes", "lda": "LDA"}
SIZES = hb.SIZES
KEEP = json.loads((EX / "results" / "stg_choice.json").read_text())["choice"]
ADDED = {"ols": "ols", "lassonet": "lassonet", "stg": KEEP}
RAND = [f"rand{i}" for i in range(5)]
VARS = [("var_b", "strength 0.5 (DUEL)"), ("var_b_g0", "strength 1 (full correlations)"), ("var_b_g25", "strength 0.75"),
        ("var_b_g75", "strength 0.25"), ("var_b_glw", "analytic intensity (Ledoit-Wolf)"), ("var_b_nosat", "no saturation"),
        ("var_b_jm", "Jeffries-Matusita bound"), ("var_b_cls", "class aggregate (no pair accounts)"), ("var_b_nu0", "no partner prior")]


def b1(cv, nq):
    cv = np.asarray(cv, float)
    best = float(np.max(cv))
    return int(np.flatnonzero(cv >= best - np.sqrt(best * (1 - best) / nq))[-1]) + 1


def load():
    """(cfg, rep) -> ranking -> classifier -> dict(acc %, cv, nq, kb1); 'l1' from the saved curves where they exist."""
    out = {}
    for cfg in D.ALL_CONFIGS:
        tag = cfg.replace(":", "_")
        for rep in range(D.N_REPS[cfg.split(":")[0]]):
            f = HERE / "results" / "dev" / tag / f"r{rep}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            nq = int(z["nq"])
            src = PB / "tournament" / "out" / tag / f"r{rep}"
            d = {}
            for i, name in enumerate(str(x) for x in z["names"]):
                L = int(z["length"][i])
                rec = {}
                for j, c in enumerate(CLF):
                    cv = z["cv"][i, j, :L]
                    rec[c] = dict(acc=z["acc"][i, j, :L] * 100, cv=cv, nq=nq, kb1=None if np.isnan(cv).any() else b1(cv, nq))
                if name.startswith("var_"):
                    s = np.load(src / f"{name[4:]}.npz")
                    rec["l1"] = dict(acc5=s["accA"].astype(float) * 100)
                elif name not in RAND:
                    s = np.load(EX / "results" / "dev" / tag / f"r{rep}" / f"{ADDED[name]}.npz") if name in ADDED else np.load(src / f"comp_{name}.npz")
                    acc, cv = s["accA"].astype(float) * 100, s["cv"].astype(float)
                    assert len(acc) == L and int(s["nq"]) == nq, (cfg, rep, name)
                    rec["l1"] = dict(acc=acc, cv=cv, nq=nq, kb1=b1(cv, nq))
                d[name] = rec
            out[(cfg, rep)] = d
    return out


def at(rec, k):
    return float(rec["acc"][min(k, len(rec["acc"])) - 1])


def fmean(rec):
    return float(np.mean(rec["acc5"])) if "acc5" in rec else float(np.mean([at(rec, k) for k in SIZES]))


def main():
    R = load()
    CFG = [c for c in D.ALL_CONFIGS if all((c, rep) in R for rep in range(D.N_REPS[c.split(":")[0]]))]
    out, V = [], dict(configurations=CFG)
    out.append("CLASSIFIER STUDY of 2026-11-27, DEVELOPMENT data (part A as test). Saved rankings, no selector run.\n"
               f"Configurations with every replicate finished: {len(CFG)} of {len(D.ALL_CONFIGS)}.\n")

    def per_cfg(get):
        vals = []
        for c in CFG:
            v = [get(R[(c, rep)]) for rep in range(D.N_REPS[c.split(":")[0]])]
            vals.append(np.nan if any(x is None for x in v) else float(np.mean(v)))
        return np.array(vals)

    def val(sel, c, fn):
        if sel == "random":
            return per_cfg(lambda run: None if any(r not in run or c not in run[r] for r in RAND) else float(np.mean([fn(run[r][c]) for r in RAND])))
        return per_cfg(lambda run: fn(run[sel][c]) if sel in run and c in run[sel] else None)

    sels_f = list(hb.FILT) + list(ADDED)
    sels_h = list(hb.HYB) + list(ADDED)
    # ---- 1. DUEL variants under each classifier
    out.append("1. DUEL VARIANTS saved by the tournament (60 features each), filter view: mean accuracy over 5, 10, 20, 40, 60 features\n"
               "   and over the configurations; in brackets the difference to DUEL (strength 0.5) and configurations higher / tied / lower.\n")
    V["variants"] = {}
    head = f"   {'variant':36s} " + " ".join(f"{CN[c]:>26s}" for c in ("l1",) + CLF)
    out.append(head)
    base = {c: val("var_b", c, fmean) for c in ("l1",) + CLF}
    for v, label in VARS:
        cells = []
        V["variants"][v] = {}
        for c in ("l1",) + CLF:
            x = val(v, c, fmean)
            dif = x - base[c]
            w, t, l = int((dif > BX.TIE).sum()), int((np.abs(dif) <= BX.TIE).sum()), int((dif < -BX.TIE).sum())
            V["variants"][v][c] = dict(mean=float(x.mean()), diff=float(dif.mean()), W=w, T=t, L=l, p=BX.wil(dif), per_cfg=[float(a) for a in x])
            cells.append(f"{x.mean():6.2f} ({dif.mean():+5.2f}; {w:2d}/{t}/{l:<2d})" if v != "var_b" else f"{x.mean():6.2f} {'':17s}")
        out.append(f"   {label:36s} " + " ".join(f"{a:>26s}" for a in cells))
    out.append("   Wilcoxon p of each variant against DUEL (not corrected): " + "; ".join(
        f"{label.split(' (')[0]}: " + ", ".join(f"{CN[c]} {V['variants'][v][c]['p']:.3f}" for c in ("l1",) + CLF) for v, label in VARS[1:]) + "\n")
    # ---- 2. filter view, all selectors
    out.append("2. FILTER VIEW, every selector: mean over 5, 10, 20, 40, 60 features; DUEL-F against each (Holm over the table; descriptive)\n")
    V["filter"] = {}
    for c in ("l1",) + CLF:
        names = sels_f + ([] if c == "l1" else ["random"])
        vals = {s: val(s, c, fmean) for s in names}
        rows, fr = BX.table(vals, "duel_f")
        order = sorted(vals, key=lambda n: -np.nanmean(vals[n]))
        out.append(BX.show(f"2. {CN[c]}", rows, order, fr))
        full = [n for n in order if rows[n]["rank"] is not None]
        V["filter"][c] = dict(rows=rows, order=order, position=full.index("duel_f") + 1, n_full=len(full),
                              n_sig=sum(1 for n in rows if rows[n].get("p", 1) < 0.05), n_rows=len(rows) - 1)
    # ---- 3. hybrid view
    out.append("3. HYBRID VIEW: the classifier chooses the size of each ranking (rule B1 on its own cross-validation). Reference: DUEL-F's ranking.\n")
    V["hybrid"] = {}
    for c in ("l1",) + CLF:
        names = sels_h + ([] if c == "l1" else ["random"])
        vals = {s: val(s, c, lambda rec: at(rec, rec["kb1"])) for s in names}
        rows, fr = BX.table(vals, "duel_f")
        order = sorted(vals, key=lambda n: -np.nanmean(vals[n]))
        out.append(BX.show(f"3. {CN[c]}", rows, order, fr))
        full = [n for n in order if rows[n]["rank"] is not None]
        V["hybrid"][c] = dict(rows=rows, order=order, position=full.index("duel_f") + 1, n_full=len(full),
                              n_sig=sum(1 for n in rows if rows[n].get("p", 1) < 0.05), n_rows=len(rows) - 1)
    # ---- 4. the classifiers on DUEL-F's ranking, and the choice by cross-validation
    M = {c: val("duel_f", c, lambda rec: at(rec, rec["kb1"])) for c in ("l1",) + CLF}
    out.append("4. DUEL-F's RANKING under each classifier at the size it chooses (B1), per configuration\n"
               f"   {'configuration':18s} " + " ".join(f"{CN[c][:12]:>13s}" for c in ("l1",) + CLF))
    for i, cfg in enumerate(CFG):
        out.append(f"   {cfg:18s} " + " ".join(f"{M[c][i]:13.2f}" for c in ("l1",) + CLF))
    out.append(f"   {'mean':18s} " + " ".join(f"{M[c].mean():13.2f}" for c in ("l1",) + CLF))
    V["duel_f_levels"] = {c: dict(mean=float(M[c].mean()), per_cfg=[float(x) for x in M[c]]) for c in M}
    for tag, cands in (("L1 1-NN or LDA", ["l1", "lda"]), ("L1 1-NN, LDA, nearest class mean or naive Bayes", ["l1", "lda", "ncm", "gnb"])):
        def pick(run, cands=cands):
            r = run["duel_f"]
            c = max(cands, key=lambda c: (r[c]["cv"][r[c]["kb1"] - 1], -cands.index(c)))
            return at(r[c], r[c]["kb1"])
        x = per_cfg(pick)
        dif = x - M["l1"]
        V.setdefault("choice", {})[tag] = dict(mean=float(x.mean()), l1=float(M["l1"].mean()), gain=float(dif.mean()), W=int((dif > BX.TIE).sum()),
                                               T=int((np.abs(dif) <= BX.TIE).sum()), L=int((dif < -BX.TIE).sum()), p=BX.wil(dif))
        out.append(f"   classifier chosen by cross-validation among {tag}: {x.mean():.2f} against {M['l1'].mean():.2f} with the L1 1-NN alone "
                   f"({dif.mean():+.2f}; higher / tied / lower on {V['choice'][tag]['W']}/{V['choice'][tag]['T']}/{V['choice'][tag]['L']} configurations; p = {V['choice'][tag]['p']:.3f})")
    out.append("")
    txt = "\n".join(out)
    (HERE / "BOARD_DEV.txt").write_text(txt)
    (HERE / "values_dev.json").write_text(json.dumps(V, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
