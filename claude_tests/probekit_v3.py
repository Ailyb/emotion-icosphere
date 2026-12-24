#!/usr/bin/env python3
"""
probekit_v3.py -- PLAN_v3 (written 2026-12-24 before these runs; plan hash in data/eval_merged2/PLAN_v3.sha256). All POST HOC, rules in PLAN_v3.md.
  matrix     T17 representation x classifier matrix and T18 fusion (cached states, encoder cache)
  threshold  T19 neutral threshold chosen on human data, baselines' neutral behaviour, threshold-free AUROC
  pooling    T20 is the length effect a pooling artifact? (loads the model for the short passages only)
  lengthrecall  neutral recall per length bucket for the probe and the trained classifiers (post hoc, added after the first runs)
  summary    verdict rules of T17/T18/T19/T20 over the three models

    python probekit_v3.py matrix    --model <hf id> --cache-dir data/eval_merged2/<slug> --eval-dir data/eval_merged2/<slug>/v3 --corpus data/corpus/corpus_merged2_scored.jsonl --out data/eval_merged2/<slug>/t17.md
    python probekit_v3.py threshold --model ... (same arguments) --out data/eval_merged2/<slug>/t19.md
    python probekit_v3.py pooling   --model ... (same arguments) --out data/eval_merged2/<slug>/t20.md
    python probekit_v3.py summary   --dirs data/eval_merged2/<slug1> ... --out data/eval_merged2/v3_summary.md
Training set = HUM exactly as probekit_t11.py (all 3,178 human pool rows + 1,014 LLM-written rows). Nothing is tuned on any test set.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import probekit_t11 as T
from probekit_estimators import calibrate_pooled, fit_directions
from probekit_eval_v2 import f1_9, load_jsonl, pick_tau, probe_predict
from probekit_eval_v3 import paired_bootstrap
from probekit_external_eval import argmax_classes, columns, fit_lr, fit_systems, fit_tfidf_model
from probekit_frozen_eval import EMOTIONS

SETS = T.SETS
LEN_BUCKETS = [(1, 2), (3, 4), (5, 7), (8, 11), (12, 19), (20, 10 ** 6)]


def load(a):
    return T.setup(SimpleNamespace(model=a.model, cache_dir=a.cache_dir, eval_dir=a.eval_dir, corpus=a.corpus, pool=a.pool, testsets=a.testsets, calib=a.calib))


def fmt(m, lo, hi):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"


def fit_family(c):
    """All systems on the HUM training set. Returns closures plus the fitted probe."""
    va, cal = c["va"], c["cal"]
    X_h, T_h, y_h = T.hum_training(c)
    li = np.where(c["llm"])[0]; E_h = np.vstack([c["Ec"][li], c["Ep"]])
    systems, tau = fit_systems(X_h, E_h, T_h, y_h, c["Xc"][va], c["Ec"][va], c["cat"][va], c["Xc"][cal], c["layer"], c["cfg"], c["method"])
    sc, lr = fit_lr(X_h, y_h, c["Xc"][va], c["cat"][va])
    vec, lex = fit_tfidf_model(T_h, y_h)
    Etr = T.encode(list(T_h)); Eva = T.encode(list(c["txt"][va])); sce, lre = fit_lr(Etr, y_h, Eva, c["cat"][va])
    ps = fit_directions(X_h, y_h, EMOTIONS, c["layer"], method=c["method"], **c["cfg"])
    calibrate_pooled(ps, c["Xc"][cal]); tau2 = pick_tau(ps, c["Xc"][va], c["cat"][va])
    assert abs(tau - tau2) < 1e-9, (tau, tau2)
    def probs(X, Tt, cl):
        return dict(hidden=columns(lr, lr.predict_proba(sc.transform(X)), cl), tfidf=columns(lex, lex.predict_proba(vec.transform(Tt)), cl),
                    encoder=columns(lre, lre.predict_proba(sce.transform(T.encode(list(Tt)))), cl))
    return dict(systems=systems, tau=tau, ps=ps, probs=probs, X_h=X_h, y_h=y_h, T_h=T_h)


# ------------------------------------------------------------------ T17 / T18
PAIRS = [("lr_hidden", "lr_encoder"), ("lr_hidden", "tfidf"), ("lr_encoder", "tfidf"), ("probe", "lr_hidden"), ("probe", "tfidf"), ("probe", "lr_encoder"),
         ("fusion_hidden", "tfidf"), ("fusion_encoder", "tfidf"), ("fusion_hidden", "fusion_encoder"), ("lr_hidden", "lr_embed")]


def cmd_matrix(a):
    c = load(a); fam = fit_family(c); out = {"model": a.model, "layer": c["layer"], "method": c["method"], "n_train": int(len(fam["y_h"])), "tau": float(fam["tau"]), "sets": {}}
    for name, s in c["sets"].items():
        cl = sorted(set(s["y"])); X, E, Tt, y = s["X"], s["E"], s["T"], s["y"]
        P = fam["probs"](X, Tt, cl)
        pred = {"probe": fam["systems"]["probe"](X, E, Tt, cl), "lr_hidden": argmax_classes(P["hidden"], cl), "tfidf": argmax_classes(P["tfidf"], cl),
                "lr_encoder": argmax_classes(P["encoder"], cl), "lr_embed": fam["systems"]["embed"](X, E, Tt, cl),
                "fusion_hidden": argmax_classes(P["tfidf"] + P["hidden"], cl), "fusion_encoder": argmax_classes(P["tfidf"] + P["encoder"], cl)}
        chk = fam["systems"]["native_lr"](X, E, Tt, cl); assert (chk == pred["lr_hidden"]).all(), "LR-hidden differs from the repository's native LR"
        out["sets"][name] = {"n": int(len(y)), "f1": {k: f1_9(y, p) for k, p in pred.items()},
                             "diff": {f"{x} - {z}": paired_bootstrap(y, pred[x], pred[z]) for x, z in PAIRS}}
        print(name, {k: round(v, 3) for k, v in out["sets"][name]["f1"].items()}, flush=True)
    Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1))
    L = [f"# T17/T18 representation x classifier and fusion (POST HOC, PLAN_v3; {a.model}, layer {c['layer']}, {c['method']}; HUM training n={out['n_train']})", "",
         "Macro-F1 on each test set, all systems trained on identical rows. `probe` = one direction per emotion + tau; `lr_*` = logistic regression on that representation; `fusion_*` = TF-IDF + the named LR (summed class probabilities). Differences are means of 2,000 paired bootstrap resamples with 95% intervals (* = excludes 0).", "",
         "| system | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    for k in out["sets"]["frozen"]["f1"]:
        L.append(f"| {k} | " + " | ".join(f"{out['sets'][s]['f1'][k]:.3f}" for s in SETS) + " |")
    L += ["", "| paired difference | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    for x, z in PAIRS:
        L.append(f"| {x} - {z} | " + " | ".join(fmt(*out["sets"][s]["diff"][f"{x} - {z}"]) for s in SETS) + " |")
    Path(a.out).write_text("\n".join(L) + "\n"); print("\n".join(L))


# ------------------------------------------------------------------ T19
def oof_tau(c, fam):
    """tau_F: 8-way macro-F1-optimal tau on out-of-fold HUMAN rows (pool train 5-fold, plus the human validation rows scored by the full probe)."""
    n_llm = int(c["llm"].sum()); li = np.where(c["llm"])[0]
    yp, Xp = c["yp"], c["Xp"]; zmax, zarg, ytrue = [], [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, yp):
        Xt = np.vstack([c["Xc"][li], Xp[tr]]); yt = np.concatenate([c["cat"][li], yp[tr]])
        ps = fit_directions(Xt, yt, EMOTIONS, c["layer"], method=c["method"], **c["cfg"]); calibrate_pooled(ps, c["Xc"][c["cal"]])
        Z = ps.score(Xp[te], "pooled"); zmax.append(Z.max(1)); zarg.append(np.array(ps.emotions, dtype=object)[Z.argmax(1)]); ytrue.append(yp[te])
    human_val = np.array([bool(r.get("writer") == "reddit-goemotions") and r["split"] == "val" for r in c["rows"]]) & c["keep"]
    Z = fam["ps"].score(c["Xc"][human_val], "pooled"); zmax.append(Z.max(1)); zarg.append(np.array(fam["ps"].emotions, dtype=object)[Z.argmax(1)]); ytrue.append(c["cat"][human_val])
    zmax, zarg, ytrue = np.concatenate(zmax), np.concatenate(zarg), np.concatenate(ytrue)
    cands = np.unique(np.percentile(zmax, np.arange(0, 101, 5)))
    def f1_at(t):
        p = zarg.copy(); p[zmax < t] = "neutral"; return f1_9(ytrue, p)
    sc = [(f1_at(t), -t) for t in cands]
    best = max(sc); return float(-best[1]), float(best[0]), int(len(ytrue)), int(human_val.sum())


def boot_auc(y01, s, B=500, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = rng.integers(0, len(y01), len(y01))
        if y01[i].min() == y01[i].max():
            continue
        v.append(roc_auc_score(y01[i], s[i]))
    return float(roc_auc_score(y01, s)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def cmd_threshold(a):
    c = load(a); fam = fit_family(c); ps, tau = fam["ps"], fam["tau"]
    cal_items = load_jsonl(a.calib); assert [r["id"] for r in cal_items] == list(c["calib"]["ids"])
    zk = ps.score(c["calib"]["X"], "pooled").max(1); even = T.parity_split(c["calib"]["ids"]); odd = ~even
    tau_h = float(np.percentile(zk[even], 90)); tau_F, f1_oof, n_oof, n_hv = oof_tau(c, fam)
    f = c["sets"]["frozen"]; y = f["y"]; neu = y == "neutral"; cl = sorted(set(y))
    res = {"model": a.model, "layer": c["layer"], "tau": tau, "tau_F": tau_F, "tau_h": tau_h, "oof_macro_f1_at_tau_F": f1_oof, "n_oof": n_oof, "n_human_val": n_hv, "probe": {}, "baselines": {}, "auroc": {}}
    p0 = probe_predict(ps, f["X"], tau)
    for nm, t in (("original", tau), ("tau_F", tau_F), ("tau_h", tau_h)):
        p = probe_predict(ps, f["X"], t)
        res["probe"][nm] = dict(tau=t, f1=f1_9(y, p), diff_vs_original=paired_bootstrap(y, p, p0) if nm != "original" else None,
                                reserve_neutral_recall=float((zk[odd] < t).mean()), frozen_neutral_recall=float((p[neu] == "neutral").mean()),
                                share_emotional_to_neutral=float((p[~neu & (p0 != "neutral")] == "neutral").mean()))
    # trained baselines: neutral behaviour on the reserve (odd half) and the frozen set
    Tres = np.array([r["text"] for r in cal_items], dtype=object)[odd]; Xres = c["calib"]["X"][odd]
    Pf = fam["probs"](f["X"], f["T"], cl); Pr = fam["probs"](Xres, Tres, cl); ni = cl.index("neutral")
    for k in ("hidden", "tfidf", "encoder"):
        pf = argmax_classes(Pf[k], cl); pr = argmax_classes(Pr[k], cl)
        res["baselines"][k] = dict(f1=f1_9(y, pf), reserve_neutral_recall=float((pr == "neutral").mean()), frozen_neutral_recall=float((pf[neu] == "neutral").mean()))
    # threshold-free AUROC: emotional (1) vs neutral (0)
    zf = ps.score(f["X"], "pooled").max(1); zr = zk[odd]
    scores_f = {"probe_maxz": zf, **{k: 1 - Pf[k][:, ni] for k in Pf}}; scores_r = {"probe_maxz": zr, **{k: 1 - Pr[k][:, ni] for k in Pr}}
    for k in scores_f:
        y_i = (~neu).astype(int); res["auroc"][k] = {"frozen_neutral_vs_emotional": boot_auc(y_i, scores_f[k])}
        emo = ~neu; yy = np.concatenate([np.ones(emo.sum(), int), np.zeros(len(zr), int)]); ss = np.concatenate([scores_f[k][emo], scores_r[k]])
        res["auroc"][k]["reserve_neutral_vs_frozen_emotional"] = boot_auc(yy, ss)
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = [f"# T19 neutral threshold chosen on human data (POST HOC, PLAN_v3; {a.model}, layer {c['layer']}, {c['method']}; HUM training)", "",
         f"tau (original, macro-F1 on the 225-row mixed validation set) = {tau:.2f}; tau_F (macro-F1-optimal on {n_oof} out-of-fold human rows: pool train 5-fold + {n_hv} human validation rows; OOF macro-F1 {f1_oof:.3f}) = {tau_F:.2f}; tau_h (90th percentile of max z, even half of the neutral reserve) = {tau_h:.2f}.", "",
         "Neutral recall is on the odd half of the neutral reserve (n=%d), never used to choose any threshold here; frozen macro-F1 is 8-way on the frozen GoEmotions set (n=%d)." % (int(odd.sum()), len(y)), "",
         "| probe threshold | tau | frozen macro-F1 | difference vs original | reserve neutral recall | frozen neutral recall | emotional->neutral share |", "|---|---|---|---|---|---|---|"]
    for nm, r in res["probe"].items():
        L.append(f"| {nm} | {r['tau']:.2f} | {r['f1']:.3f} | {fmt(*r['diff_vs_original']) if r['diff_vs_original'] else ''} | {r['reserve_neutral_recall']:.3f} | {r['frozen_neutral_recall']:.3f} | {r['share_emotional_to_neutral']:.3f} |")
    L += ["", "| trained baseline (argmax over 8 classes) | frozen macro-F1 | reserve neutral recall | frozen neutral recall |", "|---|---|---|---|"]
    for k, r in res["baselines"].items():
        L.append(f"| LR on {k if k != 'tfidf' else 'TF-IDF'} | {r['f1']:.3f} | {r['reserve_neutral_recall']:.3f} | {r['frozen_neutral_recall']:.3f} |")
    L += ["", "AUROC, emotional vs neutral (probe: max z; trained classifiers: 1 - P(neutral)); 95% bootstrap interval over items (500 resamples).", "",
          "| score | frozen neutral vs frozen emotional | reserve neutral vs frozen emotional |", "|---|---|---|"]
    for k, r in res["auroc"].items():
        L.append(f"| {k} | {r['frozen_neutral_vs_emotional'][0]:.3f} [{r['frozen_neutral_vs_emotional'][1]:.3f}, {r['frozen_neutral_vs_emotional'][2]:.3f}] | {r['reserve_neutral_vs_frozen_emotional'][0]:.3f} [{r['reserve_neutral_vs_frozen_emotional'][1]:.3f}, {r['reserve_neutral_vs_frozen_emotional'][2]:.3f}] |")
    Path(a.out).write_text("\n".join(L) + "\n"); print("\n".join(L))


# ------------------------------------------------------------------ T20
def bucket_idx(nw):
    for i, (lo, hi) in enumerate(LEN_BUCKETS):
        if lo <= nw <= hi:
            return i
    return 0


def share(alarm, b, mask=None):
    out = []
    for i in range(len(LEN_BUCKETS)):
        m = (b == i) if mask is None else (b == i) & mask
        out.append((int(m.sum()), float(alarm[m].mean()) if m.sum() else float("nan")))
    return out


def cmd_pooling(a):
    from probekit_capture import Extractor
    c = load(a); items = load_jsonl(a.calib); layer, skip = c["layer"], c["skip"]
    tr = c["tr_all"]; ps = fit_directions(c["Xc"][tr], c["cat"][tr], EMOTIONS, layer, method=c["method"], **c["cfg"]); calibrate_pooled(ps, c["Xc"][c["cal"]])   # the length analysis' original probe (probekit_length_calibration.eval)
    X0 = c["calib"]["X"]; Z0 = ps.score(X0, "pooled"); alarm0 = (np.abs(Z0) > 3).any(1)
    b = np.array([bucket_idx(r["n_words"]) for r in items])
    ex = Extractor(a.model); ntok = np.array([len(ex.encode(r["text"])) for r in items]); fb = ntok <= skip + 1
    Xs = {1: X0.copy(), 0: X0.copy()}; maxdiff = 0.0
    for i in np.where(fb)[0]:
        st = ex.states(items[i]["text"], [layer])[layer]
        maxdiff = max(maxdiff, float(np.abs(st[min(skip, len(st) - 1):].mean(0) - X0[i]).max()))
        for s in (1, 0):
            Xs[s][i] = st[min(s, len(st) - 1):].mean(0)
    alarm = {s: (np.abs(ps.score(Xs[s], "pooled")) > 3).any(1) for s in (1, 0)}
    res = {"model": a.model, "layer": layer, "skip": skip, "n": len(items), "n_fallback": int(fb.sum()), "reproduce_maxabs_diff": maxdiff,
           "buckets": [f"{lo}-{hi}" if hi < 10 ** 5 else f"{lo}+" for lo, hi in LEN_BUCKETS],
           "fallback_share": [float(fb[b == i].mean()) if (b == i).any() else float("nan") for i in range(len(LEN_BUCKETS))],
           "original": share(alarm0, b), "skip1": share(alarm[1], b), "skip0": share(alarm[0], b), "original_no_fallback": share(alarm0, b, ~fb)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = [f"# T20 is the length effect a pooling artifact? (POST HOC, PLAN_v3; {a.model}, layer {layer}, skip {skip}; n={len(items)} neutral human passages)", "",
         f"{int(fb.sum())} passages have at most skip+1 = {skip + 1} tokens and fall back to the last token alone in the original pooling. Re-extracted states for those passages reproduce the cached ones (max abs difference {maxdiff:.2e}). Alarm = any |z| > 3, original calibration and probe of the length analysis.", "",
         "| words | n | passages on fallback | alarm, original (fallback = last token) | alarm, mean over tokens[1:] | alarm, mean over tokens[0:] | alarm, original, non-fallback only (n) |", "|---|---|---|---|---|---|---|"]
    for i, nm in enumerate(res["buckets"]):
        nn = res["original"][i][0]; nf = res["original_no_fallback"][i]
        L.append(f"| {nm} | {nn} | {res['fallback_share'][i]:.1%} | {res['original'][i][1]:.1%} | {res['skip1'][i][1]:.1%} | {res['skip0'][i][1]:.1%} | " + (f"{nf[1]:.1%} ({nf[0]})" if nf[0] else "none") + " |")
    Path(a.out).write_text("\n".join(L) + "\n"); print("\n".join(L))


# ------------------------------------------------------------------ neutral recall by length (added after the first PLAN_v3 runs; post hoc)
def cmd_lengthrecall(a):
    """Neutral recall per length bucket on all 5,014 reserve passages for the probe (original tau) and the three trained classifiers.
    The human training pool keeps comments of 4-80 words (probekit_testset.build_pool min_words=4), so the 1-3 word buckets are extrapolation for every system."""
    c = load(a); fam = fit_family(c); items = load_jsonl(a.calib); cl = sorted(set(c["sets"]["frozen"]["y"]))
    b = np.array([bucket_idx(r["n_words"]) for r in items]); Tt = np.array([r["text"] for r in items], dtype=object); X = c["calib"]["X"]
    zk = fam["ps"].score(X, "pooled").max(1); P = fam["probs"](X, Tt, cl)
    neutral = {"probe (original tau)": zk < fam["tau"], **{f"LR on {k}": argmax_classes(P[k], cl) == "neutral" for k in ("hidden", "tfidf", "encoder")}}
    names = [f"{lo}-{hi}" if hi < 10 ** 5 else f"{lo}+" for lo, hi in LEN_BUCKETS]
    res = {"model": a.model, "n": len(items), "buckets": names, "n_per_bucket": [int((b == i).sum()) for i in range(len(LEN_BUCKETS))],
           "recall": {k: [float(v[b == i].mean()) for i in range(len(LEN_BUCKETS))] for k, v in neutral.items()}, "overall": {k: float(v.mean()) for k, v in neutral.items()}}
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = [f"# Neutral recall by length (POST HOC, added after the first PLAN_v3 runs; {a.model}; all {len(items)} reserve passages, none used to fit any system)", "",
         "Human training comments are 4-80 words (min_words=4), so the 1-3 word buckets are outside every trained system's training range. The reserve holds up to 900 comments per bucket, so overall recall is not a natural base rate.", "",
         "| system | " + " | ".join(f"{n} words (n={m})" for n, m in zip(names, res["n_per_bucket"])) + " | overall |", "|---|" + "---|" * (len(names) + 1)]
    for k, v in res["recall"].items():
        L.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {res['overall'][k]:.3f} |")
    Path(a.out).write_text("\n".join(L) + "\n"); print("\n".join(L))


# ------------------------------------------------------------------ summary
def cmd_summary(a):
    M = {}
    for d in a.dirs:
        d = Path(d); M[d.name] = {k: json.loads((d / f"{k}.json").read_text()) for k in ("t17", "t19", "t20") if (d / f"{k}.json").exists()}
    L = ["# PLAN_v3 verdicts (POST HOC; rules written in PLAN_v3.md before the runs)", ""]
    cells = lambda r, key, st: [r["sets"][s]["diff"][key] for s in SETS]
    # T17
    win = lose = 0; tot = 0
    for m, r in M.items():
        if "t17" not in r: continue
        for s in SETS:
            mm, lo, hi = r["t17"]["sets"][s]["diff"]["lr_hidden - lr_encoder"]; tot += 1; win += lo > 0; lose += hi < 0
    v = "hidden states (trained classifier) better than the encoder" if win >= 6 and lose <= 2 else "worse" if lose >= 6 and win <= 2 else "mixed"
    L += [f"## T17 LR-hidden minus LR-encoder: wins {win}, losses {lose} of {tot} model-by-set cells -> **{v}**", ""]
    # T18
    n1 = n2 = 0; k = 0
    for m, r in M.items():
        if "t17" not in r: continue
        k += 1; d = r["t17"]["sets"]["frozen"]["diff"]; n1 += d["fusion_hidden - tfidf"][1] > 0; n2 += d["fusion_hidden - fusion_encoder"][1] > 0
    L += [f"## T18 fusion on the frozen set: fusion-hidden minus TF-IDF above 0 on {n1} of {k} models -> **{'hidden states add information beyond lexical features' if n1 >= 2 else 'not shown'}**; fusion-hidden minus fusion-encoder above 0 on {n2} of {k} -> **{'beyond what a generic encoder adds' if (n1 >= 2 and n2 >= 2) else 'not shown'}**", ""]
    # T19
    ok = 0; k = 0
    for m, r in M.items():
        if "t19" not in r: continue
        k += 1; p = r["t19"]["probe"]; ok += (p["tau_F"]["f1"] >= p["original"]["f1"] - 0.02) and p["tau_F"]["reserve_neutral_recall"] >= 0.60
    L += [f"## T19 H10: tau_F within 0.02 of original macro-F1 and reserve neutral recall >= 0.60 on {ok} of {k} models -> **{'rule met: a human-validated threshold largely repairs neutral detection' if ok >= 2 else 'rule not met: the one-threshold claim stays'}**", ""]
    # T20
    ok = 0; k = 0
    for m, r in M.items():
        if "t20" not in r: continue
        k += 1; t = r["t20"]; s1 = t["skip1"]; a1, a2 = s1[0][1], s1[-1][1]
        nofb = [(t["original_no_fallback"][i][1]) for i in range(len(t["buckets"])) if t["original_no_fallback"][i][0] and t["fallback_share"][i] == 0]
        mono = all(nofb[i + 1] <= nofb[i] + 0.02 for i in range(len(nofb) - 1))
        ok += (a1 >= 2 * a2) and mono
    L += [f"## T20 H11: under skip=1 the shortest bucket's alarm share is at least twice the 20+ bucket's and non-fallback buckets are non-increasing on {ok} of {k} models -> **{'not a pooling artifact' if ok >= 2 else 'pooling artifact (or not established)'}**", ""]
    Path(a.out).write_text("\n".join(L) + "\n"); print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("matrix", "threshold", "pooling", "lengthrecall"):
        r = sp.add_parser(nm); r.add_argument("--model", required=True); r.add_argument("--cache-dir", required=True); r.add_argument("--eval-dir", required=True)
        r.add_argument("--corpus", required=True); r.add_argument("--pool", default="data/corpus/corpus_human_goemotions_pool.jsonl"); r.add_argument("--testsets", default="data/testsets")
        r.add_argument("--calib", default="data/testsets/goemotions_calibration.jsonl"); r.add_argument("--out", required=True)
    s = sp.add_parser("summary"); s.add_argument("--dirs", nargs="+", required=True); s.add_argument("--out", required=True)
    a = ap.parse_args(); {"matrix": cmd_matrix, "threshold": cmd_threshold, "pooling": cmd_pooling, "lengthrecall": cmd_lengthrecall, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
