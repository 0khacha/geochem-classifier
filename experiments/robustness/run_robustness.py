"""Contrôles de robustesse du modèle de production.

1. Artefact Nb (valeurs manquantes informatives) :
   N-a sans Nb ; N-b sans les colonnes à plus de 30 % de valeurs manquantes ;
   N-c toutes les colonnes + indicateurs de valeur manquante.
2. Signature de lot :
   L-a sans les échantillons atypiques (Ag = 0, As < 0,5 ppm, Sb < 0,01 ppm) ;
   L-b limites de détection harmonisées : toute valeur sous la limite la plus
   haute observée pour l'élément est remplacée par cette limite / 2.

Protocole repris de experiments/ag_ablation : validation croisée stratifiée
répétée 5 x 10, mêmes plis pour toutes les conditions, test t corrigé de
Nadeau & Bengio, modèle et hyperparamètres de production.

Usage :
    python -m experiments.robustness.run_robustness --data "data/BDD ICP.xlsx"
"""
from __future__ import annotations

import argparse
import json
import logging
import textwrap
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from experiments.ag_ablation.run_ablation import (
    _single_thread,
    corrected_ci,
    corrected_ttest,
    fmt_p,
    suspicious_mask,
    wilcoxon_p,
)
from src.config import CLASSES, DEFAULT_DATA_PATH, FEATURE_COLUMNS, RANDOM_STATE, TARGET_COL
from src.plotting import A4_WIDTH, CLASS_COLORS, bar_values, save, setup_style
from src.preprocess import load_dataset, match_columns, parse_value, read_table
from src.train import MODEL_NAMES, build_pipeline, compare_models, split_indices

logger = logging.getLogger("robustness")

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results"
MISSING_THRESHOLD = 30.0   # % de valeurs manquantes
DECISION_THRESHOLD = 0.01  # perte de macro-F1 tolérée pour retirer des colonnes
METRICS = ["f1_macro", "balanced_accuracy", "roc_auc_ovr"] + [f"recall_{c}" for c in CLASSES]
CONDITION_COLORS = {
    "A0": "#1F77B4", "N-a": "#2CA02C", "N-b": "#9467BD", "N-c": "#17BECF",
    "L-a-eval": "#BCBD22", "L-a": "#8C564B", "L-b": "#E377C2",
}

# Hypothèses formulées AVANT l'exécution (ne pas modifier a posteriori)
HYPOTHESES = {
    "H1": ("Artefact Nb : l'information de Nb tient surtout à son taux de valeurs manquantes, très différent "
           "entre classes. Retirer Nb (N-a) coûte moins de 0,01 de macro-F1, et ajouter des indicateurs de "
           "valeur manquante (N-c) ne change pas le score de plus de 0,01 (dans un sens ou dans l'autre)."),
    "H2": ("Signature de lot : le modèle ne dépend pas des valeurs atypiques de lot. Exclure les échantillons "
           "atypiques (L-a) et harmoniser les limites de détection (L-b) coûtent chacun moins de 0,01 de macro-F1."),
}


# ---------------------------------------------------------------------------
# Préparation des variantes de données
# ---------------------------------------------------------------------------
def detection_limits(path) -> pd.DataFrame:
    """Limites de détection explicites ('<x' ou valeur négative) observées par élément."""
    raw = read_table(path)
    mapping = match_columns(raw, FEATURE_COLUMNS)
    rows = []
    for col in FEATURE_COLUMNS:
        if col not in mapping or col == "PF (%)":  # PF négative = valeur physique, pas une limite
            continue
        limits = []
        for v in raw[mapping[col]]:
            if isinstance(v, str) and v.strip()[:1] in "<≤":
                lim = parse_value(v) * 2  # parse_value renvoie x/2
                if np.isfinite(lim) and lim > 0:  # '<0' n'est pas une limite exploitable
                    limits.append(round(lim, 6))
            elif isinstance(v, (int, float)) and not pd.isna(v) and v < 0:
                limits.append(abs(float(v)))
        if limits:
            s = pd.Series(limits)
            rows.append({"element": col, "limite_min": s.min(), "limite_max": s.max(),
                         "n_limites_distinctes": s.nunique(), "n_censurees": len(s)})
    return pd.DataFrame(rows)


def harmonize_limits(X: pd.DataFrame, limits: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Toute valeur sous la limite la plus haute de l'élément -> limite / 2."""
    Xh = X.copy()
    changed = {}
    for _, r in limits.iterrows():
        col, lim = r["element"], r["limite_max"]
        if lim <= 0:
            continue
        mask = Xh[col] < lim
        changed[col] = int(mask.sum())
        Xh.loc[mask, col] = lim / 2
    return Xh, changed


# ---------------------------------------------------------------------------
# Validation croisée
# ---------------------------------------------------------------------------
def run_fold(model_name, X, y, cols, tr, te, fold_id, n_splits, seed, indicators):
    pipe = _single_thread(build_pipeline(model_name, seed))
    if indicators:
        pipe.set_params(imputer__add_indicator=True)
    pipe.fit(X.iloc[tr][cols], y.iloc[tr])
    Xte, yte = X.iloc[te][cols], y.iloc[te]
    pred = pipe.predict(Xte)
    proba = pipe.predict_proba(Xte)
    row = {
        "repeat": fold_id // n_splits, "fold": fold_id % n_splits, "n_train": len(tr), "n_test": len(te),
        "f1_macro": f1_score(yte, pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(yte, pred),
        "roc_auc_ovr": roc_auc_score(yte, proba, multi_class="ovr", labels=list(pipe.classes_)),
    }
    for cls, r in zip(CLASSES, recall_score(yte, pred, labels=CLASSES, average=None, zero_division=0)):
        row[f"recall_{cls}"] = r
    return row


def run_condition(cid, model_name, X, y, cols, splits, n_splits, seed, n_jobs,
                  indicators=False, train_keep=None, test_keep=None):
    """``train_keep`` / ``test_keep`` : masques booléens des échantillons conservés dans chaque pli."""
    jobs = []
    for i, (tr, te) in enumerate(splits):
        if train_keep is not None:
            tr = tr[train_keep[tr]]
        if test_keep is not None:
            te = te[test_keep[te]]
        jobs.append(delayed(run_fold)(model_name, X, y, cols, tr, te, i, n_splits, seed, indicators))
    rows = Parallel(n_jobs=n_jobs)(jobs)
    return [dict(r, condition=cid, n_features=len(cols)) for r in rows]


def compare(scores, ref, other, metric):
    a = scores[scores.condition == ref].sort_values(["repeat", "fold"])
    b = scores[scores.condition == other].sort_values(["repeat", "fold"])
    diff = a[metric].to_numpy() - b[metric].to_numpy()
    n_train = float(np.mean(np.r_[a["n_train"], b["n_train"]]))
    n_test = float(np.mean(np.r_[a["n_test"], b["n_test"]]))
    mean, ci, p, _ = corrected_ttest(diff, n_train, n_test)
    sd = diff.std(ddof=1)
    return {"diff_mean": mean, "diff_ci_low": ci[0], "diff_ci_high": ci[1], "p_nadeau_bengio": p,
            "p_wilcoxon": wilcoxon_p(a[metric], b[metric]), "cohen_dz": mean / sd if sd > 0 else np.nan}


def summarize(scores, labels):
    rows = []
    for cid, label in labels.items():
        sub = scores[scores.condition == cid]
        row = {"condition": cid, "description": label, "n_features": int(sub["n_features"].iloc[0]),
               "n_test_moyen": float(sub["n_test"].mean())}
        for m in METRICS:
            lo, hi = corrected_ci(sub[m], sub["n_train"].mean(), sub["n_test"].mean())
            row.update({f"{m}_mean": sub[m].mean(), f"{m}_std": sub[m].std(ddof=1),
                        f"{m}_ci95_low": lo, f"{m}_ci95_high": hi})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_missing(X, y, out):
    miss = (X.isna().mean() * 100).sort_values(ascending=False)
    cols = miss[miss > 5].index.tolist()
    fig, ax = plt.subplots(figsize=(A4_WIDTH, 4))
    x = np.arange(len(cols))
    w = 0.27
    for k, cls in enumerate(CLASSES):
        vals = [X.loc[y == cls, c].isna().mean() * 100 for c in cols]
        bar_values(ax, x + (k - 1) * w, vals, width=w, color=CLASS_COLORS[cls], fmt="{:.0f}",
                   label=f"{cls} (n={int((y == cls).sum())})")
    ax.axhline(MISSING_THRESHOLD, color="black", ls="--", lw=0.8)
    ax.text(len(cols) - 0.5, MISSING_THRESHOLD + 1, f"seuil {MISSING_THRESHOLD:.0f} %", ha="right", fontsize=7)
    ax.set_xticks(x, [f"{c.split(' ')[0]}\n(total {miss[c]:.0f} %)" for c in cols], fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Valeurs manquantes (%)")
    ax.set_title("Taux de valeurs manquantes par classe (variables à plus de 5 % de manquants)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return save(fig, out / "valeurs_manquantes_par_classe.png")


def fig_limits(limits, changed, out):
    df = limits.sort_values("limite_max", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 1.3, 4.2))
    x = np.arange(len(df))
    w = 0.38
    ax.bar(x - w / 2, df["limite_min"], width=w, color="#9ECAE1", label="limite la plus basse observée")
    ax.bar(x + w / 2, df["limite_max"], width=w, color="#08519C", label="limite la plus haute observée (utilisée)")
    for i, r in df.iterrows():
        ax.text(i - w / 2, r["limite_min"] * 1.15, f"{r['limite_min']:g}", ha="center", va="bottom", fontsize=6, rotation=90)
        ax.text(i + w / 2, r["limite_max"] * 1.15, f"{r['limite_max']:g}", ha="center", va="bottom", fontsize=6, rotation=90)
    ax.set_yscale("log")
    ax.set_ylim(df["limite_min"].min() / 2, df["limite_max"].max() * 20)
    ax.set_xticks(x, [f"{e.split(' ')[0]}\n({changed.get(e, 0)})" for e in df["element"]], fontsize=7)
    ax.set_ylabel("Limite de détection (unité de la colonne, échelle log)")
    ax.set_title("Limites de détection explicites par élément\n(entre parenthèses : nombre de valeurs remplacées par limite / 2 en L-b)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    return save(fig, out / "limites_detection.png")


def fig_boxplots(scores, summary, tests, ids, labels, title, path):
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 0.95, 4.6))
    data = [scores.loc[scores.condition == c, "f1_macro"].to_numpy() for c in ids]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": "black"},
                    flierprops={"marker": ".", "markersize": 3})
    for patch, c in zip(bp["boxes"], ids):
        patch.set_facecolor(CONDITION_COLORS[c])
        patch.set_alpha(0.75)
    lo, hi = min(d.min() for d in data), max(d.max() for d in data)
    span = hi - lo
    s = summary.set_index("condition")
    for i, c in enumerate(ids, start=1):
        txt = f"{s.loc[c, 'f1_macro_mean']:.3f}\n± {s.loc[c, 'f1_macro_std']:.3f}"
        if c in tests:
            t = tests[c]
            txt += f"\nΔ {-t['diff_mean']:+.3f}\n{fmt_p(t['p_nadeau_bengio'])}\n(vs {t['ref']})"
        ax.text(i, hi + 0.04 * span, txt, ha="center", va="bottom", fontsize=6.5)
    ax.set_ylim(lo - 0.05 * span, hi + 0.75 * span)
    ax.set_xticks(range(1, len(ids) + 1), [f"{c}\n" + "\n".join(textwrap.wrap(labels[c], 16)) for c in ids], fontsize=6.5)
    ax.set_ylabel("Macro-F1 par pli (5 plis x 10 répétitions)")
    ax.set_title(title + "\n(moyenne ± écart-type ; Δ et p : t corrigé apparié)")
    fig.tight_layout()
    return save(fig, path)


def fig_deltas(tests, labels, out):
    ids = list(tests)
    fig, ax = plt.subplots(figsize=(A4_WIDTH, 0.55 * len(ids) + 1.6))
    y = np.arange(len(ids))[::-1]
    for yi, c in zip(y, ids):
        t = tests[c]
        d, lo, hi = -t["diff_mean"], -t["diff_ci_high"], -t["diff_ci_low"]
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=CONDITION_COLORS[c], capsize=3)
        ax.text(hi + 0.002, yi, f"{d:+.3f} [{lo:+.3f} ; {hi:+.3f}]  {fmt_p(t['p_nadeau_bengio'])}",
                va="center", fontsize=7)
    ax.axvline(0, color="black", lw=0.8)
    for v in (-DECISION_THRESHOLD, DECISION_THRESHOLD):
        ax.axvline(v, color="grey", ls="--", lw=0.8)
    ax.text(-DECISION_THRESHOLD, len(ids) - 0.4, "-0,01", ha="center", fontsize=7, color="grey")
    ax.set_yticks(y, [f"{c} vs {tests[c]['ref']}\n{labels[c]}" for c in ids], fontsize=7)
    xmin = min(-tests[c]["diff_ci_high"] for c in ids)
    xmax = max(-tests[c]["diff_ci_low"] for c in ids)
    ax.set_xlim(min(xmin, -0.02) - 0.005, xmax + 0.04)
    ax.set_ylim(-0.7, len(ids) - 0.2)
    ax.set_xlabel("Écart de macro-F1 avec la référence (condition - référence), IC 95 % corrigé")
    ax.set_title("Synthèse : écart de macro-F1 de chaque contrôle (seuil de décision ± 0,01)")
    fig.tight_layout()
    return save(fig, out / "synthese_ecarts.png")


def fig_recall(summary, ids, labels, out):
    s = summary.set_index("condition")
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 1.25, 4.6))
    w = 0.8 / len(ids)
    x = np.arange(len(CLASSES))
    for k, c in enumerate(ids):
        means = [s.loc[c, f"recall_{cls}_mean"] for cls in CLASSES]
        stds = [s.loc[c, f"recall_{cls}_std"] for cls in CLASSES]
        pos = x - 0.4 + w / 2 + k * w
        ax.bar(pos, means, width=w, yerr=stds, capsize=1.5, color=CONDITION_COLORS[c],
               label=f"{c} - {labels[c]}", error_kw={"lw": 0.6})
        for xi, m, sd in zip(pos, means, stds):
            ax.text(xi, m + sd + 0.01, f"{m:.2f} ± {sd:.2f}", rotation=90, ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(x, CLASSES)
    for tick, cls in zip(ax.get_xticklabels(), CLASSES):
        tick.set_color(CLASS_COLORS[cls] if cls != "STERILE" else "#555555")
        tick.set_fontweight("bold")
    ax.set_ylim(0, 1.4)
    ax.set_ylabel("Rappel (moyenne ± écart-type sur 50 plis)")
    ax.set_title("Rappel par classe selon la condition")
    ax.legend(ncol=2, fontsize=6, loc="upper center")
    fig.tight_layout()
    return save(fig, out / "rappel_par_classe.png")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Contrôles de robustesse du modèle de production.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Dossier des résultats")
    parser.add_argument("--model", default="auto", choices=["auto"] + MODEL_NAMES)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    setup_style()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Toutes les 36 colonnes, indépendamment des exclusions de production
    X, y = load_dataset(args.data)
    all_cols = list(X.columns)

    if args.model == "auto":
        tr_idx, _ = split_indices(y, test_size=0.2, random_state=args.seed)
        cv_sel = compare_models(MODEL_NAMES, X.iloc[tr_idx], y.iloc[tr_idx], random_state=args.seed)
        model_name = max(cv_sel, key=lambda m: cv_sel[m]["cv_f1_macro_mean"])
    else:
        model_name, cv_sel = args.model, {}
    logger.info("Modèle : %s", model_name)

    missing = X.isna().mean() * 100
    high_missing = missing[missing > MISSING_THRESHOLD].index.tolist()
    missing_by_class = {c: (X[c].isna().groupby(y).mean().reindex(CLASSES) * 100).round(1).to_dict()
                        for c in missing[missing > 5].index}
    limits = detection_limits(args.data)
    limits.to_csv(out / "limites_detection.csv", index=False)
    Xh, changed = harmonize_limits(X, limits)
    keep = ~suspicious_mask(X).to_numpy()
    logger.info("Colonnes > %.0f %% de manquants : %s", MISSING_THRESHOLD, high_missing)
    logger.info("Échantillons atypiques exclus en L-a : %d", int((~keep).sum()))

    labels = {
        "A0": "Toutes les variables (référence)",
        "N-a": "Sans Nb",
        "N-b": "Sans " + ", ".join(c.split(" ")[0] for c in high_missing) + f" (> {MISSING_THRESHOLD:.0f} % manquants)",
        "N-c": "Toutes + indicateurs de valeur manquante",
        "L-a-eval": "Modèle A0 évalué sans les atypiques",
        "L-a": "Entraîné et évalué sans les atypiques",
        "L-b": "Limites de détection harmonisées",
    }
    splits = list(RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats,
                                          random_state=args.seed).split(X, y))
    common = dict(model_name=model_name, y=y, splits=splits, n_splits=args.n_splits, seed=args.seed, n_jobs=args.n_jobs)
    runs = {
        "A0": dict(X=X, cols=all_cols),
        "N-a": dict(X=X, cols=[c for c in all_cols if c != "Nb (g/t)"]),
        "N-b": dict(X=X, cols=[c for c in all_cols if c not in high_missing]),
        "N-c": dict(X=X, cols=all_cols, indicators=True),
        "L-a-eval": dict(X=X, cols=all_cols, test_keep=keep),
        "L-a": dict(X=X, cols=all_cols, train_keep=keep, test_keep=keep),
        "L-b": dict(X=Xh, cols=all_cols),
    }
    rows = []
    for cid, kw in runs.items():
        t = time.time()
        r = run_condition(cid, **common, **kw)
        rows += r
        logger.info("  %-9s %-50s macro-F1 = %.3f (%.0f s)", cid, labels[cid],
                    np.mean([x["f1_macro"] for x in r]), time.time() - t)
    scores = pd.DataFrame(rows)[["condition", "n_features", "repeat", "fold", "n_train", "n_test"] + METRICS]
    scores.to_csv(out / "scores_per_fold.csv", index=False, float_format="%.5f")
    summary = summarize(scores, labels)

    refs = {"N-a": "A0", "N-b": "A0", "N-c": "A0", "L-a-eval": "A0", "L-a": "A0", "L-b": "A0"}
    tests, tests_rows = {}, []
    for cid, ref in refs.items():
        for m in ["f1_macro", "balanced_accuracy", "recall_POTENTIEL", "recall_MINERAI"]:
            t = compare(scores, ref, cid, m)
            tests_rows.append({"condition": cid, "reference": ref, "metric": m, **t})
            if m == "f1_macro":
                tests[cid] = dict(t, ref=ref)
    # L-a contre le même modèle A0 évalué sur les mêmes échantillons (effet de l'entraînement seul)
    for m in ["f1_macro", "balanced_accuracy", "recall_POTENTIEL", "recall_MINERAI"]:
        t = compare(scores, "L-a-eval", "L-a", m)
        tests_rows.append({"condition": "L-a", "reference": "L-a-eval", "metric": m, **t})
        if m == "f1_macro":
            tests["L-a (entraînement)"] = dict(t, ref="L-a-eval")
    tests_df = pd.DataFrame(tests_rows)
    tests_df.to_csv(out / "tests.csv", index=False, float_format="%.5f")
    summary.to_csv(out / "summary.csv", index=False, float_format="%.5f")

    # Décision (règle fixée avant exécution) : retirer le plus grand ensemble de colonnes
    # dont la perte de macro-F1 par rapport à A0 est inférieure à 0,01.
    loss = {c: tests[c]["diff_mean"] for c in ("N-a", "N-b")}
    removed = {"N-a": ["Nb (g/t)"], "N-b": high_missing}
    qualifying = [c for c in ("N-b", "N-a") if loss[c] < DECISION_THRESHOLD]
    decision = qualifying[0] if qualifying else None
    excluded = removed[decision] if decision else []
    final_id = decision or "A0"
    logger.info("Décision : %s -> colonnes exclues du modèle de production : %s", decision, excluded)

    # Figures
    labels_fig = dict(labels)
    labels_fig["L-a (entraînement)"] = "Effet de l'entraînement sans atypiques"
    CONDITION_COLORS["L-a (entraînement)"] = CONDITION_COLORS["L-a"]
    figs = [
        fig_missing(X, y, out),
        fig_limits(limits, changed, out),
        fig_boxplots(scores, summary, tests, ["A0", "N-a", "N-b", "N-c"], labels,
                     "Artefact Nb : macro-F1 par condition", out / "comparaison_nb.png"),
        fig_boxplots(scores, summary, {k: v for k, v in tests.items() if k in ("L-a-eval", "L-b")} |
                     {"L-a": tests["L-a (entraînement)"]},
                     ["A0", "L-a-eval", "L-a", "L-b"], labels,
                     "Signature de lot : macro-F1 par condition", out / "comparaison_lots.png"),
        fig_deltas(tests, labels_fig, out),
        fig_recall(summary, list(labels), labels, out),
    ]

    meta = {
        "model": model_name, "model_selection_cv": cv_sel, "n_samples": len(X),
        "class_counts": y.value_counts().reindex(CLASSES).to_dict(), "seed": args.seed,
        "n_splits": args.n_splits, "n_repeats": args.n_repeats,
        "missing_pct": missing[missing > 0].round(1).to_dict(), "missing_by_class": missing_by_class,
        "high_missing": high_missing, "n_suspicious": int((~keep).sum()),
        "suspicious_by_class": y[~keep].value_counts().to_dict(), "values_changed_Lb": changed,
        "decision": decision, "excluded_features": excluded, "final_condition": final_id,
        "runtime_s": time.time() - t0,
    }
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=float)
    write_report(out, summary, tests, tests_df, labels, limits, meta)
    logger.info("Terminé en %.1f min.", (time.time() - t0) / 60)
    for p in figs:
        logger.info("  figure : %s", p.name)


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def write_report(out, summary, tests, tests_df, labels, limits, meta):
    s = summary.set_index("condition")

    def m(cid, metric="f1_macro"):
        r = s.loc[cid]
        return (f"{r[f'{metric}_mean']:.3f} ± {r[f'{metric}_std']:.3f} "
                f"[{r[f'{metric}_ci95_low']:.3f} ; {r[f'{metric}_ci95_high']:.3f}]")

    def d(cid, metric="f1_macro", ref=None):
        q = tests_df[(tests_df.condition == cid) & (tests_df.metric == metric)]
        if ref:
            q = q[q.reference == ref]
        t = q.iloc[0]
        return (f"{-t['diff_mean']:+.3f} [{-t['diff_ci_high']:+.3f} ; {-t['diff_ci_low']:+.3f}], "
                f"{fmt_p(t['p_nadeau_bengio'])}, d_z = {-t['cohen_dz']:.2f}")

    loss_a, loss_b = tests["N-a"]["diff_mean"], tests["N-b"]["diff_mean"]
    gain_c = -tests["N-c"]["diff_mean"]
    h1 = loss_a < DECISION_THRESHOLD and abs(gain_c) < DECISION_THRESHOLD
    la, lb = tests["L-a"]["diff_mean"], tests["L-b"]["diff_mean"]
    h2 = la < DECISION_THRESHOLD and lb < DECISION_THRESHOLD
    n = meta["n_samples"]
    cc = meta["class_counts"]
    final = meta["final_condition"]

    def verdict(ok):
        return "**confirmée**" if ok else "**infirmée**"

    L = []
    w = L.append
    w("# Contrôles de robustesse du modèle de production\n")
    w(f"*Résultats produits par `python -m experiments.robustness.run_robustness` (graine {meta['seed']}, "
      f"durée {meta['runtime_s'] / 60:.1f} min). Valeurs relues depuis `summary.csv`, `tests.csv` et `metadata.json`.*\n")

    w("## 1. Objectif et hypothèses\n")
    w("L'expérience d'ablation de Ag a mis en évidence deux sources possibles de raccourcis : (i) Nb, "
      "manquant pour une grande partie des échantillons avec un taux très différent selon la classe ; "
      "(ii) une signature de lot (Ag exactement nul, As et Sb très bas, limites de détection différentes "
      "selon les campagnes). L'objectif est de mesurer la dépendance du modèle à ces artefacts et de "
      "décider des colonnes à conserver en production.\n")
    w("Hypothèses formulées avant l'exécution :\n")
    for k, v in HYPOTHESES.items():
        w(f"- **{k}** - {v}")
    w(f"\nRègle de décision fixée avant l'exécution : si N-a ou N-b perd moins de 0,01 de "
      "macro-F1 par rapport à A0 (moyenne des différences appariées), les colonnes correspondantes sont "
      "retirées du modèle de production ; si les deux conditions satisfont la règle, l'ensemble le plus large "
      "(N-b) est retenu.\n")

    w("## 2. Données\n")
    w(f"- {n} échantillons après nettoyage : STERILE {cc['STERILE']} ({cc['STERILE'] / n:.1%}), "
      f"POTENTIEL {cc['POTENTIEL']} ({cc['POTENTIEL'] / n:.1%}), MINERAI {cc['MINERAI']} ({cc['MINERAI'] / n:.1%}) ; "
      "36 variables ; nettoyage identique à la production (`load_dataset`).")
    w("- Valeurs manquantes par classe (variables à plus de 5 % de manquants) :\n")
    w("| Variable | Total | STERILE | POTENTIEL | MINERAI |\n|---|---|---|---|---|")
    for c, rates in meta["missing_by_class"].items():
        w(f"| {c} | {meta['missing_pct'][c]:.1f} % | " + " | ".join(f"{rates[k]:.1f} %" for k in CLASSES) + " |")
    w("")
    w(f"- Échantillons atypiques (Ag = 0, As < 0,5 ppm ou Sb < 0,01 ppm) : {meta['n_suspicious']} : "
      + ", ".join(f"{v} {k}" for k, v in meta["suspicious_by_class"].items()) + ".")
    hetero = limits[limits["n_limites_distinctes"] > 1]
    w(f"- Limites de détection explicites (`<x`) : {len(limits)} éléments en ont ; {len(hetero)} ont des "
      "limites différentes selon les échantillons (indice de plusieurs campagnes ou méthodes) : "
      + ", ".join(f"{r['element'].split(' ')[0]} ({r['limite_min']:g} à {r['limite_max']:g})" for _, r in hetero.iterrows())
      + ". Ag, As et Sb n'ont aucune limite explicite : leurs valeurs atypiques sont des zéros ou des "
      "valeurs très basses, traités par L-a et non par L-b.\n")

    w("## 3. Méthode\n")
    w("| ID | Condition |\n|---|---|")
    for cid, lab in labels.items():
        w(f"| {cid} | {lab} |")
    w("")
    w(f"- **Modèle** : `{meta['model']}`, choisi comme en production, hyperparamètres fixes ; pipeline de "
      "production (imputation médiane -> log1p -> standardisation -> modèle). N-c ajoute à l'imputation un "
      "indicateur binaire par colonne ayant des valeurs manquantes (`SimpleImputer(add_indicator=True)`).")
    w(f"- **Validation** : {meta['n_splits']} plis x {meta['n_repeats']} répétitions stratifiés, mêmes plis pour toutes "
      "les conditions (protocole de l'expérience d'ablation de Ag).")
    w("- **L-a** : dans chaque pli, les échantillons atypiques sont retirés de l'entraînement et du test. "
      "Le jeu de test changeant, deux comparaisons sont faites : L-a contre A0 (effet total) et L-a contre "
      "L-a-eval, le modèle A0 évalué sur les mêmes échantillons de test que L-a (effet de l'entraînement seul).")
    w("- **L-b** : pour chaque élément ayant des limites explicites, toute valeur inférieure à la limite la plus "
      "haute observée est remplacée par cette limite / 2 (règle `<x` -> x/2 appliquée à une limite commune). "
      "Les limites sont lues sur tout le fichier (information sans la cible).")
    w("- **Statistiques** : IC à 95 % et test t apparié corrigés de Nadeau & Bengio ; Wilcoxon et d_z dans `tests.csv`.\n")

    w("## 4. Résultats\n")
    w("### 4.1 Scores par condition\n")
    w("Moyenne ± écart-type [IC 95 % corrigé] sur 50 plis.\n")
    w("| Condition | Macro-F1 | Balanced acc. | ROC-AUC | Rappel POTENTIEL | Rappel MINERAI |\n|---|---|---|---|---|---|")
    for cid, lab in labels.items():
        w(f"| {cid} {lab} | {m(cid)} | {m(cid, 'balanced_accuracy')} | {m(cid, 'roc_auc_ovr')} | "
          f"{m(cid, 'recall_POTENTIEL')} | {m(cid, 'recall_MINERAI')} |")
    w("")
    w("### 4.2 Écarts appariés (condition - référence), macro-F1\n")
    w("| Condition | Référence | Écart [IC 95 %], p, d_z |\n|---|---|---|")
    for cid, ref in [("N-a", "A0"), ("N-b", "A0"), ("N-c", "A0"), ("L-a-eval", "A0"), ("L-a", "A0"),
                     ("L-a", "L-a-eval"), ("L-b", "A0")]:
        w(f"| {cid} | {ref} | {d(cid, ref=ref)} |")
    w("")
    w("![Synthèse des écarts](synthese_ecarts.png)\n")
    w("![Artefact Nb](comparaison_nb.png)\n")
    w("![Valeurs manquantes par classe](valeurs_manquantes_par_classe.png)\n")
    w("![Signature de lot](comparaison_lots.png)\n")
    w("![Limites de détection](limites_detection.png)\n")
    w("![Rappel par classe](rappel_par_classe.png)\n")

    w("## 5. Discussion\n")
    w(f"**Artefact Nb (H1 {verdict(h1)}).** Écart de macro-F1 sans Nb : {d('N-a')} ; sans les "
      f"colonnes à plus de {MISSING_THRESHOLD:.0f} % de manquants ({', '.join(c.split(' ')[0] for c in meta['high_missing'])}) : "
      f"{d('N-b')}. Avec les indicateurs de valeur manquante : {d('N-c')}. "
      + ("Retirer Nb ne coûte presque rien : son importance apparente reflétait surtout son motif de valeurs "
         "manquantes. " if loss_a < DECISION_THRESHOLD else "Nb porte une information propre. ")
      + (f"Le gain apporté par les indicateurs n'est pas significatif ({fmt_p(tests['N-c']['p_nadeau_bengio'])}), "
         if tests["N-c"]["p_nadeau_bengio"] >= 0.05 else "Le gain apporté par les indicateurs est significatif, ")
      + ("mais le motif de valeurs manquantes n'est pas limité à Nb : "
         + ", ".join(f"{c.split(' ')[0]} (STERILE {r['STERILE']:.0f} %, MINERAI {r['MINERAI']:.0f} %)"
                     for c, r in meta["missing_by_class"].items()
                     if r["STERILE"] - r["MINERAI"] >= 10 and c != "Nb (g/t)")
         + ". Les échantillons MINERAI sont presque toujours analysés complètement, les STERILE beaucoup moins : "
           "c'est une signature du plan d'échantillonnage, que le modèle peut exploiter à travers les colonnes "
           "conservées (la médiane imputée reste reconnaissable). ")
      + f"Rappel POTENTIEL sans Nb : {d('N-a', 'recall_POTENTIEL')} ; rappel MINERAI : {d('N-a', 'recall_MINERAI')}.\n")
    w(f"**Décision.** "
      + (f"La condition {meta['decision']} satisfait la règle (perte < 0,01) : "
         f"{', '.join(meta['excluded_features'])} {'est retiré' if len(meta['excluded_features']) == 1 else 'sont retirés'} "
         "du modèle de production (`EXCLUDED_FEATURES` dans `src/config.py`). Les colonnes restent acceptées en "
         "entrée mais ne sont plus utilisées."
         if meta["decision"] else
         f"Aucune condition ne satisfait la règle : toutes les colonnes sont conservées.")
      + f" Score du modèle de production retenu ({final}) en validation croisée répétée : macro-F1 {m(final)}.\n")
    w(f"**Signature de lot (H2 {verdict(h2)}).** Écart de macro-F1 en excluant les {meta['n_suspicious']} échantillons "
      f"atypiques : {d('L-a', ref='A0')} ; sur les mêmes échantillons de test, le modèle entraîné sans eux "
      f"diffère du modèle A0 de {d('L-a', ref='L-a-eval')}. "
      + ("Cet écart est négligeable : le modèle n'utilise pas ces valeurs comme raccourci ; ces échantillons "
         "sont presque tous STERILE et restent faciles à classer avec les autres variables. "
         if abs(tests["L-a (entraînement)"]["diff_mean"]) < DECISION_THRESHOLD else
         "Cet écart n'est pas négligeable : le modèle tire une partie de son score de ces valeurs. ")
      + 
      f"Écart avec les limites de détection harmonisées (L-b) : {d('L-b')}. "
      + "Ce traitement est sévère : "
      + ", ".join(f"{e.split(' ')[0]} ({v} valeurs)" for e, v in sorted(meta["values_changed_Lb"].items(), key=lambda kv: -kv[1])
                  if v > meta["n_samples"] / 2)
      + " sont ramenés à une constante pour plus de la moitié des échantillons, la limite la plus haute dépassant "
        "la plupart des mesures. "
      + ("Même ainsi, la différence de limites entre campagnes n'est pas un raccourci important."
         if abs(lb) < DECISION_THRESHOLD else
         "les différences de limites entre campagnes portent une part du signal appris, ce qui mérite d'être vérifié.")
      + "\n")
    w("**Limites.**\n")
    w("- Pas de validation groupée par sondage (aucun identifiant dans le fichier) : niveaux absolus probablement "
      "optimistes ; les comparaisons appariées le sont moins.")
    w("- L-b ne traite que les éléments ayant des limites explicites ; Ag, As et Sb n'en ont pas.")
    w("- Les échantillons atypiques sont définis par trois règles simples ; d'autres effets de lot (unités, "
      "méthodes d'attaque) peuvent exister sans être visibles ainsi.")
    w("- PF (perte au feu) est une mesure physique utile (volatils, carbonates, sulfures) ; elle est retirée par "
      "application de la règle des 30 %, non parce qu'elle serait un artefact. Sa perte coûte peu ici, mais elle "
      "pourra être réintroduite si elle est mesurée systématiquement.")
    w("- Les colonnes conservées S, W et Ge ont elles aussi des valeurs manquantes plus fréquentes chez les STERILE : "
      "l'artefact de valeurs manquantes est réduit, pas éliminé.")
    w("- Hyperparamètres fixes, non réoptimisés par condition ; règle de décision fondée sur la moyenne des écarts, "
      "les IC sont donnés pour juger de l'incertitude.\n")

    w("## 6. Conclusion et suites\n")
    w(f"Modèle de production retenu : condition {final}"
      + (f", sans {', '.join(c.split(' ')[0] for c in meta['excluded_features'])}" if meta["excluded_features"] else "")
      + f", macro-F1 en validation croisée répétée {m(final)}. Suites :")
    w("1. Obtenir un identifiant de sondage ou de campagne pour une validation groupée et pour tester directement l'effet de lot.")
    w("2. Demander au laboratoire les limites de détection de Ag, As et Sb et l'origine des valeurs nulles.")
    w("3. Réévaluer Nb et PF si une campagne complète est analysée pour ces éléments.")
    w("4. Tester une imputation qui ne révèle pas l'absence de mesure ("
      "imputation multiple ou par régression sur les autres éléments) pour S, W et Ge.")
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
