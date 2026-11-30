import argparse, glob, os, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve
from src.eval.metrics import ece

SUMMARY = "results/summary_ref_cnn3d.csv"

NAME = {
    "late_oct3d+rnflt+tab": "Late fusion: OCT + RNFLT + Tab",
    "late_oct3d+tab":       "Late fusion: OCT + Tab",
    "late_oct3d+rnflt":     "Late fusion: OCT + RNFLT",
    "late_rnflt+tab":       "Late fusion: RNFLT + Tab",
    "gmu_rnflt+tab_pd15":   "GMU + modality dropout: RNFLT + Tab",
    "gmu_rnflt+tab":        "GMU: RNFLT + Tab",
    "concat_rnflt+tab":     "Concat: RNFLT + Tab",
    "cnn3d":                "Single: 3D OCT CNN",
    "single_tab":           "Single: Tab MLP",
    "single_rnflt":         "Single: RNFLT CNN",
    "logreg_all12":         "LogReg (12 features)",
    "logreg_no_age":        "LogReg (no age)",
}
FAMILY = {"late": "Late fusion", "gmu": "Learned fusion", "concat": "Learned fusion",
          "cnn3d": "Single modality", "single": "Single modality", "logreg": "Baseline"}
FAM_COLOR = {"Late fusion": "#2a78d6", "Learned fusion": "#eb6834",
             "Single modality": "#1baf7a", "Baseline": "#8a8984"}
RACE_COLOR = {"asian": "#2a78d6", "black": "#eb6834", "white": "#1baf7a"}
LABEL_COLOR = {0: "#2a78d6", 1: "#eb6834"}
INK, MUTED, GRID = "#3d3c39", "#8a8984", "#e6e5e0"

STYLE = {
    "report": dict(font=8, w=5.5, max_w=5.5, dpi=300, ext=("pdf", "png"), ms=5, lw=1.4),
    "slides": dict(font=14, w=12.8, max_w=None, dpi=200, ext=("png",), ms=8, lw=2.2),
}


def family(model):
    return FAMILY[model.split("_")[0]]


def setup(style):
    s = STYLE[style]
    plt.rcParams.update({
        "font.size": s["font"], "axes.titlesize": s["font"] * 1.1, "axes.labelsize": s["font"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    })
    return s


def fit_width(fig, max_w):
    target = max_w - 2 * float(plt.rcParams["savefig.pad_inches"])
    w, h = fig.get_size_inches()
    fig.set_size_inches(min(w, target), h)
    fig.tight_layout()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    titles = [getattr(fig, "_suptitle", None)]
    titles += [t for ax in fig.axes for t in (ax.title, getattr(ax, "_left_title", None))]
    wrapped = False
    for t in titles:
        txt = t.get_text() if t is not None else ""
        if t is None or not txt or "\n" in txt:
            continue
        if t.get_window_extent(r).x1 / fig.dpi > target:
            t.set_text(textwrap.fill(txt, width=len(txt) // 2 + 8))
            wrapped = True
    if wrapped:
        fig.tight_layout()


def save(fig, out, name, s):
    if s.get("max_w"):
        fit_width(fig, s["max_w"])
    for ext in s["ext"]:
        meta = {"CreationDate": None} if ext == "pdf" else None
        fig.savefig(f"{out}/{name}.{ext}", dpi=s["dpi"], metadata=meta)
    plt.close(fig)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy(dtype=float)
    ry = pd.Series(y).rank().to_numpy(dtype=float)
    return float(np.corrcoef(rx, ry)[0, 1])


def ensemble(model, split="test"):
    files = sorted(glob.glob(f"results/preds/{model}_seed*_{split}.csv"))
    assert files, f"no {split} predictions for {model}"
    d = pd.concat(pd.read_csv(f) for f in files)
    agg: dict[str, tuple[str, str]] = dict(prob=("prob", "mean"), prob_std=("prob", "std"),
               label=("label", "first"), race=("race", "first"))
    if "md" in d:
        agg["md"] = ("md", "first")
    return d.groupby("filename").agg(**agg).reset_index()


def val_threshold(model):
    v = ensemble(model, "val")
    fpr, tpr, thr = roc_curve(v.label, v.prob)
    return float(thr[np.argmax(tpr - fpr)])


# 1. AUROC with 95% CI, every model
def fig_auroc_ci(t, s, out, style):
    t = t.sort_values("ens_test_auc")
    pos = np.arange(len(t), dtype=float)
    h = 0.32 * len(t) + 0.8 if style == "report" else 6.8
    fig, ax = plt.subplots(figsize=(s["w"], h))
    for p, (_, r) in zip(pos, t.iterrows()):
        c = FAM_COLOR[family(r.model)]
        ax.plot([r.ci_lo, r.ci_hi], [p, p], color=c, lw=s["lw"], solid_capstyle="round")
        ax.plot(r.ens_test_auc, p, "o", color=c, ms=s["ms"], mec="white", mew=1)
        ax.text(r.ci_hi + 0.004, p, f"{r.ens_test_auc:.3f}", va="center", color=INK,
                fontsize=s["font"] * 0.9)
    best = t.iloc[-1]
    ax.axvline(best.ci_lo, color=MUTED, lw=0.8, ls="--")
    ax.set_yticks(pos, [NAME[m] for m in t.model])
    ax.set(xlabel="Test AUROC, seed ensemble (95% bootstrap CI)", xlim=(0.75, 0.92))
    ax.grid(axis="y", visible=False)
    for fam, c in FAM_COLOR.items():
        ax.plot([], [], "o-", color=c, ms=s["ms"], lw=s["lw"], label=fam)
    ax.legend(loc="upper left", fontsize=s["font"] * 0.9)
    ax.set_title("AUROC by model (dashed: lower CI of best model)", loc="left")
    save(fig, out, "auroc_ci", s)


# 2. AUROC by race
def fig_auroc_race(t, s, out, style, n_by_race):
    t = t.sort_values("ens_test_auc")
    pos = np.arange(len(t)) * 1.0
    h = 0.42 * len(t) + 0.8 if style == "report" else 6.8
    fig, ax = plt.subplots(figsize=(s["w"], h))
    off = {"asian": 0.25, "black": 0.0, "white": -0.25}
    for race, c in RACE_COLOR.items():
        y = pos + off[race]
        a, lo, hi = t[f"auc_{race}"], t[f"{race}_lo"], t[f"{race}_hi"]
        ax.hlines(y, lo, hi, color=c, lw=s["lw"] * 0.8)
        ax.plot(a, y, "o", color=c, ms=s["ms"] * 0.9, mec="white", mew=0.8,
                label=f"{race.capitalize()} (n={n_by_race[race]})")
    ax.set_yticks(pos, [NAME[m] for m in t.model])
    ax.set(xlabel="Test AUROC within group (95% CI)", xlim=(0.7, 0.95))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=s["font"] * 0.9,
              borderaxespad=0.2, handletextpad=0.1, columnspacing=0.6)
    ax.set_title("AUROC by race: Black patients lowest for every model", loc="left",
                 pad=s["font"] * 2.6)
    save(fig, out, "auroc_by_race", s)


# 3. Gate vs measured reliance, by label
GMU = [("gmu_rnflt+tab", "GMU"), ("gmu_rnflt+tab_pd15", "GMU + modality dropout")]


def fig_gate_reliance(s, out, style):
    fig, axes = plt.subplots(len(GMU), 2, sharex=True, sharey=True,
                             figsize=(s["w"] * (0.85 if style == "report" else 0.75),
                                      s["w"] * (0.8 if style == "report" else 0.6)))
    for i, (model, title) in enumerate(GMU):
        d = pd.read_csv(f"results/ablate_{model}_test.csv")
        avg = d.groupby("filename").agg(gate=("gate_rnflt", "mean"), share=("share_rnflt", "mean"),
                                        label=("label", "first")).reset_index()
        for j, lab in enumerate([0, 1]):
            ax = axes[i, j]
            a = avg[avg.label == lab]
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
            ax.scatter(a.gate, a.share, s=s["ms"] * 1.6, color=LABEL_COLOR[lab], alpha=0.35, lw=0)
            rhos = np.array([spearman(np.asarray(g["gate_rnflt"], dtype=float),
                                      np.asarray(g["share_rnflt"], dtype=float))
                             for _, g in d[d.label == lab].groupby("seed")])
            ax.text(0.97, 0.03,
                    f"rho = {np.mean(rhos):+.2f} ± {np.std(rhos):.2f}\n"
                    f"mean gate {a.gate.mean():.2f}, reliance {a.share.mean():.2f}",
                    transform=ax.transAxes, va="bottom", ha="right", fontsize=s["font"] * 0.85,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
            if i == 0:
                ax.set_title(f"{'Healthy' if lab == 0 else 'Glaucoma'} (label {lab}, n={len(a)})")
            if j == 0:
                ax.set_ylabel(f"{title}\nmeasured RNFLT reliance")
            if i == len(GMU) - 1:
                ax.set_xlabel("Gate weight on RNFLT")
            ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    fig.suptitle("Gate vs measured reliance (share of logit change when RNFLT is ablated)",
                 x=0.02, ha="left", fontsize=s["font"] * 1.1)
    fig.tight_layout()
    save(fig, out, "gate_vs_reliance", s)


# 4. Calibration
CALIB = ["late_oct3d+rnflt+tab", "late_rnflt+tab", "gmu_rnflt+tab_pd15",
         "concat_rnflt+tab", "single_tab", "logreg_all12"]


def fig_calibration(s, out, style):
    ncol = 3
    fig, axes = plt.subplots(2, ncol, sharex=True, sharey=True,
                             figsize=(s["w"], s["w"] * (0.68 if style == "report" else 0.5)))
    for ax, model in zip(axes.flat, CALIB):
        e = ensemble(model)
        y, p = e.label.to_numpy(), e.prob.to_numpy()
        frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
        n_bin = len(y) / 10
        err = 1.96 * np.sqrt(frac * (1 - frac) / n_bin)
        c = FAM_COLOR[family(model)]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
        ax.errorbar(mean_p, frac, yerr=err, color=c, lw=s["lw"], marker="o", ms=s["ms"] * 0.8,
                    mec="white", mew=0.8, capsize=0, elinewidth=s["lw"] * 0.5)
        ax.set_title(NAME[model].replace(": ", ":\n", 1) if style == "report" else NAME[model],
                     fontsize=s["font"] * 0.95, loc="left")
        ax.text(0.97, 0.04, f"ECE {ece(y, p):.3f}", transform=ax.transAxes, ha="right",
                fontsize=s["font"] * 0.9)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    for ax in axes[-1]:
        ax.set_xlabel("Predicted probability")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed glaucoma rate")
    fig.suptitle("Calibration on test (seed ensemble, 10 equal-count bins, 95% binomial CI)",
                 x=0.02, ha="left", fontsize=s["font"] * 1.1)
    fig.tight_layout()
    save(fig, out, "calibration", s)


# 5. ROC curves of the headline models
ROC = ["late_oct3d+rnflt+tab", "gmu_rnflt+tab_pd15", "cnn3d", "single_tab", "logreg_all12"]


def fig_roc(t, s, out, style):
    side = s["w"] * (0.6 if style == "report" else 0.45)
    fig, ax = plt.subplots(figsize=(side * 1.15, side))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
    auc = t.set_index("model").ens_test_auc
    seen = set()
    for model in ROC:
        e = ensemble(model)
        fpr, tpr, _ = roc_curve(e.label, e.prob)
        fam = family(model)
        ls = "-" if fam not in seen else ":"
        seen.add(fam)
        ax.plot(fpr, tpr, color=FAM_COLOR[fam], lw=s["lw"], ls=ls,
                label=f"{NAME[model]} ({auc[model]:.3f})")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(title="Model (AUROC)", loc="lower right", fontsize=s["font"] * 0.8,
              title_fontsize=s["font"] * 0.85)
    ax.set_title("ROC curves (test, seed ensemble)", loc="left")
    save(fig, out, "roc", s)


# 6. Fairness of the best model: error types and matched-severity AUROC by race
BEST = "late_oct3d+rnflt+tab"
RACES = ["asian", "black", "white"]
SEVERITY = ["mild", "moderate", "severe"]


def fig_fairness(s, out, style):
    e = ensemble(BEST)
    t = val_threshold(BEST)
    e["pred"] = (e.prob >= t).astype(int)
    e["severity"] = pd.cut(e.md, [-np.inf, -12, -6, np.inf], labels=["severe", "moderate", "mild"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(s["w"], s["w"] * (0.5 if style == "report" else 0.38)))
    w = 0.26
    for k, race in enumerate(RACES):
        x = e[e.race == race]
        pos, neg = x[x.label == 1], x[x.label == 0]
        rates = [(pos.pred.mean(), len(pos)), (neg.pred.mean(), len(neg))]   # TPR, FPR
        for j, (r, n) in enumerate(rates):
            err = 1.96 * np.sqrt(r * (1 - r) / n)
            a1.bar(j + (k - 1) * w, r, w * 0.92, yerr=err, color=RACE_COLOR[race],
                   error_kw=dict(ecolor=INK, lw=s["lw"] * 0.5), label=race.capitalize() if j == 0 else None)
            a1.text(j + (k - 1) * w, r + err + 0.015, f"{r:.2f}", ha="center", fontsize=s["font"] * 0.8)
        h = x[x.label == 0]
        for j, sev in enumerate(SEVERITY):
            p = x[(x.label == 1) & (x.severity == sev)]
            y = pd.concat([h, p])
            auc = roc_auc_score(y.label, y.prob)
            xj = j + (k - 1) * 0.3
            a2.plot(xj, auc, "o", color=RACE_COLOR[race], ms=s["ms"], mec="white", mew=0.8)
            a2.text(xj, auc - 0.012, f"{auc:.2f}", ha="center", va="top", fontsize=s["font"] * 0.7)
    a1.set_xticks([0, 1], ["Glaucoma\ncaught (TPR)", "Healthy eyes\nflagged (FPR)"])
    a1.set(ylim=(0, 1), ylabel="Rate at val threshold")
    a1.grid(axis="x", visible=False)
    a1.legend(loc="upper right", fontsize=s["font"] * 0.9)
    a1.set_title(f"Error rates (val threshold {t:.2f})", loc="left")
    a2.set_xticks(range(3), [f"{v}\n{r}" for v, r in zip(["Mild", "Moderate", "Severe"],
                                                        ["> -6", "-6 to -12", "< -12"])])
    a2.set(ylim=(0.68, 1.0), xlim=(-0.5, 2.5), xlabel="Glaucoma severity (MD, dB)",
           ylabel="AUROC vs all healthy")
    a2.grid(axis="x", visible=False)
    a2.set_title("Matched severity: gap is in early disease", loc="left")
    fig.suptitle(f"Fairness of the best model ({NAME[BEST]}, test, 300 per race)",
                 x=0.02, ha="left", fontsize=s["font"] * 1.1)
    fig.tight_layout()
    save(fig, out, "fairness", s)


# 7. Risk-coverage: abstaining on the most uncertain patients
PARTS = ["cnn3d", "single_rnflt", "single_tab"]
SIGNAL_STYLE = {
    "entropy":     ("Entropy",                 "#6250d6", "-"),
    "margin":      ("Distance from threshold", "#e87ba4", "-"),
    "seed_sd":     ("Seed disagreement",       "#eda100", "--"),
    "modality_sd": ("Modality disagreement",   "#008300", "--"),
}


def fig_risk_coverage(s, out, style):
    t = val_threshold(BEST)
    e = ensemble(BEST)
    p = e.prob.clip(1e-6, 1 - 1e-6)
    e["entropy"] = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    e["margin"] = -(e.prob - t).abs()
    e["seed_sd"] = e.prob_std
    parts = pd.concat([ensemble(m).set_index("filename").prob.rename(m) for m in PARTS], axis=1)
    e["modality_sd"] = e.filename.map(parts.std(axis=1))
    e["wrong"] = ((e.prob >= t).astype(int) != e.label).astype(int)
    cov = np.linspace(0.3, 1, 71)

    def curve(x, sig):
        x = x.sort_values(sig)
        return [x.iloc[: max(1, int(round(c * len(x))))].wrong.mean() for c in cov]

    fig, (a1, a2) = plt.subplots(1, 2, sharey=True,
                                 figsize=(s["w"], s["w"] * (0.55 if style == "report" else 0.4)))
    for sig, (name, c, ls) in SIGNAL_STYLE.items():
        a1.plot(cov, curve(e, sig), color=c, ls=ls, lw=s["lw"], label=name)
    for race in RACES:
        x = e[e.race == race]
        a2.plot(cov, curve(x, "entropy"), color=RACE_COLOR[race], lw=s["lw"],
                label=f"{race.capitalize()} ({x.wrong.sum()} errors)")
    for ax in (a1, a2):
        ax.set_xlim(1.0, 0.3)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.legend(loc="upper right", fontsize=s["font"] * (0.75 if ax is a1 else 0.85),
                  handlelength=2.2)
    fig.supxlabel("Coverage: share of patients the model decides   "
                  "(← decides all  ·  defers more to a clinician →)",
                  fontsize=s["font"])
    a1.set_ylabel("Error rate on decided patients")
    a1.set_title("All patients, by uncertainty signal", loc="left")
    a2.set_title("By race, abstaining by entropy", loc="left")
    fig.suptitle(f"Risk-coverage on test ({NAME[BEST]})", x=0.02, ha="left", fontsize=s["font"] * 1.1)
    fig.tight_layout()
    save(fig, out, "risk_coverage", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="both", choices=["report", "slides", "both"])
    a = ap.parse_args()
    t = pd.read_csv(SUMMARY)
    missing = set(NAME) - set(t.model)
    assert not missing, f"models missing from {SUMMARY}: {missing}"
    n_by_race = ensemble("late_oct3d+rnflt+tab").race.value_counts().to_dict()
    for style in (["report", "slides"] if a.style == "both" else [a.style]):
        out = f"results/figs/{style}"
        os.makedirs(out, exist_ok=True)
        s = setup(style)
        fig_auroc_ci(t, s, out, style)
        fig_auroc_race(t, s, out, style, n_by_race)
        fig_gate_reliance(s, out, style)
        fig_calibration(s, out, style)
        fig_roc(t, s, out, style)
        fig_fairness(s, out, style)
        fig_risk_coverage(s, out, style)
        print("saved to", out)


if __name__ == "__main__":
    main()
