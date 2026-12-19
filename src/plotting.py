"""Outils de tracé communs : couleurs fixes, valeurs écrites sur chaque figure.

Règles appliquées partout :
- même couleur par classe (STERILE gris, POTENTIEL orange, MINERAI rouge)
- chaque figure affiche ses valeurs (barres, cellules, médianes, effectifs)
- PNG 200 dpi, lisible en largeur A4, matplotlib uniquement
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CLASSES  # noqa: E402

CLASS_COLORS = {"STERILE": "#8C8C8C", "POTENTIEL": "#F28E2B", "MINERAI": "#D62728"}
DPI = 200
A4_WIDTH = 8.3  # pouces


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def unit_label(col: str, log: bool = False) -> str:
    """'Ag (g/t)' -> 'Ag (g/t, échelle log)'."""
    if log and col.endswith(")"):
        return col[:-1] + ", échelle log)"
    return col + (" (échelle log)" if log else "")


def class_tick(cls: str, n: int) -> str:
    return f"{cls}\n(n={n})"


def fmt_num(v: float) -> str:
    """Nombre lisible sans notation scientifique : 3580 -> '3 580', 7.4 -> '7.4', 0.012 -> '0.012'."""
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}".replace(",", " ")
    if a >= 10:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.1f}"
    return f"{v:.2g}"


# ---------------------------------------------------------------------------
# Barres
# ---------------------------------------------------------------------------
def barh_values(ax, labels, values, errors=None, color="#4C72B0", fmt="{:.3f}", err_fmt="{:.3f}"):
    """Barres horizontales avec la valeur (± erreur) écrite au bout de chaque barre."""
    values = np.asarray(values, dtype=float)
    errors = None if errors is None else np.asarray(errors, dtype=float)
    y = np.arange(len(values))
    ax.barh(y, values, xerr=errors, color=color, capsize=2, error_kw={"lw": 0.8})
    ax.set_yticks(y, labels)
    span = np.nanmax(np.abs(values) + (errors if errors is not None else 0)) or 1.0
    for i, v in enumerate(values):
        end = v + (errors[i] if errors is not None else 0) * np.sign(v or 1)
        txt = fmt.format(v) + (f" ± {err_fmt.format(errors[i])}" if errors is not None else "")
        ax.text(end + 0.01 * span * np.sign(v or 1), i, txt, va="center",
                ha="left" if v >= 0 else "right", fontsize=7)
    lo = min(0, np.nanmin(values - (errors if errors is not None else 0)))
    hi = max(0, np.nanmax(values + (errors if errors is not None else 0)))
    pad = 0.35 * (hi - lo or 1)
    ax.set_xlim(lo - (pad if lo < 0 else 0), hi + pad)
    ax.axvline(0, color="black", lw=0.6)


def bar_values(ax, x, values, width=0.8, color=None, fmt="{:.2f}", label=None, fontsize=7, rotation=0):
    """Barres verticales avec la valeur écrite au-dessus de chaque barre."""
    bars = ax.bar(x, values, width=width, color=color, label=label)
    for b, v in zip(bars, values):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=fontsize, rotation=rotation)
    return bars


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------
def confusion_plot(ax, cm, labels, title="", fmt_count="{:.0f}"):
    """Matrice de confusion : effectif et % de la ligne (classe réelle) dans chaque case."""
    cm = np.asarray(cm, dtype=float)
    row_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1e-12) * 100
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if row_pct[i, j] > 55 else "black"
            ax.text(j, i, f"{fmt_count.format(cm[i, j])}\n{row_pct[i, j]:.1f} %",
                    ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), [class_tick(c, int(round(cm[i].sum()))) for i, c in enumerate(labels)])
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title)
    ax.spines[:].set_visible(False)


def heatmap(ax, matrix: pd.DataFrame, min_abs: float = 0.0, fontsize=6, cbar_label="ρ de Spearman"):
    """Carte de corrélation, coefficient écrit dans chaque case (|ρ| >= min_abs)."""
    m = matrix.to_numpy(dtype=float)
    im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    n = len(matrix)
    for i in range(n):
        for j in range(n):
            v = m[i, j]
            if np.isfinite(v) and abs(v) >= min_abs:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=fontsize,
                        color="white" if abs(v) > 0.6 else "black")
    ax.set_xticks(range(n), matrix.columns, rotation=90)
    ax.set_yticks(range(n), matrix.index)
    ax.spines[:].set_visible(False)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(cbar_label)
    return im


# ---------------------------------------------------------------------------
# Boîtes à moustaches par classe
# ---------------------------------------------------------------------------
def class_boxplot(ax, values: pd.Series, classes: pd.Series, col: str, log=True, fmt=None):
    """Boîte par classe, médiane écrite sur chaque boîte, n par classe sur l'axe."""
    data, ticks = [], []
    for cls in CLASSES:
        v = values[classes == cls].dropna()
        if log:
            v = v[v > 0]
        data.append(v.to_numpy())
        ticks.append(class_tick(cls, len(v)))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                    flierprops={"marker": ".", "markersize": 2, "alpha": 0.4},
                    medianprops={"color": "black", "lw": 1.2})
    for patch, cls in zip(bp["boxes"], CLASSES):
        patch.set_facecolor(CLASS_COLORS[cls])
        patch.set_alpha(0.8)
    if log:
        ax.set_yscale("log")
    for i, d in enumerate(data, start=1):
        if len(d):
            med = float(np.median(d))
            ax.text(i + 0.33, med, fmt.format(med) if fmt else fmt_num(med), va="center", ha="left", fontsize=7,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
    ax.set_xticks(range(1, len(CLASSES) + 1), ticks)
    ax.set_ylabel(unit_label(col, log))
    ax.set_title(col.split(" ")[0])
