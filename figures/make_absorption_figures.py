"""Generate the three shipped figures for the feature-absorption materials.

  absorption_mechanism.{pdf,png}   schematic: why sparsity pays a child
                                   latent to swallow the parent direction
  absorption_toy_results.{pdf,png} measured: per-child parent recall
                                   (vanilla vs Matryoshka) and the
                                   L0/MSE frontier that cannot tell them
                                   apart; recomputed live from the
                                   canonical seed via absorb.py (~1 min)
  encdec_cosine_hist.{pdf,png}     measured: encoder-vs-decoder cosines
                                   of the real Gemma Scope 2 SAE, from
                                   ../precomputed/stage_ab_stats.json
                                   (offline-reproducible)

Conventions: Agg backend, Type 42 fonts
(documents that include these PDFs inherit their fonts, and Type 3 is
what NeurIPS PDFs get flagged for), a colourblind-safe palette with a
redundant non-colour channel, grayscale-legible.

Run: python3 make_absorption_figures.py       Code licence: Apache 2.0.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import absorb as ab  # noqa: E402

BLUE, ORANGE, GREEN, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID, BASE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"


def style_axis(ax):
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {name}.png/.pdf")


# ---- 1. mechanism schematic ---------------------------------------

def arrow(ax, vec, color, label, dxy=(0.03, 0.03), ls="solid"):
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2,
                                linestyle=ls, shrinkA=0, shrinkB=0))
    ax.text(vec[0] + dxy[0], vec[1] + dxy[1], label, color=color,
            fontsize=9, fontweight="bold")


def fig_mechanism():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=300)
    fig.suptitle("Why sparsity buys absorption: one activation is cheaper "
                 "than two", fontsize=10.5, color=INK)
    vp, vc = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    merged = (vp + vc) / np.linalg.norm(vp + vc)

    a1.set_title("the true features (child implies parent)",
                 fontsize=9.5, color=INK)
    arrow(a1, vp, BLUE, r"$v_P$  parent")
    arrow(a1, vc, GREEN, r"$v_C$  child")
    a1.text(0.62, 0.68, r"child sample $= v_P + v_C$" + "\n"
            r"two latents $\Rightarrow$ $\ell_1$ cost $= 2$",
            fontsize=8, color=MUTED)

    a2.set_title("what the $\\ell_1$-trained dictionary learns",
                 fontsize=9.5, color=INK)
    arrow(a2, merged, ORANGE,
          "child latent\n" + r"$\frac{v_C + v_P}{\Vert v_C+v_P \Vert}$",
          dxy=(0.03, -0.05))
    arrow(a2, vp, BLUE, "", ls=(0, (4, 2)))
    a2.text(0.58, 0.07, 'parent latent: "$P$ except children"',
            fontsize=9, color=BLUE, fontweight="bold", ha="center")
    a2.text(0.03, 1.10, r"one latent at act $\sqrt{2} \Rightarrow$ "
            r"$\ell_1$ cost $= \sqrt{2}$" + "\nthe penalty PAYS for the merge",
            fontsize=8, color=MUTED, va="top")

    for ax in (a1, a2):
        ax.set_xlim(-0.12, 1.25)
        ax.set_ylim(-0.12, 1.25)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#fcfcfb")
        for s in ax.spines.values():
            s.set_color(BASE)
    save(fig, "absorption_mechanism")


# ---- 2. measured toy results --------------------------------------

def fig_toy():
    print("training the canonical toy models (~1 min) ...")
    V, A_tr, X_tr, A_te, X_te = ab.toy_data()
    van = ab.train_sae(X_tr, ab.TOY["m_sae"], ab.TOY["lam"], ab.RNG_SEED,
                       epochs=ab.TOY["epochs"])
    mat = ab.train_sae(X_tr, ab.TOY["m_sae"], ab.TOY["lam"], ab.RNG_SEED,
                       epochs=ab.TOY["epochs"], matryoshka=True)
    rv = ab.absorption_report(van, X_te, A_te, V)
    rm = ab.absorption_report(mat, X_te, A_te, V)
    sweep = []
    for lam_i in (0.03, 0.06, 0.12, 0.24):
        m_i = ab.train_sae(X_tr, ab.TOY["m_sae"], lam_i, ab.RNG_SEED,
                           epochs=12)
        sweep.append((lam_i, *ab.l0_mse(m_i, X_te)))
    pts = {"vanilla": ab.l0_mse(van, X_te), "matryoshka": ab.l0_mse(mat, X_te)}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4), dpi=300)
    x = np.arange(4)
    a1.bar(x - 0.19, rv["recall_child"], width=0.38, color=BLUE,
           label="vanilla ReLU+$\\ell_1$")
    a1.bar(x + 0.19, rm["recall_child"], width=0.38, color=ORANGE,
           hatch="//", edgecolor="white", label="Matryoshka")
    a1.axhline(rv["recall_alone"], color=INK, lw=1.2, ls=(0, (5, 2)))
    a1.text(-0.55, rv["recall_alone"] + 0.025,
            f"parent-alone recall ({rv['recall_alone']:.2f})",
            fontsize=7.5, color=INK, ha="left")
    a1.set_xticks(x, [f"child {c + 1}" for c in range(4)])
    a1.set_ylim(0, 1.12)
    a1.set_ylabel("parent-latent recall on child samples", fontsize=9)
    a1.set_title("absorption: the parent latent goes silent per child",
                 fontsize=9.5, color=INK)
    a1.legend(frameon=False, fontsize=8, loc="upper left")

    l0s, mses = [s[1] for s in sweep], [s[2] for s in sweep]
    a2.plot(l0s, mses, "o-", color=BASE, lw=1.4, ms=4,
            label="vanilla, $\\lambda$ sweep")
    a2.plot(*pts["vanilla"], "s", color=BLUE, ms=9, label="vanilla (24 ep)")
    a2.plot(*pts["matryoshka"], "D", color=ORANGE, ms=9,
            label="Matryoshka (24 ep)")
    a2.set_xlabel("$L_0$ (mean active latents)", fontsize=9)
    a2.set_ylabel("reconstruction MSE", fontsize=9)
    a2.set_title("the frontier does not separate them (this sweep)",
                 fontsize=9.5, color=INK)
    a2.legend(frameon=False, fontsize=8)

    for ax in (a1, a2):
        style_axis(ax)
    fig.tight_layout()
    fig.text(0.5, -0.04, "Measured on the canonical toy run (seed 20260904); "
             "regenerate with this script", fontsize=8, color=MUTED,
             ha="center")
    save(fig, "absorption_toy_results")


# ---- 3. real-SAE encoder/decoder cosines ---------------------------

def fig_encdec():
    stats = json.loads(
        (HERE.parent / "precomputed" / "stage_ab_stats.json").read_text())
    counts = np.array(stats["enc_dec_hist_counts"])
    edges = np.array(stats["enc_dec_hist_edges"])
    med = stats["enc_dec_cos_median"]
    cmax = stats.get("enc_dec_cos_max", 0.84)

    fig, ax = plt.subplots(figsize=(6.8, 3.2), dpi=300)
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge",
           color=BLUE, alpha=0.9)
    ax.axvline(med, color=ORANGE, lw=1.8, ls=(0, (5, 2)),
               label=f"median = {med:.2f}")
    ax.axvline(cmax, color=INK, lw=1.0, ls=(0, (1, 1)))
    ax.text(cmax - 0.01, counts.max() * 0.93,
            f"max = {cmax:.2f}: no latent has the two\nvectors near-parallel",
            fontsize=8, color=INK, ha="right")
    ax.set_xlabel("cos(encoder row, decoder row), per latent", fontsize=9)
    ax.set_ylabel("latents", fontsize=9)
    ax.set_title("Gemma Scope 2, gemma-3-270m-it layer 9 (16k, l0 medium): "
                 "the detector is not the concept direction",
                 fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8)
    style_axis(ax)
    fig.tight_layout()
    fig.text(0.99, -0.05, f"data: Gemma Scope 2 (Google DeepMind), "
             f"CC BY 4.0; via precomputed/stage_ab_stats.json, "
             f"retrieved {stats['retrieved']}",
             fontsize=6.5, color=MUTED, ha="right")
    save(fig, "encdec_cosine_hist")


if __name__ == "__main__":
    fig_mechanism()
    fig_toy()
    fig_encdec()
