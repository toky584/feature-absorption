"""Builder for the feature-absorption notebook pairs.

Emits FOUR notebooks from one source of truth:

  absorption_toy_{student,solutions}.ipynb        CPU; the 16-dim toy
  absorption_gemmascope_{student,solutions}.ipynb T4; Gemma Scope 2

Three invariants:

1. The teaching module (absorb.py) is EMBEDDED at build time, so the
   notebooks are self-contained on Colab with no pip installs.
2. Every deterministic number quoted in the prose is computed here, by
   calling the module or reading the shipped precomputed/*.json files,
   never typed by hand.
3. Every training-derived number quoted for the toy is computed by
   EXECUTING THE NOTEBOOK'S OWN CELL SOURCES in order with the shipped
   seed, so the prose cannot drift from what a learner will see. The
   Gemma notebook's model-dependent numbers come exclusively from
   precomputed/gated_runs.json, which is written by actually running the
   solutions notebook on a Colab T4; while that file says "unmeasured",
   the prose says "(to be measured)": numbers are measured or absent,
   never invented.

Run:  python3 build_feature_absorption.py     (~1 min: it trains
the toy SAEs twice: once inside the stream execution, once implicitly
when you later run the notebook).

Slides: python3 build_feature_absorption.py --slide-data
rebuilds the four notebooks into a temporary folder and checks them
against the shipped ones (byte for byte, except that the embedded copy
of absorb.py must match it as code); any drift stops it before anything
is written. It then writes slides/slide-data.tex, the only source of the
numbers the slide deck prints, with the sha256 of every input, which the
deck's build script checks, so the slides can never quote a stale number.

Code licence: Apache 2.0.
"""

import contextlib
import hashlib
import io
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import absorb as ab  # noqa: E402
from nb_build import (REMOVE, build_pair, code, facilitator_code,  # noqa: E402
                      facilitator_md, md, solution_code)

BUILD_DATE = "2026-08-21"

AB_SRC = (HERE / "absorb.py").read_text(encoding="utf-8")
assert "'''" not in AB_SRC, "absorb.py may not contain ''' (it is embedded)"

STATS = json.loads((HERE / "precomputed" / "stage_ab_stats.json").read_text())
NPREFS = json.loads((HERE / "precomputed" / "neuronpedia_refs.json").read_text())
GATED = json.loads((HERE / "precomputed" / "gated_runs.json").read_text())
MEASURED = GATED.get("status") == "measured"
if MEASURED:
    assert "EDIT ME" not in json.dumps(GATED), \
        "gated_runs.json still contains 'EDIT ME' placeholder notes; " \
        "fill in the harvest notes before rebuilding"


def _feat(i):
    return NPREFS["features"][str(i)]


# ----------------------------------------------------------------
# Pass 1: deterministic tokens (module analytics + shipped stats)
# ----------------------------------------------------------------

TBM = "*(to be measured in the T4 session; this build shipped before it)*"

TOKENS = {
    "@BUILDDATE@": BUILD_DATE,
    "@MEANCOS16@": f"{ab.mean_abs_cos(16):.3f}",
    "@SOFTA@": f"{ab.soft_threshold(1.0, ab.TOY['lam']):.2f}",
    "@LAM@": f"{ab.TOY['lam']}",
    "@COSMED@": f"{STATS['enc_dec_cos_median']:.3f}",
    "@COSP5@": f"{STATS['enc_dec_cos_p5']:.2f}",
    "@COSP95@": f"{STATS['enc_dec_cos_p95']:.2f}",
    "@COSMAX@": f"{STATS['enc_dec_cos_max']:.2f}",
    "@FRAC05@": f"{STATS['enc_dec_frac_below_05']:.0%}",
    "@DEAD0@": f"{STATS['dead_frac_exact0']:.2%}",
    "@DEAD6@": f"{STATS['dead_frac_1e6']:.1%}",
    "@MEDFIRE@": f"{STATS['median_firing_rate']:.2e}",
    "@THRMED@": f"{STATS['threshold_median']:.0f}",
    "@NLAT@": f"{STATS['n_latents']:,}",
    "@DIN@": f"{STATS['d_in']}",
    "@F3208FNZ@": f"{_feat(3208)['frac_nonzero']:.2%}",
    "@F3208MAX@": f"{_feat(3208)['max_act']:.0f}",
    "@F8113FNZ@": f"{_feat(8113)['frac_nonzero']:.3%}",
    "@F8484MAX@": f"{_feat(8484)['max_act']:.0f}",
    "@F1510FNZ@": f"{_feat(1510)['frac_nonzero']:.1%}",
    "@NPDATE@": NPREFS["retrieved"],
    "@STATSDATE@": STATS["retrieved"],
}

# What the access-ladder box says about the gated stages, phrased so it
# is true in BOTH build states: never promise shipped numbers that the
# artifact does not carry.
if MEASURED:
    TOKENS["@GLADDER@"] = (
        "Every number stages C-D produce in this build was measured on "
        f"the gated model ({GATED.get('runtime', 'Colab T4')}, "
        f"{GATED.get('date', '?')}) and ships in "
        "`precomputed/gated_runs.json`, so readers without the token can "
        "follow the whole argument.")
else:
    TOKENS["@GLADDER@"] = (
        "Stages A, B and E-via-browser need no account at all. Stages "
        "C-D depend on the gated model; in this build their numbers are "
        "marked *(to be measured)* rather than filled with plausible "
        "values; the cells run, the prose does not pretend to their "
        "results. The solutions notebook's harvest cell writes "
        "`precomputed/gated_runs.json`, after which a rebuild "
        "interpolates the measured numbers.")

if MEASURED:
    TOKENS.update({
        "@GSTATUS@": f"measured on {GATED.get('runtime', 'Colab T4')}, "
                     f"{GATED.get('date', '?')}",
        "@GDELTA@": GATED.get("delta_loss_note", TBM),
        "@GPROBE@": GATED.get("probe_note", TBM),
        "@GSTEER@": GATED.get("steer_note", TBM),
        "@GFALSIF@": GATED.get("falsif_note", TBM),
        "@GWALL@": GATED.get("wallclock_note", TBM),
    })
else:
    TOKENS.update({"@GSTATUS@": "not yet executed against the gated model",
                   "@GDELTA@": TBM, "@GPROBE@": TBM, "@GSTEER@": TBM,
                   "@GFALSIF@": TBM, "@GWALL@": TBM})


# ----------------------------------------------------------------
# Shared cells
# ----------------------------------------------------------------

def embed_cell():
    return code(
        "# absorb.py is embedded so this notebook is self-contained: one\n"
        "# file to open on Colab, nothing to upload. The module is written\n"
        "# to be READ; do open it (it lands next to this notebook).\n"
        "import pathlib, sys\n"
        "ABSORB_SRC = r'''" + AB_SRC + "'''\n"
        "pathlib.Path('absorb.py').write_text(ABSORB_SRC, encoding='utf-8')\n"
        "if '.' not in sys.path:\n"
        "    sys.path.insert(0, '.')\n"
        "import numpy as np\n"
        "import absorb as ab\n"
        "print('absorb ready | numpy', np.__version__, '| seed', ab.RNG_SEED)\n")


PREREAD = r"""**Pre-reading (30 min, required; the lab assumes it).** Two excellent
free interactive explainers, from Google DeepMind's interpretability team
and from Google PAIR, cover what SAEs are and how to browse them, and we
deliberately do not re-teach what they teach:

* the interactive Neuronpedia tour of Gemma Scope
  (`neuronpedia.org/gemma-scope#main`), and
* Google PAIR, *Mapping LLMs with Sparse Autoencoders*
  (`pair.withgoogle.com/explorables/sae/`).

For SAE *training* in depth, ARENA 1.5.4 ("Superposition & SAEs") is the
thorough version of what section 1 here compresses into one screen.

Entry ticket: two questions you should be able to answer from the
pre-reading before starting (both are load-bearing later): *(a) what does
a feature page's top-activation view show you, and what does it not show?
(b) what happens to reconstruction quality as the sparsity penalty
grows?*

This lab spends its time on what none of the pre-reading covers: **a
measured failure mode (absorption), its geometry, the shipping mitigation
and its limits, and the discipline of falsifying your own feature
interpretations.**"""


# ----------------------------------------------------------------
# Pair 1: the toy
# ----------------------------------------------------------------

cells1 = []

cells1.append(md(r"""# A latent that lies: feature absorption in a 16-dimensional toy

**The claim this lab tests:** a sparse-autoencoder latent whose top
activations look perfectly clean can still be an unreliable classifier for
its concept, not because of noise but because the sparsity objective
*rewards* a specific, structured failure called **feature absorption**
(Chanin et al., *A is for Absorption*, NeurIPS 2025 oral).

You will build a world where the true features are known, train a sparse
autoencoder on it, and catch the failure red-handed: the "parent" latent
goes silent exactly where a "child" is present, while its dashboard stays
spotless. Then you will train the mitigation that Gemma Scope 2 ships
(Matryoshka SAEs, Bussmann et al., ICML 2025) and measure how much of the
problem it removes, and how much it does not.

> **Compute:** free Colab **CPU** (or any laptop). About 2-4 minutes of
> training total, no downloads, no accounts, no GPU. Dependencies: numpy,
> torch, matplotlib (all preinstalled on Colab).

**How to work:** every measurement is preceded by a written prediction.
Commit to the prediction before you run the cell; the discipline is the
point, and it is what makes the surprise in section 4 land."""))

cells1.append(md(PREREAD))

cells1.append(embed_cell())

# ---- Section 1: superposition in 90 seconds ----

cells1.append(md(r"""## 1. Superposition in 90 seconds

A model with $d$ residual dimensions and $m > d$ things to represent cannot
give each concept its own orthogonal direction. But it does not need to:
in high dimensions, random directions are *nearly* orthogonal. If features
are **sparse** (few are active at once), the interference from
non-orthogonality is small, and packing $m > d$ features into $d$
dimensions pays. That packing is **superposition**, and its price is that
single neurons become polysemantic (a neuron is a coordinate, not a
concept).

**Predict before you run:** for two independent random directions in
$d = 16$ dimensions, the expected $|\cos\theta|$ is
$\frac{2\,\Gamma(d/2)}{(d-1)\sqrt{\pi}\,\Gamma((d-1)/2)}$. Evaluate it (or
trust the module) and write your number down; then check the measurement."""))

cells1.append(code(
    "# 24 unit directions in 16 dimensions: the world we will work in.\n"
    "rng = np.random.default_rng(ab.RNG_SEED)\n"
    "V = ab.make_directions(ab.TOY['m'], ab.TOY['d'], rng)\n"
    "pair_cos = np.abs((V.T @ V)[np.triu_indices(ab.TOY['m'], k=1)])\n"
    "print(f\"mean |cos| between feature directions: {pair_cos.mean():.3f}\")\n"
    "print(f\"closed form for random directions:     {ab.mean_abs_cos(16):.3f}\")\n"
    "print(f\"worst pair: {pair_cos.max():.3f}   (orthogonal would be 0)\")\n"))

cells1.append(md(r"""Nearly orthogonal, never orthogonal: mean interference
around @MEANCOS16@ per feature pair. When only a handful of features are
active at once, reading any single feature off the residual vector picks up
a few times @MEANCOS16@ of noise: tolerable. This is all the
superposition theory the rest of the lab needs; ARENA 1.5.4 develops it
properly."""))

# ---- Section 2: the hierarchical world ----

cells1.append(md(r"""## 2. A world with a hierarchy

Real concepts nest: *cat* implies *animal*, *Paris* implies *France*,
*short* implies *starts with S*. We now build the smallest world with that
structure: **24 binary features** in 16 dimensions:

* one **parent** $P$, which can fire alone,
* four **children** $C_1..C_4$; a child **never fires without its parent**,
* nineteen independent background features.

**Two simplifications to keep in mind.** Each planted feature is either
off or on at full strength (activation 1, along a direction of length 1),
so absorption will look close to all or nothing in the numbers below. In
a real language model features vary in strength, and absorption comes in
degrees. And we can score a latent against the truth only because we
planted it: Chanin et al. have no such truth for a real model, so they
train a supervised probe to stand in for it.

**The prediction that matters: commit to a, b, or c, in writing, before
running anything (the derivation comes after the measurement, in section
4):** we will train a sparse autoencoder with an $\ell_1$ penalty and give
it plenty of latents (48 for 24 features). After training, the latent that
matches $P$ will do one of:

a. fire whenever $P$ is active, child or no child (it has capacity to spare);
b. fire on a *random* subset of $P$'s occurrences (sparsity adds noise);
c. fire when $P$ is active *alone*, and go silent precisely when a child
   is also active.

Write down your letter and one sentence of why. Do not read ahead until
you have."""))

cells1.append(code(
    "# The canonical dataset (fixed seed 20260904, shared by the tests and\n"
    "# the shipped figure). toy_data returns ground-truth directions V and\n"
    "# binary feature activations A; the observed activations are X = A V^T.\n"
    "V, A_train, X_train, A_test, X_test = ab.toy_data()\n"
    "print('X_train:', X_train.shape)\n"
    "print(f\"P(parent active)  = {A_train[:, 0].mean():.3f}   (hand value: 0.24 + 0.12*0.76 = 0.3312)\")\n"
    "print(f\"P(any child)      = {(A_train[:, 1:5].sum(1) > 0).mean():.3f}\")\n"
    "print('child never without parent:', bool((A_train[:, 0] >= A_train[:, 1:5].max(1)).all()))\n"))

# ---- Section 3: train the vanilla SAE ----

cells1.append(md(r"""## 3. The sparse autoencoder, and what $\ell_1$ costs

The SAE is $f = \mathrm{ReLU}(W_{enc}(x - b_{dec}) + b_{enc})$,
$\hat x = W_{dec} f + b_{dec}$, trained on
$\mathcal{L} = \lVert x - \hat x \rVert_2^2 + \lambda \lVert f \rVert_1$
with decoder columns held at unit norm (otherwise the penalty is gamed by
shrinking $f$ and growing the decoder).

**Exercise 3.1**: write the loss. One batch, one line of math each for
the reconstruction and sparsity terms. The check compares your function
against the module's training loss on a fixed untrained model."""))

cells1.append(solution_code(
    "def sae_loss(model, xb, lam):\n"
    "    \"\"\"Mean per-sample loss: squared reconstruction error (summed\n"
    "    over dimensions) plus lam * L1 norm of the latent activations.\"\"\"\n"
    "    f = model.encode(xb)\n"
    "    recon = ((model.decode(f) - xb) ** 2).sum(-1).mean()\n"
    "    sparsity = lam * f.abs().sum(-1).mean()\n"
    "    return recon + sparsity\n"
    "\n"
    "# check against the module on a fixed untrained model + fixed batch\n"
    "import torch\n"
    "_m = ab.train_sae(X_train[:512], ab.TOY['m_sae'], ab.TOY['lam'], seed=1, epochs=0)\n"
    "with torch.no_grad():\n"
    "    _ref_f = _m.encode(torch.from_numpy(X_train[:256]))\n"
    "    _ref = float(((_m.decode(_ref_f) - torch.from_numpy(X_train[:256])) ** 2).sum(-1).mean()\n"
    "                 + ab.TOY['lam'] * _ref_f.abs().sum(-1).mean())\n"
    "    _mine = float(sae_loss(_m, torch.from_numpy(X_train[:256]), ab.TOY['lam']))\n"
    "assert abs(_mine - _ref) <= 1e-4 * max(1.0, abs(_ref)), \\\n"
    "    f'loss mismatch: {_mine} vs {_ref}'\n"
    "print(f'sae_loss OK: {_mine:.4f}')\n",
    "def sae_loss(model, xb, lam):\n"
    "    \"\"\"Mean per-sample loss: squared reconstruction error (summed\n"
    "    over dimensions) plus lam * L1 norm of the latent activations.\n"
    "    Use model.encode(xb) and model.decode(f).\"\"\"\n"
    "    # YOUR CODE HERE (2-4 lines)\n"
    "    raise NotImplementedError\n"
    "\n"
    "# check against the module on a fixed untrained model + fixed batch\n"
    "import torch\n"
    "_m = ab.train_sae(X_train[:512], ab.TOY['m_sae'], ab.TOY['lam'], seed=1, epochs=0)\n"
    "with torch.no_grad():\n"
    "    _ref_f = _m.encode(torch.from_numpy(X_train[:256]))\n"
    "    _ref = float(((_m.decode(_ref_f) - torch.from_numpy(X_train[:256])) ** 2).sum(-1).mean()\n"
    "                 + ab.TOY['lam'] * _ref_f.abs().sum(-1).mean())\n"
    "    _mine = float(sae_loss(_m, torch.from_numpy(X_train[:256]), ab.TOY['lam']))\n"
    "assert abs(_mine - _ref) <= 1e-4 * max(1.0, abs(_ref)), \\\n"
    "    f'loss mismatch: {_mine} vs {_ref}'\n"
    "print(f'sae_loss OK: {_mine:.4f}')\n"))

cells1.append(md(r"""One consequence of $\ell_1$ to carry with you: for a
single coefficient with unconstrained optimum $a^{*}$, minimising
$(a - a^{*})^2 + \lambda |a|$ gives $a = a^{*} - \lambda/2$: **soft
thresholding**. Every activation the penalty keeps, it also shrinks. The
worksheet derives this in two lines; it is why the field moved to top-$k$
(Gao et al., ICLR 2025) and JumpReLU (what Gemma Scope ships).

Mind the idealisation, though: $a^{*} - \lambda/2$ (here $0.94$ for a true
activation of $1.0$ at $\lambda = @LAM@$) is the *one-coefficient,
orthogonal-atom* optimum. With 24 interfering features, biases, and a
shared objective, the measured activations shrink considerably harder;
you will see the actual median printed by the report in section 4. That
gap is exactly why "fires" below means *above half the median activation
on parent-alone samples*, not *above a magic constant*: a fixed threshold
would measure shrinkage, not absorption. (One honest side effect: because
that threshold is derived from the same parent-alone activations,
`recall_alone` is $\ge 0.5$ by construction; the informative numbers are
the per-child recalls measured against it.)"""))

cells1.append(code(
    "# Train the vanilla SAE (~10-30 s on a laptop CPU; 24 epochs).\n"
    "vanilla = ab.train_sae(X_train, ab.TOY['m_sae'], ab.TOY['lam'],\n"
    "                       seed=ab.RNG_SEED, epochs=ab.TOY['epochs'])\n"
    "l0_v, mse_v = ab.l0_mse(vanilla, X_test)\n"
    "print(f'trained. L0 = {l0_v:.1f} active latents/sample, MSE = {mse_v:.3f}')\n"))

# ---- Section 4: measure absorption ----

cells1.append(md(r"""## 4. The measurement

**Exercise 4.1**: catch it yourself before the module does. Compute, for
the latent best matching the parent (by decoder cosine with $v_P$):

* `recall_alone`: how often it fires when $P$ is active *with no child*,
* `recall_child[c]`: how often it fires when child $c$ is active
  (remember: every child sample is also a parent sample).

Use $\tau = 0.5 \times \mathrm{median}$ activation on parent-alone samples
as the firing threshold."""))

cells1.append(solution_code(
    "F = ab.encode_np(vanilla, X_test)               # (n, 48) latent acts\n"
    "import torch\n"
    "with torch.no_grad():\n"
    "    W = vanilla.w_dec.detach().numpy()          # (16, 48) unit columns\n"
    "lp = int((V[:, 0] @ W).argmax())                # latent matching the parent\n"
    "# (absorb.absorption_report additionally masks dead latents before\n"
    "#  matching; with this seed every latent is alive, so results agree)\n"
    "parent_on = A_test[:, 0] > 0\n"
    "child_any = A_test[:, 1:5].sum(1) > 0\n"
    "act_alone = F[parent_on & ~child_any][:, lp]\n"
    "tau = 0.5 * np.median(act_alone)\n"
    "recall_alone = (act_alone > tau).mean()\n"
    "recall_child = [(F[A_test[:, 1 + c] > 0][:, lp] > tau).mean() for c in range(4)]\n"
    "print(f'parent latent: #{lp}   tau = {tau:.3f}')\n"
    "print(f'recall when parent is alone : {recall_alone:.3f}')\n"
    "print('recall when child c is active:', np.round(recall_child, 3))\n",
    "F = ab.encode_np(vanilla, X_test)               # (n, 48) latent acts\n"
    "import torch\n"
    "with torch.no_grad():\n"
    "    W = vanilla.w_dec.detach().numpy()          # (16, 48) unit columns\n"
    "lp = int((V[:, 0] @ W).argmax())                # latent matching the parent\n"
    "# (absorb.absorption_report additionally masks dead latents before\n"
    "#  matching; with this seed every latent is alive, so results agree)\n"
    "parent_on = A_test[:, 0] > 0\n"
    "child_any = A_test[:, 1:5].sum(1) > 0\n"
    "# YOUR CODE HERE: compute tau, recall_alone, recall_child (a list of 4)\n"
    "raise NotImplementedError\n"
    "print(f'parent latent: #{lp}   tau = {tau:.3f}')\n"
    "print(f'recall when parent is alone : {recall_alone:.3f}')\n"
    "print('recall when child c is active:', np.round(recall_child, 3))\n"))

cells1.append(code(
    "# The module's full report cross-checks your numbers and adds the\n"
    "# geometry: how much of the parent DIRECTION each child latent's\n"
    "# decoder column has swallowed, and who reconstructs v_P on child\n"
    "# samples (share_child: the child latent's contribution RELATIVE TO\n"
    "# the parent latent's; a two-latent ratio, other latents excluded).\n"
    "rep_v = ab.absorption_report(vanilla, X_test, A_test, V)\n"
    "assert rep_v['parent_latent'] == lp, 'matching differs from 4.1?'\n"
    "for k in ('recall_alone', 'recall_child', 'min_child', 'absorbed_cos',\n"
    "          'share_child', 'dashboard_child_frac', 'median_act_alone',\n"
    "          'n_alive'):\n"
    "    v = rep_v[k]\n"
    "    print(f'{k:22s}', np.round(v, 3) if not isinstance(v, int) else v)\n"))

cells1.append(md(r"""<details><summary><b>Reveal: what the canonical run
shows, and why (run 4.1 first)</b></summary>

Your numbers should match (these were produced by executing this
notebook's own cells at this seed): the parent latent fires on
**@RALONE@** of parent-alone samples, and on **@RCHILDLIST@** of samples
for children 1-4.

**Why (c) was the only option the objective could pick.** On a child
sample, both $C_i$ and $P$ are active. Reconstructing with two latents
costs $\ell_1$ twice. Reconstructing with ONE latent that decodes
$(v_{C_i} + v_P)/\lVert v_{C_i} + v_P \rVert$ costs
$\lVert v_{C_i}+v_P \rVert \approx \sqrt2$ instead of $2$: the penalty
PAYS the child latent to swallow the parent's direction, and pays the
parent latent to learn "$P$ *except when a child is present*". This is not an $\ell_1$ artefact: under top-$k$ and JumpReLU one active
latent is cheaper than two, so the merge is still paid for; what those fix is
the shrinkage bias. The same arithmetic makes a sharp geometric prediction: a cleanly merged child
latent should sit at cosine $1/\sqrt2 \approx 0.71$ with $v_P$ (a random
latent would sit near @MEANCOS16@). Measured: **@ABSLIST@**; the
absorbed children land close to the predicted $0.71$, and on their
samples the child latent carries share **@SHARELIST@** of the $v_P$
reconstruction relative to the parent latent. Because the child now carries
$v_P$, steering or ablating the child moves the parent concept too: its causal
footprint exceeds its label.

Note the shape of the failure: three children absorbed essentially
completely, one barely: **heterogeneous across children**, not uniform.
A general latent that works, then inexplicably does not, depending on
which child is present, is the shape Chanin et al. measure at scale
("fires on most S-initial tokens and inexplicably not on *short*"); ours
is a 24-feature toy with planted ground truth, theirs a probe-based sweep
over hundreds of real features. Same mechanism, not the same evidence.

</details>"""))

cells1.append(md(r"""### 4.2 The dashboard illusion

Interpretability practice leans on **top-activation dashboards**: read the
samples where a latent fires hardest, name the concept. Here is the
dashboard for our broken parent latent."""))

cells1.append(code(
    "# Top-15 activating test samples for the parent latent, dashboard-style.\n"
    "names = (['PARENT'] + [f'child{c}' for c in range(1, 5)]\n"
    "         + [f'bg{j:02d}' for j in range(19)])\n"
    "top = np.argsort(-F[:, lp])[:15]\n"
    "print(f'{\"act\":>7}  active true features')\n"
    "for i in top:\n"
    "    feats = [names[j] for j in np.nonzero(A_test[i])[0]]\n"
    "    print(f'{F[i, lp]:7.2f}  ' + ', '.join(feats))\n"
    "top100 = np.argsort(-F[:, lp])[:100]\n"
    "frac100 = (A_test[top100][:, 1:5].sum(1) > 0).mean()\n"
    "base = (A_test[A_test[:, 0] > 0][:, 1:5].sum(1) > 0).mean()\n"
    "print(f'\\nchild present in the top-100: {frac100:.0%}   '\n"
    "      f'(base rate among parent samples: {base:.0%})')\n"))

cells1.append(md(r"""Essentially spotless. In the data, a child accompanies
**72%** of parent-active samples, yet children appear in only **@DASH@**
of this latent's top-100, a ~36$\times$ depletion, *because* the latent is
silent where it is wrong. **A dashboard samples where the latent fires,
and absorption lives where it does not.** No amount of staring at top
activations can surface this failure; only *testing the latent where the
concept demands it fire* can. Hold that thought: it becomes the
falsification protocol in the Gemma Scope notebook."""))

# ---- Section 5: Matryoshka ----

cells1.append(md(r"""## 5. The mitigation Gemma Scope 2 ships

**Matryoshka SAEs** (Bussmann et al., ICML 2025) train nested prefixes of
the latent vector to reconstruct $x$ *on their own*: each batch also
minimises $\lVert x - W_{dec}[:, :k] f_{:k} \rVert^2$ for sampled prefix
lengths $k$. A parent feature can then no longer hide as cheaply inside a late child
latent: whichever early prefix must reconstruct parent samples needs a
working parent latent *on every parent sample, child present or not*.

**Predict:** which numbers from section 4 should move, and which should
not? (Write it down: recall_child, absorbed cosines, L0, MSE.)"""))

cells1.append(code(
    "matryoshka = ab.train_sae(X_train, ab.TOY['m_sae'], ab.TOY['lam'],\n"
    "                          seed=ab.RNG_SEED, epochs=ab.TOY['epochs'],\n"
    "                          matryoshka=True)\n"
    "rep_m = ab.absorption_report(matryoshka, X_test, A_test, V)\n"
    "l0_m, mse_m = ab.l0_mse(matryoshka, X_test)\n"
    "print(f'{\"\":18s}{\"vanilla\":>12s}{\"matryoshka\":>12s}')\n"
    "for k in ('recall_alone', 'mean_child', 'min_child', 'mean_absorbed'):\n"
    "    print(f'{k:18s}{rep_v[k]:12.3f}{rep_m[k]:12.3f}')\n"
    "print(f'{\"L0\":18s}{l0_v:12.2f}{l0_m:12.2f}')\n"
    "print(f'{\"MSE\":18s}{mse_v:12.4f}{mse_m:12.4f}')\n"
    "print('per-child recall, matryoshka:', np.round(rep_m['recall_child'], 3))\n"))

cells1.append(md(r"""Mean recall on child samples: **@MEANCHILD@ →
@MATMEAN@**. The mitigation is real, and it is *partial*: the worst
child is still at **@MATMIN@**, and reconstruction pays (MSE **@MSEV@ →
@MSEM@**). This is the honest state of the art: Gemma Scope 2 (Dec 2025)
trains with a Matryoshka loss, citing reduced feature absorption among its
benefits. So in the next notebook you will measure a
mitigated-but-not-solved SAE, and the right mental model is "**partially
addressed and measurable**", not "fixed" and not "hopeless". The price is
hedging: the nested prefixes are narrow SAEs and merge correlated features
(Chanin, Dulka and Garriga-Alonso 2025, arXiv:2505.11756), which is why a
balance variant exists."""))

# ---- Section 6: the frontier cannot see it ----

cells1.append(md(r"""## 6. Why the standard metrics cannot see any of this

SAE quality is reported as a **frontier**: sparsity ($L_0$) against
reconstruction (MSE, or downstream delta-loss). Both SAEs above sit on
that frontier. Where does absorption show up in it?"""))

cells1.append(code(
    "# Sweep lambda for the vanilla architecture (shorter training per\n"
    "# point; ~40 s total) and place both trained models on the plane.\n"
    "sweep = []\n"
    "for lam_i in (0.03, 0.06, 0.12, 0.24):\n"
    "    m_i = ab.train_sae(X_train, ab.TOY['m_sae'], lam_i,\n"
    "                       seed=ab.RNG_SEED, epochs=12)\n"
    "    sweep.append((lam_i, *ab.l0_mse(m_i, X_test),\n"
    "                  ab.absorption_report(m_i, X_test, A_test, V)['mean_child']))\n"
    "for lam_i, l0_i, mse_i, mc_i in sweep:\n"
    "    print(f'lam={lam_i:<5} L0={l0_i:5.2f}  MSE={mse_i:.4f}  '\n"
    "          f'mean child recall={mc_i:.2f}')\n"))

cells1.append(code(
    "import matplotlib.pyplot as plt\n"
    "fig, axm = plt.subplots(figsize=(6.4, 3.6), dpi=110)\n"
    "l0s, mses = [s[1] for s in sweep], [s[2] for s in sweep]\n"
    "axm.plot(l0s, mses, 'o-', color='#2a78d6', lw=1.6, ms=5,\n"
    "         label='vanilla, lambda sweep')\n"
    "axm.plot([l0_v], [mse_v], 's', color='#2a78d6', ms=8,\n"
    "         label='vanilla (lam=0.12, 24 ep)')\n"
    "axm.plot([l0_m], [mse_m], 'D', color='#eb6834', ms=8,\n"
    "         label='matryoshka (lam=0.12, 24 ep)')\n"
    "axm.set_xlabel('L0 (mean active latents)')\n"
    "axm.set_ylabel('reconstruction MSE')\n"
    "axm.set_title('In this sweep, the frontier does not separate the two SAEs')\n"
    "axm.legend(frameon=False, fontsize=8)\n"
    "axm.grid(color='#e1e0d9', lw=0.6)\n"
    "axm.set_axisbelow(True)\n"
    "plt.tight_layout()\n"
    "plt.show()\n"))

cells1.append(md(r"""The two 24-epoch models sit as two points on the same
smooth frontier (Matryoshka a little sparser, a little worse-reconstructed;
note the sweep points trained for 12 epochs, so the 24-epoch markers
sit slightly below the curve), and nothing about their frontier
positions hints that one misses most child samples of the parent concept
while the other recovers most of them. **The frontier is necessary, not
sufficient**: it measures whether the dictionary stores the activations,
not whether its latents mean what their dashboards suggest. (The lambda
sweep says the same thing along the whole curve: mean child recall varies
freely while the frontier slides smoothly.)"""))

cells1.append(md(r"""## 7. What you take to the real model

1. **Absorption is an objective-level phenomenon**, not a training
   accident: sparsity pays hierarchy-respecting dictionaries to hide the
   parent inside the children. You derived the incentive, then measured it.
2. **Dashboards cannot catch it.** The latent looks cleanest exactly where
   it fails. Interpretations must be *tested* where the concept demands
   firing, which is the falsification protocol of the next notebook.
3. **Mitigation exists and is partial.** Matryoshka training (what Gemma
   Scope 2 ships) recovered most, not all, of the parent's recall, at a
   small reconstruction cost, and the standard frontier cannot tell you any
   of this happened.

Next: `absorption_gemmascope_student.ipynb`, where the SAE has @NLAT@
latents instead of 48, the "parent/child" pair is *animal names* / *cats*,
and nobody hands you the ground truth."""))

cells1.append(facilitator_md(
    "## Facilitator notes (not student-facing)\n\n"
    "**Measured anchors** (canonical seed 20260904, torch @TORCHV@ CPU, "
    "build @BUILDDATE@; re-verified by `test_absorb.py` as BOUNDS, so small "
    "drift across torch versions is expected and fine):\n\n"
    "* vanilla: recall_alone @RALONE@, per-child recall @RCHILDLIST@ "
    "(min @MINCHILD@, mean @MEANCHILD@), absorbed cosines @ABSLIST@, "
    "dashboard child fraction @DASH@, L0 @L0V@, MSE @MSEV@, median "
    "parent-alone activation @ACTMEDV@ (vs the one-coefficient "
    "idealisation @SOFTA@; discuss the gap if it comes up).\n"
    "* matryoshka: recall_alone @MATALONE@, mean child recall @MATMEAN@ "
    "(min @MATMIN@), L0 @L0M@, MSE @MSEM@.\n\n"
    "**Timing (CPU):** setup + s1-3 about 25 min; s4 the centrepiece, "
    "25-30 min (do not rush the dashboard cell); s5-6 about 25 min; wrap "
    "10 min. Total about 90 min plus discussion.\n\n"
    "**Where students stall:** (a) exercise 3.1: forgetting the sum over "
    "dimensions before the mean; the check catches it. (b) exercise 4.1: "
    "computing recall_child against ALL child samples instead of per child; "
    "the printed per-child vector makes the mistake visible. (c) reading "
    "the section-4 table as 'the SAE is broken': steer the discussion to "
    "'the OBJECTIVE is doing exactly what we paid it to do'.\n\n"
    "**Discussion prompts:** Why does absorption target the PARENT and not "
    "the child? What would happen with magnitudes not fixed at 1.0? "
    "(Partial absorption: worth assigning as an extension.) Why does the "
    "dashboard stay clean under absorption but not under ordinary noise?\n"))

cells1.append(facilitator_code(
    "# Facilitator self-check: re-assert the bounds the tests pin, on the\n"
    "# models trained above. All True or something drifted badly.\n"
    "print('vanilla shows absorption   :', rep_v['mean_child'] <= 0.45)\n"
    "print('vanilla dashboard is clean :', rep_v['dashboard_child_frac'] <= 0.15)\n"
    "print('matryoshka reduces it      :', rep_m['mean_child'] - rep_v['mean_child'] >= 0.2)\n"
    "print('matryoshka is not a cure   :', rep_m['min_child'] < 0.95)\n"))


# ----------------------------------------------------------------
# Pair 2: Gemma Scope 2
# ----------------------------------------------------------------

cells2 = []

cells2.append(md(r"""# A latent that lies, at scale: feature absorption in Gemma Scope 2

The toy handed you ground truth. Here there is none: a real SAE
(**Gemma Scope 2**, Google DeepMind, Dec 2025; Matryoshka-trained,
@NLAT@ latents over the @DIN@-dimensional residual stream of
`gemma-3-270m-it`, layer 9) and the discipline from the toy: *treat every
interpretation as a hypothesis and try to kill it.*

**The access ladder (do as much as your setup allows):**

| Stage | Needs | What you do |
|---|---|---|
| A | nothing (84 MB download) | read the SAE's weights raw: encoder-vs-decoder geometry, dead latents, thresholds |
| B | network (no account) | real feature dashboards over Neuronpedia's public API |
| C-D | free HF account + Gemma licence + T4 | run the model: test an "animal names" latent for absorption, splice the SAE into the forward pass (delta-loss), steer generation |
| E | C-D, *or just a browser* | falsify one of your own interpretations |

@GLADDER@

> **Compute:** stages A-B run on any CPU (Colab CPU runtime is fine).
> Stages C-D want the free Colab **T4**; `gemma-3-270m-it` is small enough
> that CPU works too, just slowly. **Access:** the SAE weights are
> **ungated, CC BY 4.0**. Only the language model is gated: accept the
> Gemma licence on Hugging Face and link a READ token to this runtime,
> either as the Colab secret `HF_TOKEN` or via the `login()` widget
> (both routes are spelled out step by step at the top of stage C).
> No Kaggle keys anywhere. Wall-clock for C-D:
> @GWALL@
>
> **Dual use, stated plainly:** activation steering changes model
> behaviour. This lab steers innocuous concepts (cooking, weather) to
> teach the mechanism; the same mechanism can degrade or jailbreak a
> model, one reason claims about what steering can do deserve
> measurement rather than demos, and one reason AxBench (stage D)
> matters."""))

cells2.append(md(PREREAD))

cells2.append(embed_cell())

cells2.append(code(
    "# Environment report: which stages will run here?\n"
    "import importlib, os\n"
    "def have(mod):\n"
    "    try:\n"
    "        importlib.import_module(mod); return True\n"
    "    except Exception:\n"
    "        return False\n"
    "HAVE_TORCH = have('torch'); HAVE_TF = have('transformers')\n"
    "try:\n"
    "    from google.colab import userdata  # type: ignore\n"
    "    HF_TOKEN = userdata.get('HF_TOKEN')\n"
    "except Exception:\n"
    "    HF_TOKEN = os.environ.get('HF_TOKEN')\n"
    "HF_WHO = None\n"
    "try:\n"
    "    from huggingface_hub import whoami\n"
    "    HF_WHO = whoami(token=HF_TOKEN)['name']   # also finds a cached login()\n"
    "except Exception:\n"
    "    pass\n"
    "GPU = False\n"
    "if HAVE_TORCH:\n"
    "    import torch\n"
    "    GPU = torch.cuda.is_available()\n"
    "hf_state = (f'linked as {HF_WHO}' if HF_WHO\n"
    "            else 'NOT LINKED (stages C-D will not run; see stage C '\n"
    "                 'for the two ways to link a token)')\n"
    "print(f'torch={HAVE_TORCH}  transformers={HAVE_TF}  gpu={GPU}')\n"
    "print(f'hugging face: {hf_state}')\n"))

# ---- Stage A ----

cells2.append(md(r"""## A. Read the weights raw (no account, no GPU)

Gemma Scope 2 ships each SAE as three files: `config.json`,
`params.safetensors` (84 MB), and `examples.safetensors` (816 MB of
per-latent top activations). The safetensors format is 8 bytes of header
length, a JSON header mapping tensor names to byte ranges, then raw
little-endian data: simple enough that `absorb.py` reads it in ~30 lines,
and simple enough that we can pull ONE tensor out of the 816 MB file with
a single HTTP Range request instead of downloading it.

The SAE is a **JumpReLU**: $f = z \odot \mathbb{1}[z > \theta]$ with a
*trained per-latent threshold* $\theta$; survivors pass unshrunk, unlike
the $\ell_1$ shrinkage you derived in the toy."""))

cells2.append(code(
    "# 84 MB, once; cached next to the notebook (or reused from the\n"
    "# repo's precomputed/cache/ if you cloned the materials).\n"
    "import json, pathlib\n"
    "local = pathlib.Path('precomputed/cache/gs2_params.safetensors')\n"
    "if not local.exists():\n"
    "    print('downloading 84 MB of SAE weights (~30-60 s) ...')\n"
    "    local = ab.download(ab.GS2_SAE_URL + '/params.safetensors',\n"
    "                        'gs2_params.safetensors', expect_mb=84)\n"
    "params = ab.read_safetensors(local)\n"
    "print({k: v.shape for k, v in params.items()})\n"
    "print(json.loads(ab.http_get(ab.GS2_SAE_URL + '/config.json')))\n"
    "sae = ab.JumpReluSAE(params)\n",
    tags=["needs-network"]))

cells2.append(md(r"""**Exercise A.1: the steering-vector lesson, measured.**
Each latent owns TWO vectors: its **encoder row** (a *detector*, trained to
discriminate this feature against interference from 16k others) and its
**decoder row** (the *concept direction* that reconstruction adds back,
what downstream layers actually read). The two are easy to confuse, and
the confusion is consequential, as you are about to measure. Before
computing: if they were essentially the same direction, the cosine between
them would be $\approx 1$ for every latent. Commit to a guess for the
median. *(The module has a reference implementation; the exercise is in
writing it yourself.)*"""))

cells2.append(solution_code(
    "def enc_dec_cos(params):\n"
    "    \"\"\"Per-latent cosine between encoder row i (w_enc[:, i]) and\n"
    "    decoder row i (w_dec[i, :]). Normalise each, then dot.\"\"\"\n"
    "    enc = params['w_enc'].T\n"
    "    enc = enc / np.linalg.norm(enc, axis=1, keepdims=True)\n"
    "    dec = params['w_dec']\n"
    "    dec = dec / np.linalg.norm(dec, axis=1, keepdims=True)\n"
    "    return (enc * dec).sum(1)\n"
    "\n"
    "cos = enc_dec_cos(params)\n"
    "assert np.allclose(cos, ab.enc_dec_cosines(params), atol=1e-5)\n"
    "print(f'median {np.median(cos):.3f} | 5th pct {np.percentile(cos, 5):.2f} '\n"
    "      f'| 95th pct {np.percentile(cos, 95):.2f} | below 0.5: {np.mean(cos < 0.5):.1%}')\n",
    "def enc_dec_cos(params):\n"
    "    \"\"\"Per-latent cosine between encoder row i (w_enc[:, i]) and\n"
    "    decoder row i (w_dec[i, :]). Normalise each, then dot.\n"
    "    Shapes: w_enc is (640, 16384), w_dec is (16384, 640).\"\"\"\n"
    "    # YOUR CODE HERE (3-5 lines)\n"
    "    raise NotImplementedError\n"
    "\n"
    "cos = enc_dec_cos(params)\n"
    "assert np.allclose(cos, ab.enc_dec_cosines(params), atol=1e-5)\n"
    "print(f'median {np.median(cos):.3f} | 5th pct {np.percentile(cos, 5):.2f} '\n"
    "      f'| 95th pct {np.percentile(cos, 95):.2f} | below 0.5: {np.mean(cos < 0.5):.1%}')\n"))

cells2.append(code(
    "# needs your enc_dec_cos from the cell above\n"
    "import matplotlib.pyplot as plt\n"
    "fig, axh = plt.subplots(figsize=(6.4, 3.2), dpi=110)\n"
    "axh.hist(cos, bins=60, color='#2a78d6', alpha=0.85)\n"
    "axh.axvline(np.median(cos), color='#eb6834', lw=1.6,\n"
    "            label=f'median = {np.median(cos):.2f}')\n"
    "axh.set_xlabel('cos(encoder row, decoder row) per latent')\n"
    "axh.set_ylabel('latents')\n"
    "axh.set_title('The detector and the concept direction are NOT the same vector')\n"
    "axh.legend(frameon=False)\n"
    "axh.grid(color='#e1e0d9', lw=0.6); axh.set_axisbelow(True)\n"
    "plt.tight_layout(); plt.show()\n"))

cells2.append(code(
    "# One Range request pulls the 128 KB firing-rate tensor (float64,\n"
    "# 16384 x 8 bytes) out of the 816 MB examples file: header first,\n"
    "# then just those bytes.\n"
    "ex_url = ab.GS2_SAE_URL + '/examples.safetensors'\n"
    "hdr = ab.safetensors_header(ex_url)\n"
    "freq = ab.fetch_tensor(ex_url, 'feature_frequencies', hdr)\n"
    "print(f'latents that NEVER fire on the reference corpus: {np.mean(freq == 0):.2%}')\n"
    "print(f'firing below 1e-6 (effectively dead)           : {np.mean(freq < 1e-6):.2%}')\n"
    "print(f'median firing rate                             : {np.median(freq):.2e}')\n"
    "print(f'median JumpReLU threshold                      : {np.median(params[\"threshold\"]):.0f}')\n",
    tags=["needs-network"]))

cells2.append(md(r"""Measured on the real thing (@STATSDATE@): median
encoder/decoder cosine **@COSMED@**, and **not one latent in @NLAT@ has
the two vectors near-parallel** (maximum @COSMAX@, 95th percentile
@COSP95@). Geometrically, injecting the encoder row at cosine ~0.54 adds
roughly half the concept direction plus an orthogonal component of
comparable size; what that does to *generations* is measured in stage D,
not assumed here. And the dead-latent report every SAE owes you:
**@DEAD6@** of latents fire less than once per million tokens (exactly
zero: @DEAD0@). Report this number for any SAE you use; with no matched
vanilla-trained release to compare against, read it as a baseline, not as
evidence about the training scheme."""))

# ---- Stage B ----

cells2.append(md(r"""## B. Dashboards without ground truth (network, no account)

Neuronpedia hosts dashboards for all of Gemma Scope 2 and serves them over
a public API; `absorb.fetch_feature` returns a trimmed one. Two rules of
engagement, both deliberate. **The snippets stay on the wire:** dashboard
examples are third-party corpus text (the reference corpus draws on the
oasst1 and LMSYS-Chat-1M chat datasets), so this lab ships only latent
*labels and statistics* (`precomputed/neuronpedia_refs.json`, retrieved
@NPDATE@) and fetches snippets live, to be read and never redistributed.
**Facilitators preview before projecting:** the corpus is raw chat data
and an arbitrary latent's dashboard can surface explicit or adversarial
text; the two latents below were content-screened on @NPDATE@, treat any
other latent as unscreened. (No connectivity? The worksheet's section D is
this exercise on paper.)

**Exercise B.1:** for each latent below, read the live snippets and write
ONE sentence: "this latent detects ___". Only then reveal the auto-interp
label, which is itself a model-written hypothesis, not ground truth."""))

cells2.append(code(
    "import json, pathlib\n"
    "REFS = json.loads(pathlib.Path('precomputed/neuronpedia_refs.json')\n"
    "                  .read_text())['features'] \\\n"
    "    if pathlib.Path('precomputed/neuronpedia_refs.json').exists() else {}\n"
    "LAT_A, LAT_B = 8484, 525     # screened; their relationship to the lab\n"
    "                             # is revealed after you commit\n"
    "try:\n"
    "    for idx in (LAT_A, LAT_B):\n"
    "        print('\\n' + '=' * 70)\n"
    "        ab.show_dashboard(ab.fetch_feature(idx), k=4, reveal=False)\n"
    "except OSError as e:\n"
    "    print(f'no network ({e}); use the worksheet, section D, instead')\n",
    tags=["needs-network"]))

cells2.append(code(
    "# Committed your one-sentence hypotheses? Then reveal (offline-safe:\n"
    "# labels come from the shipped refs file when present).\n"
    "def label(idx):\n"
    "    if str(idx) in REFS:\n"
    "        r = REFS[str(idx)]\n"
    "        return r['explanation'], r['frac_nonzero']\n"
    "    f = ab.fetch_feature(idx, n_examples=0)\n"
    "    return f['explanation'], f['frac_nonzero']\n"
    "for idx in (LAT_A, LAT_B):\n"
    "    exp, fnz = label(idx)\n"
    "    print(f'latent {idx}: auto-interp says {exp!r}   '\n"
    "          f'(fires on {fnz:.2%} of tokens)')\n"))

cells2.append(md(r"""How close were your sentences? Auto-interp labels are
produced the same way you just produced yours (read the top snippets,
name a concept), which is exactly why the toy should worry you here.

Now the pair the rest of the lab tests. Searching Neuronpedia's
explanations for this SAE turns up latent **3208**, labelled *"animal
names"* (fires on @F3208FNZ@ of tokens), and latent **8113**, labelled
*"cats"* (@F8113FNZ@): a parent concept and one of its children, the
toy's geometry in the wild, found in a minute. Browse their dashboards
yourself at `neuronpedia.org/gemma-3-270m-it/9-gemmascope-2-res-16k/3208`
(and `/8113`). The toy predicts a specific, testable failure: **if
absorption is at work, the "animal names" latent should under-fire exactly
on cat tokens, because the "cats" latent carries the animal direction
there.** Stage C tests that prediction on the actual model; notice
that no dashboard could settle it, nor even confirm that 8113 really is a
"cats" latent: both labels are hypotheses until tested."""))

# ---- Stage C ----

GATE_TAG = ["colab-only"]

cells2.append(md(r"""## C. Run the model (gated: free HF account + Gemma licence)

From here the language model itself is needed: computing latent activations
on *your* text requires the residual stream, and that requires
`google/gemma-3-270m-it`, gated behind the Gemma licence. Cells in
stages C-E are tagged `colab-only`; if you cannot run them, read along:
each measurement below is followed by a **Shipped result** line, which
carries the value from a real run, measured on a Colab T4 (fp32) on
2026-08-21 and shipped in `precomputed/gated_runs.json`.

**Link your Hugging Face token (one-time setup, ~3 min):**

1. Create a free account at `huggingface.co` if needed, and **accept the
   Gemma licence** at `huggingface.co/google/gemma-3-270m-it` (click
   "Agree and access repository"; the page then shows the file list).
   The licence is per HF account: accepting it under one account does
   not unlock a token from another.
2. Create a **READ** token: `huggingface.co` > Settings > Access Tokens >
   New token.
3. Link the token to this runtime, either way:
   * **Colab Secrets (preferred):** click the key icon in THIS
     notebook's left sidebar > Add new secret > name it exactly
     `HF_TOKEN` > paste the token > toggle **Notebook access** ON.
     Secrets live with your Google account but the access toggle is
     per notebook, and the name is case-sensitive; then rerun the
     environment cell near the top.
   * **Login widget (fallback that always works):** uncomment and run
     the cell below, paste the token into the box it renders, press
     Enter. The token goes only into this runtime's HF cache; nothing
     is stored in the notebook."""))

cells2.append(code(
    "# OPTIONAL fallback if Colab Secrets will not cooperate: uncomment,\n"
    "# run, and paste your READ token into the widget. Then continue with\n"
    "# the next cell (no need to rerun anything else).\n"
    "# from huggingface_hub import login\n"
    "# login()\n"))

cells2.append(code(
    "# Load the gated model. Fails LOUDLY with an actionable message if\n"
    "# the credentials are missing or the licence is not accepted: a\n"
    "# silent fallback here would produce garbage measurements below.\n"
    "try:\n"
    "    from huggingface_hub import whoami\n"
    "except ImportError:\n"
    "    raise RuntimeError('huggingface_hub is not installed in this "
    "runtime. '\n"
    "                       'Install it (pip install huggingface_hub), link '\n"
    "                       'a token, and rerun; or read the shipped numbers '\n"
    "                       'in precomputed/gated_runs.json instead.')\n"
    "HF_TOKEN = globals().get('HF_TOKEN')      # None is fine after login()\n"
    "try:\n"
    "    _who = whoami(token=HF_TOKEN)['name']\n"
    "except Exception:\n"
    "    raise RuntimeError('No Hugging Face credentials in this runtime. '\n"
    "                       'Link a token first (two routes in the setup '\n"
    "                       'notes above), or read the shipped numbers in '\n"
    "                       'precomputed/gated_runs.json instead.')\n"
    "try:\n"
    "    from huggingface_hub import auth_check\n"
    "    auth_check(ab.GS2_MODEL, token=HF_TOKEN)\n"
    "except ImportError:\n"
    "    pass                                   # very old hub: skip the precheck\n"
    "except Exception as e:\n"
    "    raise RuntimeError(f'Logged in as {_who}, but this account cannot '\n"
    "                       f'access {ab.GS2_MODEL} ({type(e).__name__}). '\n"
    "                       'Almost always: the Gemma licence has not been '\n"
    "                       'accepted on THIS HF account. Open the model '\n"
    "                       'page while logged in as that account, click '\n"
    "                       'Agree, then rerun this cell.') from e\n"
    "print(f'Hugging Face: linked as {_who}, Gemma access OK')\n"
    "import torch, transformers\n"
    "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
    "tok = AutoTokenizer.from_pretrained(ab.GS2_MODEL, token=HF_TOKEN)\n"
    "# fp32 throughout: the model is 270M (~1.1 GB), and the free-tier T4\n"
    "# has no bf16 tensor cores; fp32 avoids both the slow-kernel path\n"
    "# and any precision loss when the numpy SAE splice is cast back in.\n"
    "try:\n"
    "    model = AutoModelForCausalLM.from_pretrained(\n"
    "        ab.GS2_MODEL, token=HF_TOKEN, dtype=torch.float32,\n"
    "        device_map='auto')\n"
    "except TypeError:   # transformers < 4.56 uses torch_dtype\n"
    "    model = AutoModelForCausalLM.from_pretrained(\n"
    "        ab.GS2_MODEL, token=HF_TOKEN, torch_dtype=torch.float32,\n"
    "        device_map='auto')\n"
    "model.eval()\n"
    "print(f'transformers {transformers.__version__} | torch {torch.__version__}')\n"
    "print(f'{ab.GS2_MODEL} on {model.device}, '\n"
    "      f'{sum(p.numel() for p in model.parameters())/1e6:.0f}M params')\n",
    tags=GATE_TAG))

cells2.append(md(r"""### C.1 The absorption probe

Three sentence sets: **cats** (child), **other animals** (parent without
the child), **no animals** (control). The toy's prediction, written as a
falsifiable claim before running:

> On *other-animal* tokens, latent 3208 fires well above its threshold.
> On *cat* tokens it fires substantially less, while latent 8113 fires
> strongly, even though a cat is an animal and an "animal names" latent
> *should* fire.

If 3208 fires equally on both, the prediction is wrong and Matryoshka
training has beaten absorption for this pair, which is also worth knowing. Either
way you learn something a dashboard cannot show. **This is a two-latent
spot check, not the paper-grade measurement:** Chanin et al. quantify
absorption across hundreds of first-letter features with probes; we are
reproducing the *shape* of their finding on one concept pair.

The toy's recall numbers cannot be computed here: they need a label for
every input, and a real model gives none. The probe below replaces them
with a handful of sentences whose content we wrote ourselves."""))

cells2.append(code(
    "PARENT, CHILD = 3208, 8113   # 'animal names' / 'cats', from stage B\n"
    "CAT_S = ['The cat curled up on the windowsill and purred.',\n"
    "         \"My neighbour's kitten chased a feather across the room.\",\n"
    "         'A tabby cat stalked the sparrows in the garden.',\n"
    "         'The vet said our cat needs a dental check.']\n"
    "ANIMAL_S = ['The elephant herd crossed the river at dawn.',\n"
    "            'A lone wolf howled somewhere in the hills.',\n"
    "            'The farmer keeps goats, chickens and a donkey.',\n"
    "            'Dolphins were leaping beside the ferry.']\n"
    "CONTROL_S = ['The committee approved the budget after a long debate.',\n"
    "             'Rainfall this quarter exceeded the seasonal average.',\n"
    "             'The bridge was repainted over the weekend.',\n"
    "             'She compiled the quarterly sales figures.']\n"
    "\n"
    "def probe(latents, texts):\n"
    "    \"\"\"Max activation of each latent on each text (BOS excluded --\n"
    "    BOS activations are outliers on most SAEs).\"\"\"\n"
    "    rows = []\n"
    "    for toks, acts in ab.collect_resid(model, tok, texts):\n"
    "        f = sae.encode(acts[1:])\n"
    "        rows.append([float(f[:, i].max()) for i in latents])\n"
    "    return np.array(rows)\n"
    "\n"
    "for name, texts in (('cats', CAT_S), ('other animals', ANIMAL_S),\n"
    "                    ('control', CONTROL_S)):\n"
    "    r = probe([PARENT, CHILD], texts)\n"
    "    print(f'{name:14s} latent3208(animal) {np.round(r[:, 0], 1)}   '\n"
    "          f'latent8113(cats) {np.round(r[:, 1], 1)}')\n"
    "print(f'\\nJumpReLU threshold: 3208 -> {float(params[\"threshold\"][PARENT]):.0f}, '\n"
    "      f'8113 -> {float(params[\"threshold\"][CHILD]):.0f}')\n",
    tags=GATE_TAG))

cells2.append(md(r"""**Shipped result:** @GPROBE@"""))

cells2.append(md(r"""### C.2 Delta-loss: did the SAE keep what the model uses?

Fraction-of-variance metrics ask whether the reconstruction is *close*.
The model may not care about the directions you got wrong, or may care
enormously. **Delta-loss** answers the question that matters: splice
$\hat x$ in place of $x$ at layer 9 (BOS position excluded, as in C.1) and
measure how much the model's own next-token cross-entropy rises. Whatever
the number, remember the toy's section 6: a good delta-loss is necessary
for trusting the dictionary and still says nothing about whether
individual latents mean what their dashboards suggest."""))

cells2.append(code(
    "PARA = ('The market reopened on Monday after the storm. Vendors '\n"
    "        'stacked tomatoes and maize under repaired awnings, and by '\n"
    "        'noon the alleys smelled of grilled fish. A council worker '\n"
    "        'counted stalls for the relief ledger while children raced '\n"
    "        'bottle tops along the drain covers.')\n"
    "base_ce, sae_ce = ab.delta_loss(model, tok, PARA, sae)\n"
    "print(f'base CE {base_ce:.3f}  ->  spliced CE {sae_ce:.3f}   '\n"
    "      f'(delta = {sae_ce - base_ce:+.3f} nats/token)')\n",
    tags=GATE_TAG))

cells2.append(md(r"""**Shipped result:** @GDELTA@"""))

# ---- Stage D ----

cells2.append(md(r"""## D. Steering (gated): write access to the residual stream

Add $\alpha \cdot a_{max} \cdot d_i$ to the layer-9 residual stream, at
every position, prompt included (the standard steering setup), where
$d_i$ is the latent's **decoder row** (unit norm) and $a_{max}$ its
maximum observed activation, so $\alpha$ means the same thing for every
latent. Steering target: latent **8484** ("cooking", max act @F8484MAX@),
deliberately innocuous.

**Two honesty boxes before you run:**

* *Expect fragility.* Many latents will not steer cleanly at any $\alpha$
  you try: topic drift, repetition, or nothing; we have not measured a
  success-rate distribution over the dictionary, and AxBench (below)
  suggests you should not expect one to be flattering. That fragility is
  data, not failure.
* *Steering with SAE latents is CONTESTED at the frontier:* AxBench (Wu et
  al., ICML 2025; read the full title: "Steering LLMs? Even Simple
  Baselines Outperform Sparse Autoencoders") finds prompting and finetuned
  baselines beat SAE steering at scale, and Kantamneni et al. (ICML 2025)
  find SAE probes do not consistently beat simple baselines across data
  scarcity, class imbalance, label noise and covariate shift. Steering
  appears in this lab for two reasons: it is the causal check that a
  "read" means anything, and it is where the encoder/decoder distinction
  becomes observable. Neither reason survives presenting it as a control
  method of choice."""))

cells2.append(solution_code(
    "STEER = 8484                       # 'cooking' (alt, also screened: 1510)\n"
    "direction = params['w_dec'][STEER]           # unit decoder row\n"
    "a_max = float(REFS[str(STEER)]['max_act'])   # shipped refs; offline-safe\n"
    "prompt = tok.apply_chat_template(\n"
    "    [{'role': 'user', 'content': 'Tell me about your weekend plans.'}],\n"
    "    tokenize=False, add_generation_prompt=True)\n"
    "for alpha in (0, 2, 5, 10):\n"
    "    out = ab.steered_generate(model, tok, prompt, direction, alpha,\n"
    "                              a_max, max_new_tokens=45)\n"
    "    print(f'--- alpha = {alpha} ---')\n"
    "    print(out.strip()[:400], '\\n')\n",
    "STEER = 8484                       # 'cooking' (alt, also screened: 1510)\n"
    "direction = params['w_dec'][STEER]           # unit decoder row\n"
    "a_max = float(REFS[str(STEER)]['max_act'])   # shipped refs; offline-safe\n"
    "prompt = tok.apply_chat_template(\n"
    "    [{'role': 'user', 'content': 'Tell me about your weekend plans.'}],\n"
    "    tokenize=False, add_generation_prompt=True)\n"
    "# YOUR CODE HERE: loop alpha over (0, 2, 5, 10) and print\n"
    "# ab.steered_generate(model, tok, prompt, direction, alpha, a_max)\n"
    "raise NotImplementedError\n",
    tags=GATE_TAG))

cells2.append(code(
    "# The control worth running: steer with the ENCODER row instead.\n"
    "# Same latent, same alpha, different vector.\n"
    "enc_dir = params['w_enc'][:, STEER]\n"
    "enc_dir = enc_dir / np.linalg.norm(enc_dir)\n"
    "cos_ed = float(enc_dir @ direction)\n"
    "print(f'cos(encoder dir, decoder dir) for latent {STEER}: {cos_ed:.3f}\\n')\n"
    "out_dec = ab.steered_generate(model, tok, prompt, direction, 5, a_max, max_new_tokens=45)\n"
    "out_enc = ab.steered_generate(model, tok, prompt, enc_dir, 5, a_max, max_new_tokens=45)\n"
    "print('decoder-steered:', out_dec.strip()[:300], '\\n')\n"
    "print('encoder-steered:', out_enc.strip()[:300])\n",
    tags=GATE_TAG))

cells2.append(md(r"""**Shipped result:** @GSTEER@

The decoder row is what reconstruction adds to the stream, so it is what
downstream layers read; the encoder row is a detector shaped by 16k
interference terms. Stage A measured their geometric disagreement (median
cosine @COSMED@); what that disagreement does to generations is the
question this cell answers: run it, or read the shipped result above."""))

# ---- Stage E ----

cells2.append(md(r"""## E. The falsification protocol (the actual deliverable)

Everything above was rehearsal for this. Pick a latent and try to prove
your own reading of it wrong:

1. **Pick** a latent: one of the shipped candidates (1510 "weather and
   climate", 525 "list items", 12147 "what questions"), or find your own
   via Neuronpedia search. If you pick your own, keep the target
   innocuous (a topic, a register, a format; the protocol is the
   lesson, the payload is not), and remember dashboards render
   unscreened corpus text.
2. **Hypothesise** from its dashboard, in one falsifiable sentence:
   "fires on ___ whenever ___".
3. **Derive three predictions**, including at least one where the concept
   is present in an UNUSUAL surface form (the toy says: that is where
   absorption-style failures hide) and one where surface form is present
   but the concept is absent. A probe that would merely *confirm* your
   hypothesis does not count as one of the three; the worksheet's
   section D2 works through the confirm-vs-attack distinction with an
   answer key.
4. **Test**: with the harness below, or with zero code in Neuronpedia's
   dashboard test box (type text, see activations). Fix the rule before
   you look. A latent *fires* on a text when its peak activation is above
   its threshold. The harness also prints *where* the peak is: a latent
   that clears its threshold on a token unrelated to your concept counts
   against the hypothesis even though it fired. Say in your report which
   of the two you relied on.
5. **Report** whichever happens: `latent N: hypothesis; counterexample
   found: <text, expected, observed>` or `hypothesis survived n=__
   attempts`; survival after honest attempts is a real (weaker) result.

A refuted interpretation here is a *success*: it is the measurement
dashboards cannot give you, and it is the skill the interpretability
literature currently runs on."""))

cells2.append(code(
    "def test_hypothesis(latent, texts):\n"
    "    \"\"\"Per-text max activation of `latent` (BOS excluded), vs its\n"
    "    JumpReLU threshold; 'fires' means above threshold.\"\"\"\n"
    "    thr = float(params['threshold'][latent])\n"
    "    for toks, acts in ab.collect_resid(model, tok, texts):\n"
    "        f = sae.encode(acts[1:])\n"
    "        peak = float(f[:, latent].max())\n"
    "        if peak > 0:\n"
    "            j = int(f[:, latent].argmax()) + 1\n"
    "            where = f'peak at {toks[j]!r}'\n"
    "        else:\n"
    "            where = 'no position above threshold'\n"
    "        mark = 'FIRES ' if peak > 0 else 'silent'\n"
    "        print(f'{mark} {peak:8.1f} (thr {thr:.0f})  {where}: '\n"
    "              f'{\"\".join(toks[1:])[:70]!r}')\n"
    "\n"
    "# Worked example: latent 1510 ('weather and climate', fires on\n"
    "# @F1510FNZ@ of tokens). Hypothesis: fires on weather words whenever\n"
    "# actual weather is being discussed.\n"
    "test_hypothesis(1510, [\n"
    "    'The forecast says heavy rain tomorrow.',      # canonical: should fire\n"
    "    'It was 34 degrees and humid in Lagos.',       # weather, no marquee weather-word\n"
    "    'A storm of criticism followed the decision.', # weather WORD, no weather\n"
    "    'The committee approved the budget.',          # control\n"
    "])\n",
    tags=GATE_TAG))

cells2.append(md(r"""**Shipped worked example:** @GFALSIF@

*(No-code route: open
`neuronpedia.org/gemma-3-270m-it/9-gemmascope-2-res-16k/1510`, use the
test box, and run the same four sentences.)*"""))

cells2.append(md(r"""## What you now know how to do

* Read a production SAE's geometry from its raw weights, and say why the
  encoder and decoder rows of the same latent are different objects
  (median cosine @COSMED@ here).
* Demand the numbers a dashboard does not show: dead-latent fractions,
  thresholds, delta-loss, and above all *behaviour on text chosen to hurt
  the hypothesis*.
* Recognise absorption as a live possibility behind any clean-looking
  latent: you watched the objective produce it in the toy, and you
  tested a real parent/child pair for it here.
* State the honest status of SAE steering and probing in 2026: mechanism
  demonstrated, utility contested (AxBench; Kantamneni et al.), and the
  mitigation status of absorption: reduced by Matryoshka training, not
  gone.

That combination (mechanism + measurement + the field's own
counter-evidence) is the point of the whole lab."""))

cells2.append(facilitator_md(
    "## Facilitator notes (not student-facing)\n\n"
    "**Gated-run status:** @GSTATUS@. The shipped numbers in the prose come "
    "from precomputed/gated_runs.json; regenerate by running THIS solutions "
    "notebook top-to-bottom on a Colab T4 with HF_TOKEN set; the harvest "
    "cell below writes the file, then rebuild the pair "
    "(python3 build_feature_absorption.py) so the prose picks the "
    "numbers up.\n\n"
    "**Delivery risks, in order:** (1) HF token friction: budget 10 min at "
    "the start, have learners do the licence click BEFORE the session; the "
    "no-token path (stages A, B, E-via-Neuronpedia) is a full session on its "
    "own, so nobody is blocked. The two failure modes observed in the "
    "verification run: a Colab secret added under a different Google account "
    "or without the per-notebook access toggle (fix: the login() fallback "
    "cell), and a 403 GatedRepoError from a token whose HF account never "
    "clicked Agree on the model page (the load cell names the logged-in "
    "account so learners can tell which account needs the click). "
    "(2) Steering quality varies by latent and "
    "alpha; if 8484 underwhelms live, fall back to the shipped outputs and "
    "have learners tune alpha as the exercise. (3) The probe in C.1 is a "
    "spot check on one concept pair; do not let the room generalise from "
    "one pair to 'Gemma Scope 2 is broken/fine'; the toy carries the "
    "mechanism, C.1 carries one real-world data point. (4) Stage E lets "
    "learners search Neuronpedia freely, and dashboards render unscreened "
    "chat-corpus text: say up front that steering/falsification targets "
    "stay innocuous, preview any latent before projecting it, and redirect "
    "rather than debate if someone reaches for a harmful one.\n\n"
    "**Timing (budget 2-2.5 h):** A+B about 40 min; C 25 min (model "
    "download included); D 20 min; E 30+ min (the deliverable; protect "
    "it); plus the 10 min token friction above. Wall-clock anchors: "
    "@GWALL@\n"))

cells2.append(facilitator_code(
    "# HARVEST (facilitator, T4): write precomputed/gated_runs.json from\n"
    "# the objects computed above, for the builder to interpolate. Run\n"
    "# after C-E completed. Then copy the file back into the repo.\n"
    "import json, pathlib, datetime\n"
    "r_cat = probe([PARENT, CHILD], CAT_S)\n"
    "r_ani = probe([PARENT, CHILD], ANIMAL_S)\n"
    "r_ctl = probe([PARENT, CHILD], CONTROL_S)\n"
    "harvest = {\n"
    "    'status': 'measured',\n"
    "    'date': datetime.date.today().isoformat(),\n"
    "    'runtime': 'Colab T4' if GPU else 'CPU',\n"
    "    'probe_raw': {'cats': r_cat.tolist(), 'animals': r_ani.tolist(),\n"
    "                  'control': r_ctl.tolist()},\n"
    "    'delta_loss': {'base': base_ce, 'spliced': sae_ce},\n"
    "    'steer_cos_enc_dec': cos_ed,\n"
    "    # EDIT the four notes below to describe what actually happened,\n"
    "    # then rebuild. Numbers stay in the raw fields above.\n"
    "    'probe_note': 'EDIT ME after inspecting the C.1 table.',\n"
    "    'delta_loss_note': f'base {base_ce:.2f} -> spliced {sae_ce:.2f} '\n"
    "                       f'({sae_ce - base_ce:+.2f} nats/token) on the C.2 paragraph.',\n"
    "    'steer_note': 'EDIT ME: which alphas steered cleanly; what encoder-steering did.',\n"
    "    'falsif_note': 'EDIT ME: outcome of the latent-12147 worked example.',\n"
    "    'wallclock_note': 'EDIT ME: minutes for C, D, E on this runtime.',\n"
    "}\n"
    "pathlib.Path('precomputed').mkdir(exist_ok=True)\n"
    "pathlib.Path('precomputed/gated_runs.json').write_text(json.dumps(harvest, indent=1))\n"
    "print('written precomputed/gated_runs.json; edit the EDIT ME notes, '\n"
    "      'copy back into the repo, and rerun the builder')\n"
    "try:\n"
    "    from google.colab import files  # type: ignore\n"
    "    files.download('precomputed/gated_runs.json')\n"
    "except Exception:\n"
    "    pass\n",
    tags=GATE_TAG))


# ----------------------------------------------------------------
# Pass 2: stream-execute pair 1's own cells for the training tokens
# ----------------------------------------------------------------

def compute_stream_tokens(cell_specs, ns_out=None):
    """Execute pair 1's code cells in order (shared namespace, fixed seed)
    and read the objects they leave behind. Skips the embed cell and
    plotting cells (neither consumes randomness). ns_out, if given,
    receives the namespace (the --slide-data mode reads it)."""
    ns = {"np": np, "ab": ab}
    for spec in cell_specs:
        if spec["kind"] != "code":
            continue
        src = spec["source"]
        if "ABSORB_SRC" in src or "plt." in src:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            exec(src, ns)  # noqa: S102 (the notebook's own cells)
    if ns_out is not None:
        ns_out.update(ns)
    rv, rm = ns["rep_v"], ns["rep_m"]
    import torch
    fmt = lambda x: f"{x:.2f}"
    return {
        "@TORCHV@": torch.__version__,
        "@ACTMEDV@": fmt(rv["median_act_alone"]),
        "@RALONE@": fmt(rv["recall_alone"]),
        "@RCHILDLIST@": "[" + ", ".join(fmt(x) for x in rv["recall_child"]) + "]",
        "@MINCHILD@": fmt(rv["min_child"]),
        "@MEANCHILD@": fmt(rv["mean_child"]),
        "@ABSLIST@": "[" + ", ".join(fmt(x) for x in rv["absorbed_cos"]) + "]",
        "@SHARELIST@": "[" + ", ".join(fmt(x) for x in rv["share_child"]) + "]",
        "@DASH@": f"{rv['dashboard_child_frac']:.0%}",
        "@MATALONE@": fmt(rm["recall_alone"]),
        "@MATMEAN@": fmt(rm["mean_child"]),
        "@MATMIN@": fmt(rm["min_child"]),
        "@L0V@": f"{ns['l0_v']:.1f}", "@MSEV@": f"{ns['mse_v']:.3f}",
        "@L0M@": f"{ns['l0_m']:.1f}", "@MSEM@": f"{ns['mse_m']:.3f}",
    }


def apply_tokens(cells, tokens):
    for spec in cells:
        for key, val in tokens.items():
            spec["source"] = spec["source"].replace(key, val)
            if isinstance(spec["student"], str):
                spec["student"] = spec["student"].replace(key, val)
    leftover = set()
    for spec in cells:
        leftover |= set(re.findall(r"@[A-Z0-9]+@", spec["source"]))
    assert not leftover, f"unresolved tokens: {leftover}"


# ----------------------------------------------------------------
# Slide data (--slide-data): every number the slide deck prints
# ----------------------------------------------------------------

SLIDE_INPUTS = ("absorb.py", "build_feature_absorption.py", "nb_build.py",
                "precomputed/stage_ab_stats.json", "precomputed/gated_runs.json",
                "precomputed/neuronpedia_refs.json",
                "absorption_toy_solutions.ipynb", "absorption_gemmascope_solutions.ipynb")


def _sha(rel):
    return hashlib.sha256((HERE / rel).read_bytes()).hexdigest()


def _code_only(src):
    """absorb.py as code: its AST with every docstring removed."""
    import ast
    tree = ast.parse(src)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


EMBED = "ABSORB_SRC = r" + "'" * 3


def same_notebook(rebuilt, shipped):
    """True when a fresh build matches a shipped notebook byte for byte,
    except the embedded copy of absorb.py, which must match it as code
    (the shipped notebooks embed a copy whose docstrings predate later
    wording fixes; docstrings are never executed)."""
    if rebuilt.read_bytes() == shipped.read_bytes():
        return True

    def split(path):
        nb = json.loads(path.read_text(encoding="utf-8"))
        emb = None
        for c in nb["cells"]:
            # compare text, not how it is split into lines (an in-place
            # edit can leave a trailing "" element with identical text)
            c["source"] = src = "".join(c["source"])
            if EMBED in src:
                emb = src.split(EMBED, 1)[1].split("'" * 3 + "\n", 1)[0]
                c["source"] = "<embedded absorb.py>"
        return json.dumps(nb, sort_keys=True, ensure_ascii=False), emb

    (a, ea), (b, eb) = split(rebuilt), split(shipped)
    return a == b and ea is not None and eb is not None \
        and _code_only(ea) == _code_only(eb)


def slide_values(ns):
    """(macros, tables) for slides/slide-data.tex, all computed, none typed."""
    def f2(x):
        return f"{x:.2f}"

    def pct(x, fmt=".0%"):
        return f"{x:{fmt}}".rstrip("%")

    rv, rm = ns["rep_v"], ns["rep_m"]
    A = ns["A_test"]
    nc = ab.TOY["n_children"]
    parent_on = A[:, 0] > 0
    child_any = A[:, 1:1 + nc].sum(1) > 0
    base = float((parent_on & child_any).sum() / parent_on.sum())
    dash = rv["dashboard_child_frac"]
    g = GATED
    pr = g["probe_raw"]
    th = pr["thresholds"]

    def fired(rows, j):
        return sum(1 for r in rows if r[j] > 0)

    n_child_latent = sum(fired(pr[k], 1) for k in ("cats", "animals", "control"))
    ctrl = [r[0] for r in pr["control"] if r[0] > 0]
    fz = g["falsif_raw"]
    st = STATS
    v = {
        "seed": f"{ab.RNG_SEED}",
        "toyd": f"{ab.TOY['d']}", "toymfeat": f"{ab.TOY['m']}",
        "toylatents": f"{ab.TOY['m_sae']}", "toylam": f"{ab.TOY['lam']}",
        "toyepochs": f"{ab.TOY['epochs']}", "nchildren": f"{nc}",
        "nbackground": f"{ab.TOY['m'] - 1 - nc}",
        "meancos": f2(ab.mean_abs_cos(ab.TOY["d"])),
        "ralone": f2(rv["recall_alone"]),
        "meanchild": f2(rv["mean_child"]), "minchild": f2(rv["min_child"]),
        "matalone": f2(rm["recall_alone"]),
        "matmean": f2(rm["mean_child"]), "matmin": f2(rm["min_child"]),
        "abscosmin": f2(min(rv["absorbed_cos"])), "abscosmax": f2(max(rv["absorbed_cos"])),
        "mergecos": f2(1 / math.sqrt(2)),
        "baserate": pct(base), "dash": pct(dash), "depletion": f"{base / dash:.0f}",
        "lzerov": f"{ns['l0_v']:.1f}", "msev": f"{ns['mse_v']:.3f}",
        "lzerom": f"{ns['l0_m']:.1f}", "msem": f"{ns['mse_m']:.3f}",
        "nlat": f"{st['n_latents']:,}".replace(",", "{,}"), "din": f"{st['d_in']}",
        "dead": pct(st["dead_frac_1e6"], ".1%"),
        "cosmed": f2(st["enc_dec_cos_median"]), "cosmax": f2(st["enc_dec_cos_max"]),
        "cosfive": f2(st["enc_dec_cos_p5"]), "cosninetyfive": f2(st["enc_dec_cos_p95"]),
        "frachalf": pct(st["enc_dec_frac_below_05"]),
        "freqkb": f"{st['n_latents'] * 8 // 1024}",
        "statsdate": st["retrieved"], "gdate": g["date"],
        "dlbase": f2(g["delta_loss"]["base"]), "dlspliced": f2(g["delta_loss"]["spliced"]),
        "dlinc": f2(g["delta_loss"]["spliced"] - g["delta_loss"]["base"]),
        "thparent": f"{th['3208']:.0f}", "thchild": f"{th['8113']:.0f}",
        "animalsfired": f"{fired(pr['animals'], 0)}", "animalsn": f"{len(pr['animals'])}",
        "catsfired": f"{fired(pr['cats'], 0)}", "catsn": f"{len(pr['cats'])}",
        "childfired": f"{n_child_latent}",
        "probesn": f"{sum(len(pr[k]) for k in ('cats', 'animals', 'control'))}",
        "ctrlfired": f"{len(ctrl)}", "ctrln": f"{len(pr['control'])}",
        "ctrlact": f"{ctrl[0]:.0f}" if ctrl else "0",
        "steercos": f2(g["steer_cos_enc_dec"]),
        "falsiflatent": f"{fz['latent']}", "falsifth": f"{fz['threshold']:.0f}",
        "falsifn": f"{len(fz['peaks'])}",
    }
    # steering strengths, read from the measured run's own keys: the one
    # that steers cleanly (alphaN) and the pair that collapses (alphaN_M)
    so = g["steer_outputs"]
    ok = [k for k in so if re.fullmatch(r"alpha[1-9][0-9]*", k)]
    bad = [k for k in so if re.fullmatch(r"alpha[0-9]+_[0-9]+", k)]
    assert len(ok) == 1 and len(bad) == 1, (ok, bad)
    v["alphaok"] = ok[0][5:]
    v["alphabadlo"], v["alphabadhi"] = bad[0][5:].split("_")
    for i, x in enumerate(rv["recall_child"]):
        v["rchild" + "ABCD"[i]] = f2(x)
    for i, x in enumerate(rm["recall_child"]):
        v["matchild" + "ABCD"[i]] = f2(x)
    for i, x in enumerate(rv["absorbed_cos"]):
        v["abscos" + "ABCD"[i]] = f2(x)
    # file sizes are stated in the Gemma notebook's own prose (section A)
    gem = (HERE / "absorption_gemmascope_solutions.ipynb").read_text(encoding="utf-8")
    for key, txt in (("paramsmb", "84"), ("examplesmb", "816")):
        assert f"{txt} MB" in gem, f"'{txt} MB' is no longer in the Gemma notebook"
        v[key] = txt
    tables = {
        "ectoyrecall": ["child vanilla matryoshka"] + [
            f"{i + 1} {rv['recall_child'][i]:.4f} {rm['recall_child'][i]:.4f}" for i in range(nc)],
        "ecsweep": ["lam lzero mse meanchild"] + [
            f"{lam} {l0:.4f} {mse:.5f} {mc:.4f}" for lam, l0, mse, mc in ns["sweep"]],
        "eccoshist": ["left right count"] + [
            f"{a:.4f} {b:.4f} {c}" for a, b, c in zip(st["enc_dec_hist_edges"][:-1],
                                                    st["enc_dec_hist_edges"][1:],
                                                    st["enc_dec_hist_counts"])],
    }
    return v, tables


def check_slide_values(v, nb_text):
    """The slides must quote what the notebook says: every toy number the
    notebook prose prints is checked against it here."""
    flat = re.sub(r"\s+", " ", nb_text)
    want = [f"**{v['ralone']}**",
            "**[" + ", ".join(v["rchild" + c] for c in "ABCD") + "]**",
            "**[" + ", ".join(v["abscos" + c] for c in "ABCD") + "]**",
            f"**{v['meanchild']} → {v['matmean']}**", f"**{v['matmin']}**",
            f"**{v['msev']} → {v['msem']}**",
            f"**{v['baserate']}%**", f"**{v['dash']}%**",
            f"~{v['depletion']}$\\times$"]
    missing = [w for w in want if w not in flat]
    assert not missing, f"slide values not found in the toy notebook: {missing}"


def write_slide_data(ns):
    v, tables = slide_values(ns)
    toy = json.loads((HERE / "absorption_toy_solutions.ipynb").read_text(encoding="utf-8"))
    check_slide_values(v, "\n".join("".join(c["source"]) for c in toy["cells"]))
    lines = ["% slide-data.tex: GENERATED by build_feature_absorption.py --slide-data.",
             "% Never edit by hand. Every number the slides print comes from here.",
             "% Toy values: the notebook's own cells, executed at the canonical seed;",
             "% real-SAE and gated values: precomputed/*.json. Inputs (sha256):"]
    lines += [f"% input {_sha(r)} {r}" for r in SLIDE_INPUTS]
    lines += [f"\\ecdef{{{k}}}{{{v[k]}}}" for k in sorted(v)]
    for name, rows in tables.items():
        lines.append("\\pgfplotstableread{")
        lines += rows
        lines.append(f"}}\\{name}")
    out = HERE / "slides" / "slide-data.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(HERE)} ({len(v)} values, {len(tables)} tables)")


if __name__ == "__main__":
    SLIDES = "--slide-data" in sys.argv[1:]
    OUT = Path(tempfile.mkdtemp(prefix="absorption-rebuild-")) if SLIDES else HERE
    print("stream-executing pair 1 (trains the toy SAEs; ~1 min) ...")
    NS = {}
    ALL = {**TOKENS, **compute_stream_tokens(cells1, ns_out=NS)}
    apply_tokens(cells1, ALL)
    apply_tokens(cells2, ALL)

    p1 = build_pair(
        cells1, out_dir=OUT, slug="absorption_toy",
        title="A latent that lies: feature absorption in a 16-dimensional toy",
        runtime="cpu",
        source_note="build_feature_absorption.py (NeurIPS 2026 "
                    "Education Track)",
        build_date=BUILD_DATE,
        builder_script="build_feature_absorption.py",
        banner_extra="Part 1 of 2 (CPU). Companion: absorption_gemmascope_*.ipynb.")
    p2 = build_pair(
        cells2, out_dir=OUT, slug="absorption_gemmascope",
        title="A latent that lies, at scale: absorption and steering in "
              "Gemma Scope 2",
        runtime="t4",
        source_note="build_feature_absorption.py (NeurIPS 2026 "
                    "Education Track)",
        build_date=BUILD_DATE,
        builder_script="build_feature_absorption.py",
        banner_extra="Part 2 of 2 (T4 for stages C-E; A-B run on CPU). "
                     "Companion: absorption_toy_*.ipynb.")
    if SLIDES:
        drift = [Path(p).name for p in (*p1, *p2)
                 if not same_notebook(Path(p), HERE / Path(p).name)]
        if drift:
            sys.exit("STOP: a fresh build differs from the shipped notebooks "
                     f"{drift} (rebuilt copies in {OUT}); resolve that first. "
                     "Nothing was written.")
        print("fresh build matches the 4 shipped notebooks "
              "(embedded absorb.py: same code)")
        write_slide_data(NS)
        sys.exit(0)

    for p in (*p1, *p2):
        print("wrote", p)

    print("\nKEY NUMBERS (the slides read slides/slide-data.tex; "
          "refresh it with --slide-data):")
    for k in ("@RALONE@", "@RCHILDLIST@", "@MEANCHILD@", "@MATMEAN@",
              "@MATMIN@", "@MATALONE@", "@ABSLIST@", "@DASH@", "@L0V@",
              "@MSEV@", "@L0M@", "@MSEM@", "@COSMED@", "@COSMAX@",
              "@COSP95@", "@FRAC05@", "@DEAD6@"):
        print(f"  {k:14s} {ALL[k]}")
