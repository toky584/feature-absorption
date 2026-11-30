# A Latent That Lies

Teaching materials for **feature absorption**: the failure mode where a
sparse autoencoder's sparsity objective *pays* the dictionary to hide a
parent concept inside its child latents, so the general latent goes silent
exactly where a child is present (while its top-activation dashboard stays
spotless) and the child latent inherits the parent's direction, so its causal
footprint exceeds its label. Learners produce the failure on purpose in a 16-dimensional
toy, measure it, train the mitigation that Gemma Scope 2 ships (Matryoshka
SAEs), see why the standard metrics cannot detect any of it, and then apply
the discipline that does, falsifying their own feature interpretations,
on a real production SAE. Absorption in current releases is best described
as **partially addressed and measurable**, not solved: the lab measures
both the failure and the mitigation's limits.

Accepted at the NeurIPS 2026 Education Track (Sydney, 7 December 2026).
Paper: https://openreview.net/forum?id=b4OWft6jj5.
Repository: https://github.com/toky584/feature-absorption.

## Open in Colab

Each notebook is self-contained (it carries its own copy of `absorb.py`), so
it runs straight from the link with nothing to upload.

| Notebook | What it is | Runtime | |
|---|---|---|---|
| `absorption_toy_student.ipynb` | CPU toy lab, learner copy (start here) | CPU, minutes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/toky584/feature-absorption/blob/main/absorption_toy_student.ipynb) |
| `absorption_toy_solutions.ipynb` | CPU toy lab, solutions and facilitator notes | CPU, minutes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/toky584/feature-absorption/blob/main/absorption_toy_solutions.ipynb) |
| `absorption_gemmascope_student.ipynb` | Gemma Scope 2 lab, learner copy | CPU for stages A-B; free T4 for C-E | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/toky584/feature-absorption/blob/main/absorption_gemmascope_student.ipynb) |
| `absorption_gemmascope_solutions.ipynb` | Gemma Scope 2 lab, solutions and facilitator notes | CPU for stages A-B; free T4 for C-E | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/toky584/feature-absorption/blob/main/absorption_gemmascope_solutions.ipynb) |

## Compute and access, up front

**The toy: free Colab CPU (or any laptop), minutes, no downloads, no
accounts.** **The real SAE: no account either**: the Gemma Scope 2 SAE
weights are ungated and CC BY 4.0 (84 MB, downloaded on first run; not
included in this ZIP). **Only the optional model-in-the-loop stages**
(activations on your own text, delta-loss, steering, the live
falsification harness) **need a free Hugging Face account** with the Gemma
licence accepted and a free Colab T4. Their results ship in
`precomputed/gated_runs.json`, measured on a Colab T4 (fp32) on 2026-08-21
and quoted in the notebooks' "Shipped result" lines, and the
no-account stages (A, B, and the browser route of E) are a complete
session on their own. Python 3.9+, numpy, torch, matplotlib (all
preinstalled on Colab).

**Linking your Hugging Face token** (one-time, ~3 min, needed only for
stages C-E in code):

1. Accept the Gemma licence at https://huggingface.co/google/gemma-3-270m-it
   ("Agree and access repository"). The licence is per HF account.
2. Create a READ token under huggingface.co > Settings > Access Tokens.
3. Link it to the Colab runtime, either as the secret `HF_TOKEN` (key icon
   in the notebook's left sidebar; name exactly `HF_TOKEN`, "Notebook
   access" toggled ON for that notebook) or via the notebook's optional
   `huggingface_hub.login()` fallback cell, pasting the token into its
   widget. The gemmascope notebook checks the credentials and names the
   logged-in account before loading, so a licence accepted on the wrong
   account is caught with a clear message instead of a bare 403.

## Audience and routes

| Route | Who | Time | Materials |
|---|---|---|---|
| Core lab | advanced undergraduate | 2 h | pre-reading + slides (every term is defined on the slide where it first appears and in the glossary, slide 22), then the `absorption_toy` notebook, or the worksheet (60-75 min, no computer needed) |
| Extension | graduate | 2-2.5 h | `absorption_gemmascope` notebook stages A-E |

Accessibility: figures use a colourblind-safe palette with a redundant
non-colour channel and print legibly in grayscale; the worksheet is a
complete no-computer session with a separately compiled facilitator key.

## Pre-reading (assigned, not re-taught)

Two free interactive explainers, from Google DeepMind's interpretability
team and from Google PAIR, cover what SAEs are and how to browse them;
we deliberately spend our budget elsewhere:

* Neuronpedia's Gemma Scope tour: https://www.neuronpedia.org/gemma-scope
* Google PAIR, *Mapping LLMs with Sparse Autoencoders*:
  https://pair.withgoogle.com/explorables/sae/
* (SAE *training* in depth: ARENA section 1.5.4, *Toy Models of
  Superposition and Sparse Autoencoders*, is the thorough version of what
  our toy notebook compresses into one screen:
  https://learn.arena.education/chapter1_transformer_interp/34_superposition/)

All three links were opened on 2026-11-23. The slides no longer rely on
the pre-reading: slides 4 to 7 give the background a learner needs
(directions, the sparse autoencoder, the dashboard, the sparsity price).

What this lab adds that none of those cover: a measured failure mode
(absorption), the geometry that produces it, the shipping mitigation and
its limits, and the falsification protocol.

## Contents

| File | What it is |
|---|---|
| `absorption_toy_student.ipynb` | the CPU toy lab (distribute this one) |
| `absorption_toy_solutions.ipynb` | full solutions + facilitator notes (do not distribute) |
| `absorption_gemmascope_student.ipynb` | the Gemma Scope 2 lab (distribute this one) |
| `absorption_gemmascope_solutions.ipynb` | full solutions + facilitator notes + the T4 harvest cell (do not distribute) |
| `absorb.py` | single-file teaching module: the toy, the SAE trainers, the absorption metrics, a ~30-line safetensors reader with HTTP-Range single-tensor fetch, Neuronpedia dashboards, steering hooks; written to be read |
| `test_absorb.py` | hand-derived pinned values + behavioural bounds on the canonical toy run (the script counts and prints its own assertion tally) |
| `build_feature_absorption.py` + `nb_build.py` | the builder: all four notebooks from one source; every quoted number computed at build time from the notebooks' own cells |
| `precomputed/` | the no-GPU path: real-SAE weight statistics, candidate-latent labels and stats (`neuronpedia_refs.json`, deliberately no corpus text), gated-run results measured on a Colab T4 (fp32) on 2026-08-21, and the script that regenerates them |
| `figures/` | mechanism schematic, measured toy results, the real encoder/decoder cosine histogram + generating script |
| `worksheet/worksheet.pdf` | pen-and-paper session, learner copy (source: `worksheet.tex`) |
| `worksheet/worksheet-key.pdf` | the facilitator answer key, compiled separately so it is never bound into the learner copy |
| `slides/slides.pdf` | 23-slide deck, revised after review: one idea per slide, drawn pictures of the mechanism, a glossary and clickable reading links (source: `slides.tex`; its numbers come from the generated `slide-data.tex`) |
| `slides/speaker-notes.md` | what to say on each slide, with timings for a 20-minute and a 40-minute lecture |
| `LICENSE`, `LICENSE-CONTENT` | Apache 2.0 (code) and CC BY 4.0 (content) |

## absorb.py is for reading; these are for using

`absorb.py` exists so a learner can see every step (the data-generating
process, the trainers, the metrics, the loader) next to its derivation.
It is deliberately not infrastructure. For real interpretability work:

| Tool | Reach for it when |
|---|---|
| [SAELens](https://github.com/decoderesearch/SAELens) | you want maintained SAE loading/training (it supports Gemma Scope 2 releases directly) |
| [Neuronpedia](https://neuronpedia.org) | you want dashboards, search, steering and circuit tracing in the browser |
| [SAEBench](https://github.com/adamkarvonen/SAEBench) (pip `sae-bench`) | you want standardized SAE evaluations, including an absorption metric |

## Reproducing everything

```bash
python3 test_absorb.py                        # every pinned number, checked
python3 build_feature_absorption.py      # regenerate all four notebooks
python3 figures/make_absorption_figures.py    # regenerate the figures
python3 precomputed/generate_precomputed.py   # refresh the no-GPU artifacts
pdflatex worksheet.tex                        # in worksheet/ (learner copy)
pdflatex -jobname=worksheet-key "\def\WithKey{}\input{worksheet.tex}"  # facilitator key
python3 build_feature_absorption.py --slide-data   # refresh slides/slide-data.tex
tectonic slides.tex                           # in slides/ (XeLaTeX with TikZ and pgfplots; DM Sans and Plus Jakarta Sans ship in slides/fonts/ under the SIL OFL, Fira Math is in TeX Live)
```

The notebooks are never edited by hand: the builder is the single source of
truth, which keeps answer keys out of the student copies and the printed
numbers honest. Gated-stage numbers live in `precomputed/gated_runs.json`,
written by running the solutions notebook on a Colab T4 (fp32, 2026-08-21);
its status is "measured", and the materials quote those numbers rather than
inventing values.

## Dual use, stated plainly

Activation steering changes model behaviour. These materials steer
innocuous concepts (cooking, weather) to teach the mechanism; the same
mechanism can be used to degrade or jailbreak a model. We teach it because
reading-and-writing features is how the interpretability field probes what
SAEs learned, and we assign the field's own strongest counter-evidence
(AxBench; the sparse-probing case study, both ICML 2025) alongside it.

One operational note for facilitators: live Neuronpedia dashboards render
unscreened chat-corpus text and can surface explicit or adversarial
snippets. The latents this lab prints were content-screened on 2026-08-21;
preview any other latent before projecting it, and keep steering and
falsification targets innocuous.

## Attribution and provenance

Gemma Scope 2 SAE weights, and the aggregate statistics derived from them
in `precomputed/stage_ab_stats.json`: Google DeepMind, CC BY 4.0
(`huggingface.co/google/gemma-scope-2-270m-it`). Latent labels and
statistics in `precomputed/neuronpedia_refs.json` come from Neuronpedia's
public API (neuronpedia.org). **No dashboard corpus text is redistributed
in this package**: the snippets behind Neuronpedia dashboards derive from
third-party chat datasets (oasst1; LMSYS-Chat-1M, whose licence forbids
redistribution), so learners view them live on neuronpedia.org under that
site's own terms. The gated `google/gemma-3-270m-it` model is used only at
runtime by learners who accept the Gemma licence; `precomputed/gated_runs.json` carries the measured (Colab T4, fp32,
2026-08-21) summary numbers and
short model-generated text only (Google claims no rights in Gemma outputs;
any such text is unverified model output included as measurement data, not
as fact).

## Licences

Code (`*.py`): Apache License 2.0, see `LICENSE`.
Content (notebook text, worksheet, slides, figures): Creative Commons
Attribution 4.0 International (CC BY 4.0), see `LICENSE-CONTENT`.

All materials are original and specifically created for the NeurIPS 2026
Education Track.

Authors: Toky Iriana Rajaofera (toky@aims.ac.za) and
Maharavosoaniaina Mari-Mar Rakotonirainy (maharavo@aims.ac.za),
African Institute for Mathematical Sciences (AIMS)
