"""Regenerate the precomputed/ artifacts for the no-GPU path.

Stage A of the Gemma Scope notebook needs NO account and no GPU: this
script runs it headlessly and caches its outputs, so a reader with no
connectivity (or no wish to download 84 MB) can still inspect every
real-SAE number quoted in the materials.

  stage_ab_stats.json    encoder/decoder cosine statistics + histogram,
                         dead-latent fractions, threshold statistics,
                         computed from google/gemma-scope-2-270m-it
                         (ungated, CC BY 4.0)
  neuronpedia_refs.json  the candidate latents: index, role, auto-interp
                         label, firing rate, max activation, and the
                         Neuronpedia URL. LABELS AND STATISTICS ONLY,
                         deliberately NO dashboard snippets. The snippets
                         are third-party corpus text (the Gemma Scope 2
                         IT reference corpus draws on the oasst1 and
                         LMSYS-Chat-1M chat datasets; the latter's licence
                         forbids redistribution), so learners view them
                         live on neuronpedia.org under that site's own
                         terms, and nothing fetched may be committed here.
  gated_runs.json        measurements that need the GATED language model
                         (delta-loss, the live absorption probe, steering
                         outputs). Written by the Colab T4 run of
                         absorption_gemmascope_solutions.ipynb; this
                         script only creates an 'unmeasured' skeleton and
                         NEVER overwrites a measured file.

Run:  python3 generate_precomputed.py        (needs numpy + network)
The 84 MB params file is cached in ./cache/ (not shipped in the ZIP).

Code licence Apache 2.0. stage_ab_stats.json is aggregate statistics
derived from Gemma Scope 2 weights (Google DeepMind, CC BY 4.0) and is
shipped with attribution.
"""

import datetime
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import absorb as ab  # noqa: E402

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
TODAY = datetime.date.today().isoformat()

# Candidate latents, chosen 2026-08-21 by keyless queries against
# Neuronpedia's explanation search for gemma-3-270m-it /
# 9-gemmascope-2-res-16k, then CONTENT-SCREENED the same day: the top-8
# live dashboard snippets of every latent below were reviewed by hand
# (the reference corpus is raw chat data and can surface explicit or
# adversarial text; two earlier candidates, 14929 and 1495, were
# dropped for exactly that reason, and the absorption pair 3208/8113 is
# used as INDICES ONLY, its dashboards never printed by our cells).
# Every role is re-verified live in the notebook; auto-interp labels are
# hypotheses, not ground truth; treating them that way is the lab.
CANDIDATES = {
    # a real parent/child concept pair, mirroring the toy's hierarchy
    # (indices only, probed on our own sentences in stage C)
    "absorption_parent": [3208],          # "animal names"
    "absorption_children": [8113, 1142],  # "cats"; "animals and their contexts"
    # the hypothesise-from-snippets exercise (screened-clean dashboards)
    "dashboards": [8484, 525],            # "cooking"; "list items"
    # innocuous steering candidates (a topic, a register)
    "steering": [8484, 1510],             # cooking; weather and climate
    # crisp-looking labels for the falsification exercise
    "falsification": [1510, 525, 12147],  # weather; list items; "what questions"
}


def stage_a():
    """Weights-only statistics from the ungated SAE."""
    params_path = ab.download(ab.GS2_SAE_URL + "/params.safetensors",
                              CACHE / "gs2_params.safetensors", expect_mb=84)
    params = ab.read_safetensors(params_path)
    cos = ab.enc_dec_cosines(params)
    hist, edges = np.histogram(cos, bins=40, range=(-0.2, 1.0))
    ex_url = ab.GS2_SAE_URL + "/examples.safetensors"
    freq = ab.fetch_tensor(ex_url, "feature_frequencies")
    thr = params["threshold"]
    return {
        "source": "google/gemma-scope-2-270m-it resid_post/layer_9_width_16k_l0_medium",
        "license": "CC BY 4.0 (Gemma Scope 2, Google DeepMind)",
        "retrieved": TODAY,
        "n_latents": int(cos.shape[0]),
        "d_in": int(params["w_enc"].shape[0]),
        "enc_dec_cos_median": float(np.median(cos)),
        "enc_dec_cos_p5": float(np.percentile(cos, 5)),
        "enc_dec_cos_p95": float(np.percentile(cos, 95)),
        "enc_dec_cos_max": float(cos.max()),
        "enc_dec_frac_below_05": float(np.mean(cos < 0.5)),
        "enc_dec_hist_counts": hist.tolist(),
        "enc_dec_hist_edges": edges.tolist(),
        "dead_frac_exact0": float(np.mean(freq == 0)),
        "dead_frac_1e6": float(np.mean(freq < 1e-6)),
        "median_firing_rate": float(np.median(freq)),
        "threshold_median": float(np.median(thr)),
        "threshold_p95": float(np.percentile(thr, 95)),
    }


def stage_b_refs():
    """Labels + statistics for every candidate latent. NO snippets."""
    out = {"source": "https://www.neuronpedia.org (public API), "
                     "model gemma-3-270m-it, source 9-gemmascope-2-res-16k",
           "note": "Labels and statistics only; dashboard snippets are "
                   "third-party corpus text and are viewed live on "
                   "neuronpedia.org, never redistributed here.",
           "retrieved": TODAY, "roles": CANDIDATES, "features": {}}
    seen = set()
    for role, idxs in CANDIDATES.items():
        for i in idxs:
            if i in seen:
                continue
            seen.add(i)
            print(f"  neuronpedia refs: latent {i} ({role})")
            f = ab.fetch_feature(i, n_examples=0)
            out["features"][str(i)] = {
                "index": i,
                "explanation": f["explanation"],
                "frac_nonzero": f["frac_nonzero"],
                "max_act": f["max_act"],
                "url": ("https://www.neuronpedia.org/gemma-3-270m-it/"
                        f"9-gemmascope-2-res-16k/{i}"),
            }
    return out


def main():
    stats = stage_a()
    (HERE / "stage_ab_stats.json").write_text(json.dumps(stats, indent=1))
    print(f"stage_ab_stats.json: median enc/dec cos "
          f"{stats['enc_dec_cos_median']:.3f} (max {stats['enc_dec_cos_max']:.3f}), "
          f"{stats['enc_dec_frac_below_05']:.1%} below 0.5, "
          f"dead(<1e-6) {stats['dead_frac_1e6']:.2%}")

    refs = stage_b_refs()
    (HERE / "neuronpedia_refs.json").write_text(json.dumps(refs, indent=1))
    print(f"neuronpedia_refs.json: {len(refs['features'])} latents "
          f"(labels + stats only)")
    stale = HERE / "neuronpedia_cache.json"
    if stale.exists():
        stale.unlink()
        print("removed stale neuronpedia_cache.json (corpus snippets are "
              "never shipped)")

    gated = HERE / "gated_runs.json"
    if not gated.exists() or json.loads(gated.read_text()).get("status") != "measured":
        gated.write_text(json.dumps({
            "status": "unmeasured",
            "note": "Filled by the Colab T4 run of "
                    "absorption_gemmascope_solutions.ipynb (needs the gated "
                    "google/gemma-3-270m-it). Until then every number that "
                    "depends on the language model is marked (to be measured).",
        }, indent=1))
        print("gated_runs.json: unmeasured skeleton written")
    else:
        print("gated_runs.json: measured, left untouched")


if __name__ == "__main__":
    main()
