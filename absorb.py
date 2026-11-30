"""absorb.py: feature absorption, from a 16-dimensional toy to Gemma Scope 2.

Single-file teaching module for the NeurIPS 2026 Education Track submission
"A Latent That Lies" (feature absorption: why a clean-looking SAE latent is
an unreliable classifier). It exists so a learner can read every step (the
data-generating process, the sparse autoencoder, the absorption metrics, and
the raw-bytes loader for a production SAE) next to the derivation that
motivates it. It is deliberately not infrastructure: for real
interpretability pipelines use SAELens and Neuronpedia (see README.md).

Layout:
  1. The toy: hierarchical binary features in superposition.
  2. Tiny SAEs in PyTorch: vanilla ReLU+L1 and a mini-Matryoshka variant.
  3. Absorption metrics: per-child recall, absorbed direction, the
     dashboard-illusion check.
  4. A real SAE, no account needed: a ~30-line safetensors reader (with
     HTTP Range requests for single tensors), the JumpReLU forward pass,
     and Gemma Scope 2 constants.
  5. Neuronpedia dashboards over the public API.
  6. Hooks for the gated half: activations, delta-loss, steering
     (requires the gated google/gemma-3-270m-it model and PyTorch).

NumPy is the only import-time dependency; PyTorch is imported lazily by the
functions that train or steer, so sections 3 to 5 run on any CPU python.

Code licence: Apache 2.0.
"""

import json
import math
import struct
import urllib.request
from pathlib import Path

import numpy as np

__all__ = [
    # toy
    "make_directions", "sample_features", "mean_abs_cos", "soft_threshold",
    "train_sae", "encode_np",
    # metrics
    "absorption_report", "l0_mse",
    # real SAE
    "http_get", "safetensors_header", "fetch_tensor", "read_safetensors",
    "download", "JumpReluSAE", "enc_dec_cosines",
    "GS2_SAE_URL", "GS2_MODEL", "GS2_LAYER", "NEURONPEDIA_SOURCE",
    # neuronpedia
    "fetch_feature", "show_dashboard",
    # gated half
    "collect_resid", "delta_loss", "steered_generate",
]

RNG_SEED = 20260904  # the submission deadline; every artifact uses it

# The canonical toy configuration. The notebook, the unit tests and the
# shipped figure all run exactly this, so every quoted number comes from
# one place. 24 features in 16 dimensions: mild superposition, one
# parent, four children, nineteen independent background features.
TOY = dict(d=16, m=24, m_sae=48, lam=0.12, epochs=24,
           n_train=60_000, n_test=20_000, n_children=4)


def toy_data(seed=RNG_SEED, cfg=TOY):
    """The canonical toy dataset: (V, A_train, X_train, A_test, X_test)."""
    rng = np.random.default_rng(seed)
    V = make_directions(cfg["m"], cfg["d"], rng)
    A_tr = sample_features(cfg["n_train"], rng, n_children=cfg["n_children"])
    A_te = sample_features(cfg["n_test"], np.random.default_rng(seed + 1),
                           n_children=cfg["n_children"])
    return V, A_tr, A_tr @ V.T, A_te, A_te @ V.T


# ===================================================================
# 1. The toy: hierarchical binary features in superposition
# ===================================================================
#
# A model with d dimensions and m > d things to say packs feature
# directions non-orthogonally and relies on sparsity (superposition).
# Absorption needs one more ingredient: HIERARCHY. Here one parent
# feature (think "animal") has n_children children ("dog", "cat", ...)
# that each imply it: a child is never active without the parent.

def make_directions(m, d, rng):
    """m random unit directions in R^d, as columns of a (d, m) matrix.

    Random directions are nearly orthogonal: see mean_abs_cos(d).
    """
    V = rng.standard_normal((d, m))
    V /= np.linalg.norm(V, axis=0, keepdims=True)
    return V.astype(np.float32)


def mean_abs_cos(d):
    """E|cos angle| between two independent random directions in R^d.

    For v uniform on the sphere, cos = v_1 has density prop. to
    (1-t^2)^((d-3)/2), and E|t| = 2*Gamma(d/2) / ((d-1)*sqrt(pi)*Gamma((d-1)/2)).
    At d=16 this is about 0.20: "nearly orthogonal" is cheap in high
    dimensions, which is why superposition pays.
    """
    return 2.0 * math.exp(math.lgamma(d / 2) - math.lgamma((d - 1) / 2)) \
        / ((d - 1) * math.sqrt(math.pi))


def sample_features(n, rng, p_child=0.06, n_children=4, p_parent_alone=0.12,
                    n_background=19, p_background=0.04):
    """Binary feature activations with a parent-child hierarchy.

    Feature order: [parent, child_1..child_k, background...]. At most one
    child fires per sample, and a child ALWAYS brings the parent with it
    (that is the hierarchy). The parent also fires alone. Magnitudes are
    exactly 1.0: with varying magnitudes absorption still occurs but is
    partial, which muddies the measurement without changing the lesson.
    """
    m = 1 + n_children + n_background
    A = np.zeros((n, m), dtype=np.float32)
    u = rng.random(n)
    child_idx = np.floor(u / p_child).astype(int)
    has_child = u < n_children * p_child
    for c in range(n_children):
        A[has_child & (child_idx == c), 1 + c] = 1.0
    A[:, 0] = np.where(has_child, 1.0,
                       (rng.random(n) < p_parent_alone).astype(np.float32))
    A[:, 1 + n_children:] = (rng.random((n, n_background))
                             < p_background).astype(np.float32)
    return A


def soft_threshold(a_star, lam):
    """The L1 shrinkage bias, in closed form.

    For a single coefficient with unconstrained optimum a* > 0, minimising
    (a - a*)^2 + lam*|a| over a >= 0 gives a = max(a* - lam/2, 0): the L1
    penalty does not just zero small coefficients, it shrinks every
    survivor by lam/2. This is why the field moved to top-k (Gao et al.)
    and JumpReLU (what Gemma Scope ships), which keep survivors unshrunk.
    """
    return max(a_star - lam / 2.0, 0.0)


# ===================================================================
# 2. Tiny SAEs: vanilla ReLU+L1, and a mini-Matryoshka
# ===================================================================
#
# Decoder columns are constrained to unit norm (otherwise the L1 penalty
# is gamed by shrinking f and growing the decoder). Two standard training
# details matter for stable dictionaries and are labelled inline: the
# radial component of the decoder gradient is projected out before each
# step, and columns are renormalised after it.

def _sae_class():
    import torch

    class TinySAE(torch.nn.Module):
        def __init__(self, d, m_sae, seed):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            w = torch.randn(d, m_sae, generator=g) * 0.1
            self.w_enc = torch.nn.Parameter(w.T.clone())   # (m_sae, d)
            self.w_dec = torch.nn.Parameter(w.clone())     # (d, m_sae)
            self.b_enc = torch.nn.Parameter(torch.zeros(m_sae))
            self.b_dec = torch.nn.Parameter(torch.zeros(d))
            self.normalize_decoder()

        @torch.no_grad()
        def normalize_decoder(self):
            self.w_dec /= self.w_dec.norm(dim=0, keepdim=True).clamp_min(1e-8)

        @torch.no_grad()
        def project_decoder_grad(self):
            # remove the radial component so Adam steps rotate columns
            # instead of fighting the renormalisation
            if self.w_dec.grad is not None:
                g, w = self.w_dec.grad, self.w_dec
                g -= (g * w).sum(0, keepdim=True) * w

        def encode(self, x):
            return torch.relu((x - self.b_dec) @ self.w_enc.T + self.b_enc)

        def decode(self, f):
            return f @ self.w_dec.T + self.b_dec

    return TinySAE


def train_sae(X, m_sae, lam, seed, epochs=24, batch=512, lr=2e-3,
              matryoshka=False, verbose=False):
    """Train a TinySAE on rows of X (numpy, (n, d)). Returns the model.

    matryoshka=True adds the Bussmann et al. (ICML 2025) nested-prefix
    objective: each batch also reconstructs x from randomly sampled
    PREFIXES of the latent vector, so early latents must work alone.
    A parent feature can then no longer hide as cheaply inside a later child
    latent:
    the prefix that contains only the parent still has to reconstruct
    every parent sample, child present or not.
    """
    import torch
    torch.manual_seed(seed)
    model = _sae_class()(X.shape[1], m_sae, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    n = Xt.shape[0]
    g = torch.Generator().manual_seed(seed + 777)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(
            seed * 1000 + ep))
        for i in range(0, n, batch):
            xb = Xt[perm[i:i + batch]]
            f = model.encode(xb)
            if not matryoshka:
                mse = ((model.decode(f) - xb) ** 2).sum(-1).mean()
            else:
                cuts = sorted({int(torch.randint(1, m_sae, (1,), generator=g)),
                               int(torch.randint(1, m_sae, (1,), generator=g)),
                               m_sae})
                mse = 0.0
                for k in cuts:
                    fk = torch.cat([f[:, :k], torch.zeros_like(f[:, k:])], 1)
                    mse = mse + ((model.decode(fk) - xb) ** 2).sum(-1).mean()
                mse = mse / len(cuts)
            loss = mse + lam * f.abs().sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            model.project_decoder_grad()
            opt.step()
            model.normalize_decoder()
        if verbose:
            print(f"  epoch {ep + 1}/{epochs}  loss={float(loss):.4f}")
    return model


def encode_np(model, X):
    """Latent activations (numpy) of a trained TinySAE on rows of X."""
    import torch
    with torch.no_grad():
        return model.encode(torch.from_numpy(
            np.ascontiguousarray(X, dtype=np.float32))).numpy()


# ===================================================================
# 3. Absorption metrics
# ===================================================================

def absorption_report(model, X, A, V, n_children=4, alive_rate=0.005):
    """Measure absorption of a trained toy SAE against the ground truth.

    Matches each true feature to the live latent whose decoder column is
    most aligned, then asks the two questions that define absorption
    (Chanin et al., NeurIPS 2025):

      * does the PARENT latent keep firing when a child is active?
        (recall_alone vs recall_child, per child; absorption is
        child-specific, so the minimum is the headline number)
      * who reconstructs the parent's direction on child samples?
        (share_child: the child latent's contribution to reconstructing
        v_P RELATIVE TO the parent latent's, a two-latent ratio: the
        other latents and b_dec are excluded, so ~1 means "the child
        latent, not the parent latent", not "the child latent alone")

    plus the dashboard illusion: the fraction of the parent latent's
    top-100 activating samples that contain a child. Under absorption
    this is ~0; the dashboard looks clean precisely because the latent
    is silent where it is wrong.

    "Fires" means activation above half the median activation on
    parent-alone samples (thresholding on a fixed constant instead makes
    the metric an artifact of L1 shrinkage). One disclosure that follows:
    because the threshold is half the median of the SAME parent-alone
    activations, recall_alone is >= 0.5 by construction, so the
    informative numbers are the per-child recalls measured against it.
    """
    F = encode_np(model, X)
    import torch
    with torch.no_grad():
        W = model.w_dec.detach().numpy()          # (d, m_sae), unit columns
    alive = (F > 0.05).mean(0) > alive_rate
    cos = V.T @ W
    cos[:, ~alive] = -9.0                          # never match a dead latent
    lp = int(cos[0].argmax())
    child_cos = cos[1:1 + n_children].copy()
    child_cos[:, lp] = -9.0        # a child's latent is never the parent's
    lc = child_cos.argmax(1)
    parent_on = A[:, 0] > 0
    child_any = A[:, 1:1 + n_children].sum(1) > 0
    act_alone = F[parent_on & ~child_any][:, lp]
    tau = 0.5 * float(np.median(act_alone))
    recall_alone = float((act_alone > tau).mean())
    recall_child, absorbed, share = [], [], []
    for c in range(n_children):
        rows = A[:, 1 + c] > 0
        recall_child.append(float((F[rows][:, lp] > tau).mean()))
        absorbed.append(float(V[:, 0] @ W[:, lc[c]]))
        contrib_child = F[rows][:, lc[c]].mean() * (V[:, 0] @ W[:, lc[c]])
        contrib_parent = F[rows][:, lp].mean() * (V[:, 0] @ W[:, lp])
        tot = contrib_child + contrib_parent
        share.append(float(contrib_child / tot) if abs(tot) > 1e-6 else float("nan"))
    top = np.argsort(-F[:, lp])[:100]
    return {
        "parent_latent": int(lp), "child_latents": [int(j) for j in lc],
        "tau": tau, "recall_alone": recall_alone,
        "recall_child": recall_child, "min_child": min(recall_child),
        "mean_child": float(np.mean(recall_child)),
        "absorbed_cos": absorbed, "mean_absorbed": float(np.mean(absorbed)),
        "share_child": share,
        "dashboard_child_frac": float(child_any[top].mean()),
        "n_alive": int(alive.sum()),
        "median_act_alone": float(np.median(act_alone)),
    }


def l0_mse(model, X, tau=0.05):
    """(mean active latents, mean squared reconstruction error) on X."""
    import torch
    F = encode_np(model, X)
    with torch.no_grad():
        Xhat = model.decode(torch.from_numpy(F)).numpy()
    return float((F > tau).sum(1).mean()), float(((Xhat - X) ** 2).sum(1).mean())


# ===================================================================
# 4. A real SAE, no account needed
# ===================================================================
#
# Gemma Scope 2 (DeepMind, Dec 2025) ships JumpReLU SAEs for every Gemma 3
# model under CC BY 4.0, UNGATED; only the Gemma 3 language model itself
# is behind a licence click. The lab reads one SAE for the mid-depth
# residual stream of the 270M instruction-tuned model.

GS2_MODEL = "google/gemma-3-270m-it"        # the (gated) language model
GS2_LAYER = 9                                # mid-depth: canonical sweep depth
GS2_SAE_URL = ("https://huggingface.co/google/gemma-scope-2-270m-it/"
               "resolve/main/resid_post/layer_9_width_16k_l0_medium")
NEURONPEDIA_SOURCE = "9-gemmascope-2-res-16k"


def http_get(url, start=None, end=None, timeout=120):
    """GET a URL; with start/end, request only that byte range."""
    req = urllib.request.Request(url, headers={"User-Agent": "absorb-lab/1.0"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# safetensors is 8 bytes of header length, a JSON header mapping tensor
# names to dtype/shape/byte-offsets, then raw little-endian tensor data.
# That is the whole format, which is why one Range request per tensor
# can pull 128 KB of frequencies out of an 816 MB file.

_ST_DTYPES = {"F32": np.float32, "F64": np.float64,
              "I64": np.int64, "I32": np.int32}


def safetensors_header(url):
    """(header_size, header_dict) of a remote safetensors file."""
    n = struct.unpack("<Q", http_get(url, 0, 7))[0]
    return n, json.loads(http_get(url, 8, 8 + n - 1))


def fetch_tensor(url, name, header=None):
    """Fetch ONE tensor from a remote safetensors file via a Range request."""
    n, hdr = header if header is not None else safetensors_header(url)
    info = hdr[name]
    a, b = info["data_offsets"]
    raw = http_get(url, 8 + n + a, 8 + n + b - 1)
    return np.frombuffer(raw, dtype=_ST_DTYPES[info["dtype"]]).reshape(
        info["shape"]).copy()


def read_safetensors(path):
    """Read every tensor of a local safetensors file into a dict."""
    buf = Path(path).read_bytes()
    n = struct.unpack("<Q", buf[:8])[0]
    hdr = json.loads(buf[8:8 + n])
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(buf[8 + n + a:8 + n + b],
                               dtype=_ST_DTYPES[v["dtype"]]).reshape(
                                   v["shape"]).copy()
    return out


def download(url, path, expect_mb=None):
    """Download url to path once; reuse the file on later calls."""
    path = Path(path)
    if not path.exists():
        path.write_bytes(http_get(url))
    mb = path.stat().st_size / 1e6
    if expect_mb and abs(mb - expect_mb) > 0.2 * expect_mb:
        raise IOError(f"{path}: got {mb:.0f} MB, expected ~{expect_mb} MB")
    return path


class JumpReluSAE:
    """The Gemma Scope 2 JumpReLU forward pass, in NumPy.

    encode:  f = z * 1[z > threshold],  z = x @ w_enc + b_enc
    decode:  xhat = f @ w_dec + b_dec

    A JumpReLU keeps survivors UNSHRUNK (contrast soft_threshold): the
    per-latent threshold is a trained parameter. Shapes follow the
    shipped params.safetensors: w_enc (d, m), w_dec (m, d).
    """

    def __init__(self, params):
        self.w_enc = params["w_enc"]          # (640, 16384)
        self.w_dec = params["w_dec"]          # (16384, 640), unit rows
        self.b_enc = params["b_enc"]
        self.b_dec = params["b_dec"]
        self.threshold = params["threshold"]  # (16384,) per-latent
        self.d_in, self.n_latents = self.w_enc.shape

    def encode(self, x):
        z = x @ self.w_enc + self.b_enc
        return np.where(z > self.threshold, z, 0.0)

    def decode(self, f):
        return f @ self.w_dec + self.b_dec


def enc_dec_cosines(params):
    """Per-latent cosine between the encoder ROW (the detector) and the
    decoder ROW (the concept direction the model's later layers read).

    These are different objects: the encoder is trained to discriminate a
    feature against interference from all the others, the decoder to
    reconstruct it. Steering must use the decoder direction; how far the
    two directions actually disagree on a production SAE is measured in
    the lab (stage A), not asserted here.
    """
    enc = params["w_enc"].T
    enc = enc / np.linalg.norm(enc, axis=1, keepdims=True)
    dec = params["w_dec"]
    dec = dec / np.linalg.norm(dec, axis=1, keepdims=True)
    return (enc * dec).sum(1)


# ===================================================================
# 5. Neuronpedia dashboards over the public API
# ===================================================================

def fetch_feature(index, model="gemma-3-270m-it", source=NEURONPEDIA_SOURCE,
                  n_examples=8):
    """One latent's dashboard from Neuronpedia's public API (no key).

    Returns a trimmed dict: the auto-interp explanation, firing rate,
    max activation, top output-logit tokens, and the top activating
    snippets as (tokens, per-token activations) pairs.

    Two things to know about the snippets. (1) They are third-party
    corpus text (the Gemma Scope 2 IT reference corpus draws on the
    oasst1 and LMSYS-Chat-1M chat datasets): view them, do not
    redistribute them; this lab deliberately ships only labels and
    statistics. (2) The corpus is raw chat data, so a live dashboard can
    surface explicit or adversarial text; facilitators should preview a
    latent before projecting it.
    """
    url = f"https://www.neuronpedia.org/api/feature/{model}/{source}/{index}"
    d = json.loads(http_get(url))
    return {
        "index": int(index),
        "explanation": (d.get("explanations") or [{}])[0].get("description"),
        "frac_nonzero": d.get("frac_nonzero"),
        "max_act": d.get("maxActApprox"),
        "pos_tokens": (d.get("pos_str") or [])[:8],
        "examples": [{"tokens": a.get("tokens", []),
                      "values": a.get("values", []),
                      "max_value": a.get("maxValue")}
                     for a in (d.get("activations") or [])[:n_examples]],
    }


def show_dashboard(feat, k=5, width=9, reveal=True):
    """Print a text dashboard: top snippets with the peak token marked.

    reveal=False hides the auto-interp explanation, so you can commit to
    your own interpretation hypothesis before reading someone else's.
    """
    print(f"latent {feat['index']}   fires on {feat['frac_nonzero']:.2%} of "
          f"tokens   max act {feat['max_act']:.0f}")
    if reveal:
        print(f"auto-interp says: {feat['explanation']!r}  <- a HYPOTHESIS, "
              f"not ground truth")
    for ex in feat["examples"][:k]:
        vals = np.array(ex["values"], dtype=float)
        j = int(vals.argmax())
        lo, hi = max(0, j - width), min(len(ex["tokens"]), j + width + 1)
        frag = "".join(f"[[{t}]]" if i == j else t
                       for i, t in enumerate(ex["tokens"][lo:hi], start=lo))
        print(f"  {vals.max():7.1f}  ...{frag}...".replace("\n", " "))


# ===================================================================
# 6. The gated half: activations, delta-loss, steering
# ===================================================================
#
# Everything below needs the gated google/gemma-3-270m-it weights (a free
# Hugging Face account + the Gemma licence + a token) and PyTorch. The
# hook point comes from the SAE's own config.json: model.layers.9.output,
# i.e. the residual stream AFTER block 9 == hidden_states[10].

def _layer(model, layer=GS2_LAYER):
    return model.model.layers[layer]


def collect_resid(model, tokenizer, texts, layer=GS2_LAYER):
    """Residual-stream activations after `layer` for each text.

    Returns a list of (tokens, acts) with acts of shape (seq, d_model),
    float32. Uses output_hidden_states: hidden_states[layer+1] is the
    output of block `layer`. Two caveats: for the LAST layer,
    hidden_states[-1] is the final-norm output, not the raw block output
    (do not point an SAE at it); and pass plain text (the tokenizer adds
    one BOS), not a chat-templated string, which already contains BOS.
    """
    import torch
    outs = []
    for t in texts:
        enc = tokenizer(t, return_tensors="pt").to(model.device)
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states
        toks = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
        outs.append((toks, hs[layer + 1][0].float().cpu().numpy()))
    return outs


def delta_loss(model, tokenizer, text, sae, layer=GS2_LAYER):
    """(base_ce, sae_ce): next-token cross-entropy with and without the
    SAE reconstruction spliced into the residual stream at `layer`.

    Delta-loss asks whether the reconstruction preserved what the model
    USES, not merely what it stores; fraction-of-variance metrics cannot
    tell the difference. The BOS position is left untouched: its residual
    is a large-norm outlier the SAE was not trained to reconstruct, and
    every later position attends to it (same exclusion as the probes).
    """
    import torch
    enc = tokenizer(text, return_tensors="pt").to(model.device)
    labels = enc["input_ids"]

    def ce():
        with torch.no_grad():
            return float(model(**enc, labels=labels).loss)

    base = ce()

    def splice(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        x = h[0].float().cpu().numpy()
        xhat = sae.decode(sae.encode(x)).astype(np.float32)
        xhat[0] = x[0]                       # keep BOS as-is (see docstring)
        h2 = torch.from_numpy(xhat).to(h.device, h.dtype).unsqueeze(0)
        return (h2, *out[1:]) if isinstance(out, tuple) else h2

    handle = _layer(model, layer).register_forward_hook(splice)
    try:
        spliced = ce()
    finally:
        handle.remove()
    return base, spliced


def steered_generate(model, tokenizer, prompt, direction, alpha, max_act,
                     layer=GS2_LAYER, max_new_tokens=40, greedy=True):
    """Generate with alpha * max_act * direction added to the residual
    stream at `layer`, at EVERY position, prompt included (alpha=0 gives
    the baseline; adding at all positions is the standard steering setup).

    `direction` must be a UNIT vector: pass the latent's decoder row.
    alpha is in units of the latent's maximum observed activation
    (max_act), so alpha=2 means the same thing for every latent; raw
    alphas do not transfer between latents or layers.
    """
    import torch
    vec = torch.from_numpy(
        np.asarray(direction, dtype=np.float32) * float(alpha) * float(max_act))

    def add(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h + vec.to(h.device, h.dtype)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    # A chat-templated prompt already begins with BOS; re-adding special
    # tokens would give Gemma a duplicated BOS and quietly degrade it.
    add_special = not (tokenizer.bos_token
                       and prompt.startswith(tokenizer.bos_token))
    enc = tokenizer(prompt, return_tensors="pt",
                    add_special_tokens=add_special).to(model.device)
    gen_kw = dict(max_new_tokens=max_new_tokens,
                  pad_token_id=tokenizer.eos_token_id)
    if greedy:
        # silence the sampling-params warnings Gemma's generation_config
        # would otherwise emit under do_sample=False
        gen_kw.update(do_sample=False, temperature=None, top_p=None,
                      top_k=None)
    else:
        gen_kw.update(do_sample=True)
    handle = _layer(model, layer).register_forward_hook(add) if alpha else None
    try:
        with torch.no_grad():
            ids = model.generate(**enc, **gen_kw)
    finally:
        if handle:
            handle.remove()
    return tokenizer.decode(ids[0][enc["input_ids"].shape[1]:],
                            skip_special_tokens=True)
