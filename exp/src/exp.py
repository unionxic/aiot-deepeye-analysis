#!/usr/bin/env python
"""Accuracy of Qwen2-VL when the vision encoder runs on the device.

Measures, on RealWorldQA (765 questions), how the answer accuracy changes when
  (1) the photo is JPEG-compressed before upload              (cloud setup)
  (2) the vision encoder runs with 8-bit weights/activations  (device NPU)
  (3) the visual features are compressed before transmission  (split setup)

Split point: after the ViT blocks and the merger's LayerNorm, before the merger MLP.
At that point one visual token is a 5120-wide vector (2x2 patches x 1280) for every
Qwen2-VL size, so the transmitted tensor has the same shape for 2B, 7B and 72B.

Feature codec (same family as SAGE, arXiv 2610.14089: linear map + INT8, one scale per image):
  encode: z = (h - mu) V_k / sd_k ; q = round(z / s) in [-127, 127], s = clip / 127
  decode: h' = (q * s * sd_k) V_k^T + mu
V_k comes from PCA on features of images that are not in the test set. PCA is the
closed-form optimum of a linear encoder/decoder trained with a reconstruction loss.

Usage:
  python exp.py calib                 # collect features on calibration images, fit PCA, pick the quantizer
  python exp.py run <config> [...]    # evaluate configs, write out/<model>/<config>.jsonl
"""
import io
import json
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image

MODEL = os.environ.get("QWEN", "Qwen/Qwen2-VL-2B-Instruct")
TAG = MODEL.split("/")[-1]
ROOT = os.path.expanduser("~/AIoT")
OUT = os.path.join(ROOT, "out", TAG)
PCA_PATH = os.path.join(OUT, "pca.pt")
FACTOR = 28
BUDGET = 448 * 448                      # pixel budget of the experiment (<= 256 visual tokens)
MIN_PIX = 4 * FACTOR * FACTOR
NATIVE = (1280 * FACTOR * FACTOR, 16384 * FACTOR * FACTOR)   # VLMEvalKit setting for Qwen2-VL
JPEG_CAP = 448 * 448 * 3 // 10          # 60.2 kB, the photo size used in the energy model
N_CALIB_FIT, N_CALIB_HELD = 500, 100
MAX_NEW = 16

os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- model
def load():
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    p_budget = AutoProcessor.from_pretrained(MODEL, min_pixels=MIN_PIX, max_pixels=BUDGET)
    p_native = AutoProcessor.from_pretrained(MODEL, min_pixels=NATIVE[0], max_pixels=NATIVE[1])
    return model, p_budget, p_native


def visual_of(model):
    v = getattr(model, "visual", None)
    return v if v is not None else model.model.visual


def fit_budget(img):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    w, h = img.size
    nh, nw = smart_resize(h, w, factor=FACTOR, min_pixels=MIN_PIX, max_pixels=BUDGET)
    return img.convert("RGB").resize((nw, nh), Image.BICUBIC)


def jpeg_cap(img, cap=JPEG_CAP):
    """Highest JPEG quality whose file fits in `cap` bytes."""
    lo, hi, best = 1, 95, None
    while lo <= hi:
        q = (lo + hi) // 2
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        if buf.tell() <= cap:
            best, lo = (q, buf.getvalue()), q + 1
        else:
            hi = q - 1
    q, data = best
    return Image.open(io.BytesIO(data)).convert("RGB"), q, len(data)


# ----------------------------------------------------------------- feature codec
class Codec:
    """Applied to the (tokens, 5120) tensor between the merger LayerNorm and the merger MLP."""

    def __init__(self, mode="id", k=None, int8=True, pca=None, quant=None):
        self.mode, self.k, self.int8, self.pca, self.quant = mode, k, int8, pca, quant
        self.buf, self.nbytes, self.ntok = [], 0, 0

    def __call__(self, h):
        self.ntok = h.shape[0]
        if self.mode == "id":
            self.nbytes = h.numel() * 2                       # FP16
            return h
        if self.mode == "collect":
            self.buf.append(h.float().cpu())
            return h
        x = h.float()
        if self.k is not None:
            mu, V, sd = self.pca["mu"], self.pca["V"][:, :self.k], self.pca["sd"][:self.k]
            z = (x - mu) @ V
            if self.quant["whiten"]:
                z = z / sd
        else:
            z = x
        if self.int8:
            z = int8_roundtrip(z, self.quant["clip"])
        self.nbytes = z.numel() * (1 if self.int8 else 2) + (16 if self.int8 else 0)
        if self.k is not None:
            if self.quant["whiten"]:
                z = z * sd
            x = z @ V.T + mu
        else:
            x = z
        return x.to(h.dtype)


def int8_roundtrip(z, clip):
    """Signed INT8 with one scale per image. clip=None -> scale from max |z|, else from clip * std(z)."""
    m = z.abs().max() if clip is None else torch.minimum(z.abs().max(), clip * z.std())
    s = m.clamp_min(1e-8) / 127.0
    return torch.round(z / s).clamp_(-127, 127) * s


def install_codec(model, codec):
    merger = visual_of(model).merger

    def fwd(x):
        h = merger.ln_q(x).view(-1, merger.hidden_size)
        return merger.mlp(codec(h))
    merger.forward = fwd


# ----------------------------------------------------------------- encoder quantization (emulated)
class EncQuant:
    """8-bit emulation for the device-side encoder (ViT blocks and patch embedding).
    weights: symmetric INT8, one scale per output channel.
    activations (optional): asymmetric 8-bit, range taken from each input tensor at run time
    (the scheme of dynamic quantization). Computation itself stays in bfloat16."""

    def __init__(self, model):
        self.mods = [m for n, m in visual_of(model).named_modules()
                     if isinstance(m, (torch.nn.Linear, torch.nn.Conv3d)) and not n.startswith("merger")]
        self.orig = [m.weight.data.clone() for m in self.mods]
        self.hooks = []

    def set(self, weights, acts):
        for m, w0 in zip(self.mods, self.orig):
            if weights:
                flat = w0.float().reshape(w0.shape[0], -1)
                s = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
                m.weight.data = (torch.round(flat / s).clamp_(-127, 127) * s).reshape(w0.shape).to(w0.dtype)
            else:
                m.weight.data = w0.clone()
        for h in self.hooks:
            h.remove()
        self.hooks = []
        if acts:
            def pre(mod, args):
                x = args[0]
                xf = x.float()
                lo, hi = xf.min(), xf.max()
                sc = (hi - lo).clamp_min(1e-8) / 255.0
                return (((torch.round((xf - lo) / sc)) * sc + lo).to(x.dtype),) + tuple(args[1:])
            self.hooks = [m.register_forward_pre_hook(pre) for m in self.mods]


# ----------------------------------------------------------------- scoring (lmms-eval realworldqa: exact match)
NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
       "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def norm(s):
    s = s.lower().strip().rstrip(".").strip()
    return NUM.get(s, s)


def score(pred, gt):
    p, g = norm(pred), norm(gt)
    if p == g:
        return 1
    if re.fullmatch(r"[a-e]", g):                      # multiple choice: accept "A.", "(A)", "A) ..."
        m = re.match(r"^\(?([a-e])\)?(?:[\.\:\)\s]|$)", p)
        return int(bool(m) and m.group(1) == g)
    return 0


# ----------------------------------------------------------------- inference
@torch.inference_mode()
def answer(model, proc, img, question):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
    out = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
    return proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()


@torch.inference_mode()
def encode_only(model, proc, img):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
    model.generate(**inp, max_new_tokens=1, do_sample=False)


def parse(config):
    """config -> dict(res, jpeg, enc, codec)"""
    c = dict(res="b448", jpeg=False, encw=False, enca=False, k=None, int8=False, mode="id")
    for part in config.split("+"):
        if part == "native":
            c["res"] = "native"
        elif part == "b448":
            pass
        elif part == "jpeg":
            c["jpeg"] = True
        elif part == "encw":
            c["encw"] = True
        elif part == "encwa":
            c["encw"] = c["enca"] = True
        elif part == "int8":
            c.update(mode="codec", int8=True)
        elif part.startswith("pca"):
            fp = part.endswith("fp")
            c.update(mode="codec", k=int(part[3:].rstrip("fp")), int8=not fp)
        else:
            raise SystemExit(f"unknown config part: {part}")
    return c


def run(configs):
    from datasets import load_dataset
    data = load_dataset("lmms-lab/RealWorldQA", split="test")
    model, p_budget, p_native = load()
    encq = EncQuant(model)
    pca = quant = None
    if os.path.exists(PCA_PATH):
        blob = torch.load(PCA_PATH)
        pca = {k: blob[k].cuda() for k in ("mu", "V", "sd")}
        quant = blob["quant"]
    for config in configs:
        path = os.path.join(OUT, config + ".jsonl")
        if os.path.exists(path) and sum(1 for _ in open(path)) == len(data):
            print("skip", config, flush=True)
            continue
        c = parse(config)
        if c["mode"] == "codec":
            q = quant["pca"] if c["k"] is not None else quant["raw"]
            codec = Codec("codec", c["k"], c["int8"], pca, q)
        else:
            codec = Codec("id")
        install_codec(model, codec)
        encq.set(c["encw"], c["enca"])
        proc = p_native if c["res"] == "native" else p_budget
        t0, ok, rows = time.time(), 0, []
        for i, d in enumerate(data):
            img = d["image"].convert("RGB")
            meta = {}
            if c["res"] == "b448":
                img = fit_budget(img)
                if c["jpeg"]:
                    img, meta["jpeg_q"], meta["jpeg_bytes"] = jpeg_cap(img)
            pred = answer(model, proc, img, d["question"].strip())
            s = score(pred, d["answer"])
            ok += s
            rows.append(dict(i=i, pred=pred, gt=d["answer"], ok=s, ntok=codec.ntok,
                             feat_bytes=codec.nbytes, **meta))
            if (i + 1) % 100 == 0:
                print(f"{config} {i + 1}/{len(data)} acc={ok / (i + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"DONE {config} acc={ok / len(data):.4f} n={len(data)} "
              f"ntok_mean={np.mean([r['ntok'] for r in rows]):.1f} "
              f"bytes_mean={np.mean([r['feat_bytes'] for r in rows]):.0f} {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------- calibration: PCA and quantizer choice
def calib():
    from datasets import load_dataset
    src = os.environ.get("CALIB", "lmms-lab/COCO-Caption2017")
    ds = load_dataset(src, split="val", streaming=True)
    model, p_budget, _ = load()
    codec = Codec("collect")
    install_codec(model, codec)
    n = 0
    for d in ds:
        encode_only(model, p_budget, fit_budget(d["image"].convert("RGB")))
        n += 1
        if n % 100 == 0:
            print("calib", n, flush=True)
        if n >= N_CALIB_FIT + N_CALIB_HELD:
            break
    fit, held = codec.buf[:N_CALIB_FIT], codec.buf[N_CALIB_FIT:]
    X = torch.cat(fit).cuda().double()
    mu = X.mean(0)
    C = torch.zeros(X.shape[1], X.shape[1], dtype=torch.float64, device="cuda")
    for a in range(0, X.shape[0], 8192):
        xc = X[a:a + 8192] - mu
        C += xc.T @ xc
    C /= X.shape[0] - 1
    lam, V = torch.linalg.eigh(C)
    lam, V = lam.flip(0).clamp_min(0), V.flip(1)
    pca = dict(mu=mu.float(), V=V.float(), sd=lam.sqrt().clamp_min(1e-6).float())
    print("fit tokens", X.shape[0], "explained variance at k:",
          {k: round(float(lam[:k].sum() / lam.sum()), 4) for k in (32, 64, 128, 256, 512, 1024, 2048)}, flush=True)

    # choose the quantizer by reconstruction error on held-out calibration images (not on the test set)
    def mse(k, q, int8=True):
        tot = cnt = 0.0
        for h in held:
            h = h.cuda()
            r = Codec("codec", k, int8, pca, q)(h).float()
            tot += float(((r - h) ** 2).sum())
            cnt += h.numel()
        return tot / cnt
    report = {}
    cands = [dict(whiten=w, clip=c) for w in (False, True) for c in (None, 3.0, 4.0, 6.0, 8.0)]
    best_pca = min(cands, key=lambda q: mse(256, q))
    best_raw = min([q for q in cands if not q["whiten"]], key=lambda q: mse(None, q))
    for q in cands:
        report[f"k256 whiten={q['whiten']} clip={q['clip']}"] = mse(256, q)
    for q in cands:
        if not q["whiten"]:
            report[f"raw clip={q['clip']}"] = mse(None, q)
    for k in (32, 64, 128, 256, 512, 1024, 2048):
        report[f"k{k} int8 (chosen)"] = mse(k, best_pca)
        report[f"k{k} fp"] = mse(k, best_pca, int8=False)
    var = float(torch.cat(held).var())
    print("held-out feature variance", var, flush=True)
    for name, v in report.items():
        print(f"mse {name}: {v:.6f} (relative {v / var:.4f})", flush=True)
    print("chosen pca quantizer", best_pca, "raw quantizer", best_raw, flush=True)
    torch.save(dict(mu=pca["mu"].cpu(), V=pca["V"].cpu(), sd=pca["sd"].cpu(),
                    quant=dict(pca=best_pca, raw=best_raw), report=report, var=var,
                    src=src, n_fit=N_CALIB_FIT, n_held=N_CALIB_HELD), PCA_PATH)
    print("CALIB_DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "calib":
        calib()
    else:
        run(sys.argv[2:])
