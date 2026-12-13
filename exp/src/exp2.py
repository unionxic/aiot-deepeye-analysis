#!/usr/bin/env python
"""Night extension of exp.py. exp.py is imported and left untouched.

New config parts (joined with "+", on top of the ones in exp.py):
  rNNN                 pixel budget NNN x NNN instead of 448 x 448 (r672, r896, r1344)
  jpegNN               JPEG size cap of NN kB (jpeg = 60.2 kB as before)
  a32 a16 a8           activation quantization, range from each input tensor at run time (a32 = hook only)
  a8cal9999 a8cal999   8-bit activations, range fixed per layer to the 0.01/99.99 (0.1/99.9) percentiles of 100 COCO images
  a8ch                 8-bit activations, range fixed per channel (min/max over 100 COCO images)
  a8only_<type>        dynamic 8-bit activations on one layer type only (pe, qkv, proj, fc1, fc2)
  amix_<t1>_<t2>...    dynamic 16-bit on the listed layer types, dynamic 8-bit on the rest
  pcaKbB               PCA width K with B-bit quantization (quantizer chosen on held-out COCO images)
  llm4                 LLM loaded with bitsandbytes 4-bit (vision tower stays bf16); all configs of a process must agree

Usage:
  python exp2.py calib2                         # activation ranges + low-bit quantizers from COCO
  python exp2.py calibpca                       # same as `exp.py calib`, but honours LLM4=1 (for 7B)
  python exp2.py run [--bench rwqa|vizwiz|textvqa] [--subset N] <config> ...
  python exp2.py xval                           # PCA fitted on half of RealWorldQA, evaluated on the other half
"""
import io
import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

import exp
from exp import (MODEL, OUT, PCA_PATH, FACTOR, MIN_PIX, NATIVE, JPEG_CAP, N_CALIB_FIT, N_CALIB_HELD,
                 visual_of, Codec, install_codec, encode_only)

ACT_PATH = os.path.join(OUT, "act_calib.pt")
if os.environ.get("GPU_FRAC"):             # cap this process so that a co-running job is not the one that runs out
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))
LOWBIT_PATH = os.path.join(OUT, "lowbit.pt")
LLM4_ENV = os.environ.get("LLM4") == "1"
N_ACT_CALIB = 100
NBINS = 1 << 20
LOWBIT_COMBOS = [(512, 4), (1024, 2), (1024, 4), (2048, 2), (256, 4), (512, 2)]


# ----------------------------------------------------------------- model, processors, images
def load_model(llm4=False):
    from transformers import Qwen2VLForConditionalGeneration
    kw = dict(torch_dtype=torch.bfloat16, device_map="cuda")
    if llm4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"])
    return Qwen2VLForConditionalGeneration.from_pretrained(MODEL, **kw).eval()


_procs = {}


def budget_of(res):
    if res == "native":
        return None
    return 448 * 448 if res == "b448" else int(res[1:]) ** 2


def proc_for(res):
    from transformers import AutoProcessor
    if res not in _procs:
        if res == "native":
            _procs[res] = AutoProcessor.from_pretrained(MODEL, min_pixels=NATIVE[0], max_pixels=NATIVE[1])
        else:
            _procs[res] = AutoProcessor.from_pretrained(MODEL, min_pixels=MIN_PIX, max_pixels=budget_of(res))
    return _procs[res]


def fit_budget(img, budget):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    w, h = img.size
    nh, nw = smart_resize(h, w, factor=FACTOR, min_pixels=MIN_PIX, max_pixels=budget)
    return img.convert("RGB").resize((nw, nh), Image.BICUBIC)


def jpeg_cap(img, cap):
    """Highest JPEG quality whose file fits in `cap` bytes (quality 1 if nothing fits)."""
    lo, hi, best = 1, 95, None
    while lo <= hi:
        q = (lo + hi) // 2
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        if buf.tell() <= cap:
            best, lo = (q, buf.getvalue()), q + 1
        else:
            hi = q - 1
    if best is None:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=1)
        best = (1, buf.getvalue())
    q, data = best
    return Image.open(io.BytesIO(data)).convert("RGB"), q, len(data)


@torch.inference_mode()
def answer(model, proc, img, prompt, max_new):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()


# ----------------------------------------------------------------- encoder quantization (emulated)
LTYPES = ("pe", "qkv", "proj", "fc1", "fc2")


def ltype(name):
    if name.startswith("patch_embed"):
        return "pe"
    for s in ("qkv", "proj", "fc1", "fc2"):
        if name.endswith("." + s):
            return s
    raise ValueError(name)


def _chan_view(mod, v):
    return v.view(1, -1, 1, 1, 1) if isinstance(mod, torch.nn.Conv3d) else v


def _chan_minmax(mod, xf):
    if isinstance(mod, torch.nn.Conv3d):
        return xf.amin(dim=(0, 2, 3, 4)), xf.amax(dim=(0, 2, 3, 4))
    flat = xf.reshape(-1, xf.shape[-1])
    return flat.amin(0), flat.amax(0)


_ACT_TAG = {}


def load_act_tag(tag):
    if tag not in _ACT_TAG:
        _ACT_TAG[tag] = torch.load(os.path.join(OUT, f"act_calib_{tag}.pt"))
    return _ACT_TAG[tag]


class EncQuant2:
    """Same weight scheme as exp.EncQuant; activation scheme selectable per module."""

    def __init__(self, model):
        self.named = [(n, m) for n, m in visual_of(model).named_modules()
                      if isinstance(m, (torch.nn.Linear, torch.nn.Conv3d)) and not n.startswith("merger")]
        self.orig = [m.weight.data.clone() for _, m in self.named]
        self.hooks = []

    def param_share(self):
        tot = {t: 0 for t in LTYPES}
        for n, m in self.named:
            tot[ltype(n)] += sum(p.numel() for p in m.parameters())
        s = sum(tot.values())
        return {t: v / s for t, v in tot.items()}, s

    def set_weights(self, on):
        for (_, m), w0 in zip(self.named, self.orig):
            if on:
                flat = w0.float().reshape(w0.shape[0], -1)
                s = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
                m.weight.data = (torch.round(flat / s).clamp_(-127, 127) * s).reshape(w0.shape).to(w0.dtype)
            else:
                m.weight.data = w0.clone()

    def clear_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def set_acts(self, act, calib=None):
        self.clear_hooks()
        if act is None:
            return
        for n, m in self.named:
            spec = self._spec(act, n, m, calib)
            if spec is not None:
                self.hooks.append(m.register_forward_pre_hook(self._hook(spec)))

    @staticmethod
    def _spec(act, name, mod, calib):
        t = ltype(name)
        if act in ("a32", "a16", "a8"):
            return ("dyn", int(act[1:]))
        if act in ("a8cal9999", "a8cal999"):
            lo, hi = calib["q" + act[5:]][name]
            return ("fix", torch.tensor(lo, device="cuda"), torch.tensor(hi, device="cuda"))
        if act.startswith("a8ch_"):         # a8ch_<tag> / a8ch_<tag>100: ranges from act_calib_<tag>.pt (calibact)
            tag = act[5:]
            key = "ch500"
            if tag.endswith("100"):
                tag, key = tag[:-3], "ch100"
            lo, hi = load_act_tag(tag)[key][name]
            return ("fix", _chan_view(mod, lo.cuda()), _chan_view(mod, hi.cuda()))
        if act == "a8ch":
            lo, hi = calib["ch"][name]
            return ("fix", _chan_view(mod, lo.cuda()), _chan_view(mod, hi.cuda()))
        if act.startswith("a8only_"):
            assert act[7:] in LTYPES
            return ("dyn", 8) if t == act[7:] else None
        if act.startswith("amix_"):
            hi16 = act.split("_")[1:]
            assert all(x in LTYPES for x in hi16)
            return ("dyn", 16 if t in hi16 else 8)
        raise SystemExit(f"unknown activation scheme: {act}")

    @staticmethod
    def _hook(spec):
        if spec[0] == "dyn":
            bits = spec[1]

            def pre(mod, args):
                x = args[0]
                xf = x.float()
                if bits >= 32:
                    return (xf.to(x.dtype),) + tuple(args[1:])
                lo, hi = xf.min(), xf.max()
                sc = (hi - lo).clamp_min(1e-8) / float(2 ** bits - 1)
                return (((torch.round((xf - lo) / sc)) * sc + lo).to(x.dtype),) + tuple(args[1:])
        else:
            lo, hi = spec[1], spec[2]
            sc = (hi - lo).clamp_min(1e-8) / 255.0

            def pre(mod, args):
                x = args[0]
                xf = torch.maximum(torch.minimum(x.float(), hi), lo)
                return (((torch.round((xf - lo) / sc)) * sc + lo).to(x.dtype),) + tuple(args[1:])
        return pre


# ----------------------------------------------------------------- low-bit feature codec
def qround(z, bits, clip, midrise):
    """Uniform quantizer, one scale per image. midtread: 2^bits - 1 levels around 0. midrise: 2^bits levels."""
    m = z.abs().max() if clip is None else torch.minimum(z.abs().max(), clip * z.std())
    m = m.clamp_min(1e-8)
    if midrise:
        L = 2 ** bits
        s = 2 * m / L
        return (torch.floor(z / s).clamp_(-L // 2, L // 2 - 1) + 0.5) * s
    n = 2 ** (bits - 1) - 1
    s = m / n
    return torch.round(z / s).clamp_(-n, n) * s


class Codec2:
    def __init__(self, k, bits, pca, q):
        self.k, self.bits, self.pca, self.q = k, bits, pca, q
        self.nbytes = self.ntok = 0

    def __call__(self, h):
        self.ntok = h.shape[0]
        mu, V, sd = self.pca["mu"], self.pca["V"][:, :self.k], self.pca["sd"][:self.k]
        z = (h.float() - mu) @ V
        if self.q["whiten"]:
            z = z / sd
        z = qround(z, self.bits, self.q["clip"], self.q["midrise"])
        self.nbytes = math.ceil(z.numel() * self.bits / 8) + 16
        if self.q["whiten"]:
            z = z * sd
        return (z @ V.T + mu).to(h.dtype)


def load_lowbit():
    d = {}
    for p in (LOWBIT_PATH, LOWBIT_PATH.replace("lowbit.pt", "lowbit_extra.pt")):
        if os.path.exists(p):
            d.update(torch.load(p)["chosen"])
    return d


def load_pca(path=PCA_PATH):
    blob = torch.load(path)
    return {k: blob[k].cuda() for k in ("mu", "V", "sd")}, blob["quant"]


def fit_pca(X):
    """X: (tokens, 5120) on cuda, double. Returns mu, V, sd (float) and eigenvalues."""
    mu = X.double().mean(0).cuda()          # X may stay on the CPU; only chunks go to the GPU
    C = torch.zeros(X.shape[1], X.shape[1], dtype=torch.float64, device="cuda")
    for a in range(0, X.shape[0], 8192):
        xc = X[a:a + 8192].cuda().double() - mu
        C += xc.T @ xc
    C /= X.shape[0] - 1
    lam, V = torch.linalg.eigh(C)
    lam, V = lam.flip(0).clamp_min(0), V.flip(1)
    return dict(mu=mu.float(), V=V.float(), sd=lam.sqrt().clamp_min(1e-6).float()), lam


# ----------------------------------------------------------------- config
def parse(config):
    c = dict(res="b448", jpeg=None, encw=False, act=None, k=None, bits=None, int8=False, mode="id", llm4=False,
             pca_tag=None)
    if "@" in config:                       # "<config>@<tag>" uses out/<model>/pca_<tag>.pt instead of pca.pt
        config, c["pca_tag"] = config.split("@")
    for part in config.split("+"):
        if part == "native" or part == "b448" or (part[0] == "r" and part[1:].isdigit()):
            c["res"] = part
        elif part == "jpeg":
            c["jpeg"] = JPEG_CAP
        elif part.startswith("jpeg"):
            c["jpeg"] = int(part[4:]) * 1000
        elif part == "encw":
            c["encw"] = True
        elif part == "encwa":
            c["encw"], c["act"] = True, "a8"
        elif part == "llm4":
            c["llm4"] = True
        elif part[0] == "a" and (part[1:3] in ("32", "16", "8c", "8o", "mi") or part == "a8"):
            c["act"] = part
        elif part == "int8":
            c.update(mode="codec", int8=True)
        elif part.startswith("pca") and "b" in part:
            k, b = part[3:].split("b")
            c.update(mode="codec2", k=int(k), bits=int(b))
        elif part.startswith("pca"):
            fp = part.endswith("fp")
            c.update(mode="codec", k=int(part[3:].rstrip("fp")), int8=not fp)
        else:
            raise SystemExit(f"unknown config part: {part}")
    return c


# ----------------------------------------------------------------- benchmarks
class Bench:
    """rwqa: lmms-lab/RealWorldQA test, exact match (exp.score), question as the prompt.
    vizwiz: lmms-lab/VizWiz-VQA val; textvqa: lmms-lab/textvqa validation. Prompt and scoring follow
    lmms-eval (tasks/vizwiz_vqa, tasks/textvqa; commit bd14194): VQA accuracy with EvalAIAnswerProcessor.
    More than 2000 questions -> 2000 drawn with numpy default_rng(0).permutation."""
    SPEC = {
        "vizwiz": ("lmms-lab/VizWiz-VQA", "val",
                   "\nWhen the provided information is insufficient, respond with 'Unanswerable'."
                   "\nAnswer the question using a single word or phrase."),
        "textvqa": ("lmms-lab/textvqa", "validation", "\nAnswer the question using a single word or phrase."),
    }

    def __init__(self, name, subset=None):
        self.name = name
        if name == "rwqa":
            from datasets import load_dataset
            self.ds = load_dataset("lmms-lab/RealWorldQA", split="test")
            self.n, self.max_new, self.n_total = len(self.ds), 16, len(self.ds)
            return
        import pyarrow as pa
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download, list_repo_files
        from lmms_vqa_eval_metric import EvalAIAnswerProcessor
        repo, split, self.post = self.SPEC[name]
        files = sorted(f for f in list_repo_files(repo, repo_type="dataset") if f.startswith(f"data/{split}-"))
        tab = pa.concat_tables([pq.read_table(hf_hub_download(repo, f, repo_type="dataset")) for f in files])
        self.n_total = tab.num_rows
        idx = np.random.default_rng(0).permutation(tab.num_rows)
        idx = idx[:2000] if tab.num_rows > 2000 else np.arange(tab.num_rows)
        if subset:
            idx = idx[:subset]
        self.idx = idx
        self.rows = tab.take(pa.array(idx)).to_pylist()
        self.n, self.max_new = len(self.rows), 128
        self.proc_ans = EvalAIAnswerProcessor()

    def get(self, i):
        """-> image, prompt, ground truth, id"""
        if self.name == "rwqa":
            d = self.ds[i]
            return d["image"].convert("RGB"), d["question"].strip(), d["answer"], i
        r = self.rows[i]
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        return img, r["question"].capitalize() + self.post, r["answers"], r["question_id"]

    def score(self, pred, gt):
        if self.name == "rwqa":
            return exp.score(pred, gt)
        res = self.proc_ans(pred)
        ans = [self.proc_ans(a) for a in gt]
        acc = [min(1.0, sum(1 for j, o in enumerate(ans) if j != i and o == res) / 3) for i in range(len(ans))]
        return float(np.mean(acc)) if acc else 0.0


# ----------------------------------------------------------------- run
_pca_cache = {}


def make_codec(c, pca, quant, lowbit):
    if c["pca_tag"]:
        if c["pca_tag"] not in _pca_cache:
            _pca_cache[c["pca_tag"]] = load_pca(os.path.join(OUT, f"pca_{c['pca_tag']}.pt"))[0]
        pca = _pca_cache[c["pca_tag"]]
    if c["mode"] == "codec":
        return Codec("codec", c["k"], c["int8"], pca, quant["pca"] if c["k"] is not None else quant["raw"])
    if c["mode"] == "codec2":
        return Codec2(c["k"], c["bits"], pca, lowbit[(c["k"], c["bits"])])
    return Codec("id")


def run(args):
    bench, subset = "rwqa", None
    while args and args[0].startswith("--"):
        if args[0] == "--bench":
            bench = args[1]
        elif args[0] == "--subset":
            subset = int(args[1])
        else:
            raise SystemExit(args[0])
        args = args[2:]
    configs = args
    parsed = [parse(c) for c in configs]
    llm4 = LLM4_ENV or any(c["llm4"] for c in parsed)
    assert LLM4_ENV or all(c["llm4"] == llm4 for c in parsed), "llm4 must be the same for all configs of a process"
    outdir = OUT if bench == "rwqa" and not subset else os.path.join(OUT, bench + (f"-first{subset}" if subset else ""))
    os.makedirs(outdir, exist_ok=True)
    data = Bench(bench, subset)
    print(f"bench {bench} n={data.n} of {data.n_total} llm4={llm4} out={outdir}", flush=True)
    model = load_model(llm4)
    encq = EncQuant2(model)
    pca, quant = load_pca() if os.path.exists(PCA_PATH) else (None, None)
    lowbit = load_lowbit()
    calib = torch.load(ACT_PATH) if os.path.exists(ACT_PATH) else None
    for config, c in zip(configs, parsed):
        path = os.path.join(outdir, config + ".jsonl")
        if os.path.exists(path):
            print("skip (exists)", config, flush=True)
            continue
        codec = make_codec(c, pca, quant, lowbit)
        install_codec(model, codec)
        encq.set_weights(c["encw"])
        encq.set_acts(c["act"], calib)
        proc = proc_for(c["res"])
        t0, tot, rows = time.time(), 0.0, []
        for i in range(data.n):
            img, prompt, gt, qid = data.get(i)
            meta = {}
            if c["res"] != "native":
                img = fit_budget(img, budget_of(c["res"]))
                if c["jpeg"]:
                    img, meta["jpeg_q"], meta["jpeg_bytes"] = jpeg_cap(img, c["jpeg"])
            pred = answer(model, proc, img, prompt, data.max_new)
            s = data.score(pred, gt)
            tot += s
            rows.append(dict(i=i, qid=qid, pred=pred, gt=gt, ok=s, ntok=codec.ntok, feat_bytes=codec.nbytes, **meta))
            if (i + 1) % 100 == 0:
                print(f"{config} {i + 1}/{data.n} acc={tot / (i + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        with open(path + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        print(f"DONE {config} acc={tot / data.n:.4f} n={data.n} "
              f"ntok_mean={np.mean([r['ntok'] for r in rows]):.1f} "
              f"bytes_mean={np.mean([r['feat_bytes'] for r in rows]):.0f} {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------- calibration
def coco_stream(n):
    from datasets import load_dataset
    ds = load_dataset(os.environ.get("CALIB", "lmms-lab/COCO-Caption2017"), split="val", streaming=True)
    for i, d in enumerate(ds):
        if i >= n:
            break
        yield i, fit_budget(d["image"].convert("RGB"), 448 * 448)


def calib2():
    """(a) activation ranges of every quantized encoder layer from the first 100 COCO val images
           (encoder weights already 8-bit, activations not quantized while collecting);
       (b) low-bit feature quantizers chosen by reconstruction error on COCO val images 500..599
           (the held-out images of exp.py calib; not in the PCA fit, not in any test set)."""
    model = load_model(LLM4_ENV)
    proc = proc_for("b448")
    encq = EncQuant2(model)
    share, total = encq.param_share()
    print("layer names:", [n for n, _ in encq.named][:6], "... count", len(encq.named), flush=True)
    print("parameter share by layer type:", {t: round(v, 4) for t, v in share.items()}, "total", total, flush=True)
    codec = Codec("collect")
    install_codec(model, codec)
    imgs, held_imgs = [], []
    for i, img in coco_stream(N_CALIB_FIT + N_CALIB_HELD):
        if i < N_ACT_CALIB:
            imgs.append(img)
        elif i >= N_CALIB_FIT:
            held_imgs.append(img)
    print("coco images", len(imgs), len(held_imgs), flush=True)

    # (b) held-out features with the unquantized encoder
    for img in held_imgs:
        encode_only(model, proc, img)
    held = codec.buf
    codec.buf = []
    codec.mode = "id"

    # (a) pass 1: global and per-channel min/max
    encq.set_weights(True)
    st = {n: dict(lo=math.inf, hi=-math.inf, clo=None, chi=None) for n, _ in encq.named}

    def h1(name):
        def pre(mod, args):
            xf = args[0].float()
            s = st[name]
            s["lo"], s["hi"] = min(s["lo"], float(xf.min())), max(s["hi"], float(xf.max()))
            lo, hi = _chan_minmax(mod, xf)
            s["clo"] = lo if s["clo"] is None else torch.minimum(s["clo"], lo)
            s["chi"] = hi if s["chi"] is None else torch.maximum(s["chi"], hi)
        return pre
    hooks = [m.register_forward_pre_hook(h1(n)) for n, m in encq.named]
    for img in imgs:
        encode_only(model, proc, img)
    for h in hooks:
        h.remove()

    # pass 2: histograms -> percentiles
    hist = {n: torch.zeros(NBINS, dtype=torch.float64) for n, _ in encq.named}   # on the CPU to save GPU memory

    def h2(name):
        def pre(mod, args):
            hist[name] += torch.histc(args[0].float().flatten(), bins=NBINS, min=st[name]["lo"], max=st[name]["hi"]).double().cpu()
        return pre
    hooks = [m.register_forward_pre_hook(h2(n)) for n, m in encq.named]
    for img in imgs:
        encode_only(model, proc, img)
    for h in hooks:
        h.remove()
    encq.set_weights(False)

    def pct(name, p):
        cdf = hist[name].cumsum(0) / hist[name].sum()
        j = int(torch.searchsorted(cdf, torch.tensor(p, dtype=torch.float64)))
        j = min(j, NBINS - 1)
        return st[name]["lo"] + (j + 0.5) * (st[name]["hi"] - st[name]["lo"]) / NBINS
    out = dict(q9999={}, q999={}, ch={}, minmax={}, n_images=len(imgs), share=share, total_params=total)
    for n, _ in encq.named:
        out["q9999"][n] = (pct(n, 1e-4), pct(n, 1 - 1e-4))
        out["q999"][n] = (pct(n, 1e-3), pct(n, 1 - 1e-3))
        out["ch"][n] = (st[n]["clo"].cpu(), st[n]["chi"].cpu())
        out["minmax"][n] = (st[n]["lo"], st[n]["hi"])
    torch.save(out, ACT_PATH)
    for n in [encq.named[i][0] for i in (0, 1, 2, 3, 4, len(encq.named) // 2, len(encq.named) - 1)]:
        print(f"range {n}: minmax {out['minmax'][n][0]:.2f}..{out['minmax'][n][1]:.2f} "
              f"q9999 {out['q9999'][n][0]:.2f}..{out['q9999'][n][1]:.2f} q999 {out['q999'][n][0]:.2f}..{out['q999'][n][1]:.2f}", flush=True)

    # (b) choose low-bit quantizers
    pca, _ = load_pca()
    var = float(torch.cat(held).var())
    cands = [dict(whiten=w, clip=c, midrise=r) for w in (True, False)
             for c in (None, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0) for r in (False, True)]

    def mse(k, b, q):
        tot = cnt = 0.0
        for h in held:
            h = h.cuda()
            r = Codec2(k, b, pca, q)(h).float()
            tot += float(((r - h) ** 2).sum())
            cnt += h.numel()
        return tot / cnt
    chosen, report = {}, {}
    for k, b in LOWBIT_COMBOS:
        errs = [(mse(k, b, q), q) for q in cands]
        e, q = min(errs, key=lambda t: t[0])
        chosen[(k, b)], report[(k, b)] = q, [(float(x), y) for x, y in errs]
        print(f"lowbit k={k} bits={b}: chosen {q} mse {e:.6f} (relative {e / var:.4f})", flush=True)
    torch.save(dict(chosen=chosen, report=report, var=var), LOWBIT_PATH)
    print("CALIB2_DONE", flush=True)


def calibpca():
    """exp.calib with load_model (so that LLM4=1 works for 7B). Same data, same selection rule."""
    model = load_model(LLM4_ENV)
    proc = proc_for("b448")
    codec = Codec("collect")
    install_codec(model, codec)
    for i, img in coco_stream(N_CALIB_FIT + N_CALIB_HELD):
        encode_only(model, proc, img)
    fit, held = codec.buf[:N_CALIB_FIT], codec.buf[N_CALIB_FIT:]
    X = torch.cat(fit)
    pca, lam = fit_pca(X)
    print("fit tokens", X.shape[0], "explained variance at k:",
          {k: round(float(lam[:k].sum() / lam.sum()), 4) for k in (32, 64, 128, 256, 512, 1024, 2048)}, flush=True)

    def mse(k, q, int8=True):
        tot = cnt = 0.0
        for h in held:
            h = h.cuda()
            r = Codec("codec", k, int8, pca, q)(h).float()
            tot += float(((r - h) ** 2).sum())
            cnt += h.numel()
        return tot / cnt
    cands = [dict(whiten=w, clip=c) for w in (False, True) for c in (None, 3.0, 4.0, 6.0, 8.0)]
    best_pca = min(cands, key=lambda q: mse(256, q))
    best_raw = min([q for q in cands if not q["whiten"]], key=lambda q: mse(None, q))
    var = float(torch.cat(held).var())
    report = {f"k{k} int8 (chosen)": mse(k, best_pca) for k in (128, 256, 512, 1024, 2048)}
    for name, v in report.items():
        print(f"mse {name}: {v:.6f} (relative {v / var:.4f})", flush=True)
    print("chosen pca quantizer", best_pca, "raw quantizer", best_raw, flush=True)
    torch.save(dict(mu=pca["mu"].cpu(), V=pca["V"].cpu(), sd=pca["sd"].cpu(),
                    quant=dict(pca=best_pca, raw=best_raw), report=report, var=var,
                    src="lmms-lab/COCO-Caption2017", n_fit=N_CALIB_FIT, n_held=N_CALIB_HELD), PCA_PATH)
    print("CALIBPCA_DONE", flush=True)


# ----------------------------------------------------------------- PCA fitted on RealWorldQA itself (2-fold)
def xval(ks=(256, 128)):
    data = Bench("rwqa")
    model = load_model(False)
    proc = proc_for("b448")
    _, quant = load_pca()
    codec = Codec("collect")
    install_codec(model, codec)
    imgs = []
    for i in range(data.n):
        img = fit_budget(data.get(i)[0], 448 * 448)
        encode_only(model, proc, img)
    feats = [b.half() for b in codec.buf]
    perm = np.random.default_rng(0).permutation(data.n)
    folds = [np.sort(perm[:data.n // 2]), np.sort(perm[data.n // 2:])]
    pcas = []
    for f in folds:
        X = torch.cat([feats[i] for i in f]).cuda().double()
        p, lam = fit_pca(X)
        pcas.append(p)
        print("fold fit images", len(f), "tokens", X.shape[0], "explained variance:",
              {k: round(float(lam[:k].sum() / lam.sum()), 4) for k in (128, 256, 512)}, flush=True)
        del X
    fold_of = np.zeros(data.n, dtype=int)
    fold_of[folds[1]] = 1
    for k in ks:
        path = os.path.join(OUT, f"xpca{k}.jsonl")
        if os.path.exists(path):
            print("skip (exists)", path, flush=True)
            continue
        rows, tot, t0 = [], 0, time.time()
        for i in range(data.n):
            img, prompt, gt, qid = data.get(i)
            # the PCA used for question i was fitted on the fold that does not contain i
            c = Codec("codec", k, True, pcas[1 - fold_of[i]], quant["pca"])
            install_codec(model, c)
            pred = answer(model, proc, fit_budget(img, 448 * 448), prompt, data.max_new)
            s = data.score(pred, gt)
            tot += s
            rows.append(dict(i=i, qid=qid, pred=pred, gt=gt, ok=s, ntok=c.ntok, feat_bytes=c.nbytes,
                             fold=int(fold_of[i])))
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"DONE xpca{k} acc={tot / data.n:.4f} n={data.n} {time.time() - t0:.0f}s", flush=True)


def lowbit_extra(combos):
    """Choose quantizers for more (K, bits) pairs with the rule of calib2 (COCO val images 500..599)."""
    model = load_model(LLM4_ENV)
    proc = proc_for("b448")
    codec = Codec("collect")
    install_codec(model, codec)
    for i, img in coco_stream(N_CALIB_FIT + N_CALIB_HELD):
        if i >= N_CALIB_FIT:
            encode_only(model, proc, img)
    held = codec.buf
    pca, _ = load_pca()
    var = float(torch.cat(held).var())
    cands = [dict(whiten=w, clip=c, midrise=r) for w in (True, False)
             for c in (None, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0) for r in (False, True)]
    path = LOWBIT_PATH.replace("lowbit.pt", "lowbit_extra.pt")
    chosen = torch.load(path)["chosen"] if os.path.exists(path) else {}
    for k, b in combos:
        errs = []
        for q in cands:
            tot = cnt = 0.0
            for h in held:
                h = h.cuda()
                r = Codec2(k, b, pca, q)(h).float()
                tot += float(((r - h) ** 2).sum())
                cnt += h.numel()
            errs.append((tot / cnt, q))
        e, q = min(errs, key=lambda t: t[0])
        chosen[(k, b)] = q
        print(f"lowbit k={k} bits={b}: chosen {q} mse {e:.6f} (relative {e / var:.4f})", flush=True)
    torch.save(dict(chosen=chosen, var=var), path)
    print("LOWBIT_EXTRA_DONE", flush=True)


def fitpca_viz():
    """pca_viz.pt: PCA fitted on the first 500 VizWiz train images (Multimodal-Fatima/VizWiz_train, streaming).
    pca_mix.pt: PCA fitted on those 500 plus the 500 COCO val images used for pca.pt.
    The quantizer settings are those of pca.pt (not re-selected)."""
    from datasets import load_dataset
    model = load_model(LLM4_ENV)
    proc = proc_for("b448")
    codec = Codec("collect")
    install_codec(model, codec)
    ds = load_dataset("Multimodal-Fatima/VizWiz_train", split="train", streaming=True)
    names, n = [], 0
    for d in ds:
        if n == 0:
            print("columns", [k for k in d.keys()], {k: v for k, v in d.items() if k != "image" and not isinstance(v, (list, dict))}, flush=True)
        names.append(str(d.get("filename", d.get("id", ""))))
        encode_only(model, proc, fit_budget(d["image"].convert("RGB"), 448 * 448))
        n += 1
        if n >= 500:
            break
    print("vizwiz train images", n, "first names", names[:3], "last", names[-1], flush=True)
    viz = codec.buf
    codec.buf = []
    for i, img in coco_stream(N_CALIB_FIT):
        encode_only(model, proc, img)
    coco = codec.buf
    blob = torch.load(PCA_PATH)
    for tag, feats in (("viz", viz), ("mix", viz + coco)):
        X = torch.cat(feats)
        pca, lam = fit_pca(X)
        print(tag, "fit tokens", X.shape[0], "explained variance at k:",
              {k: round(float(lam[:k].sum() / lam.sum()), 4) for k in (128, 256, 512, 1024, 2048)}, flush=True)
        torch.save(dict(mu=pca["mu"].cpu(), V=pca["V"].cpu(), sd=pca["sd"].cpu(), quant=blob["quant"],
                        src=tag, names=names), os.path.join(OUT, f"pca_{tag}.pt"))
        del X
    print("FITPCA_DONE", flush=True)


def train_images(src, n):
    """First n distinct calibration images at the 448 budget.
    coco: the COCO val images of calib2; viz: Multimodal-Fatima/VizWiz_train (as fitpca_viz);
    tvqa: lmms-lab/textvqa train split (distinct image_id; val is a separate split)."""
    from datasets import load_dataset
    if src == "coco":
        for i, img in coco_stream(n):
            yield f"coco{i}", img
        return
    repo = {"viz": "Multimodal-Fatima/VizWiz_train", "tvqa": "lmms-lab/textvqa"}[src]
    ds = load_dataset(repo, split="train", streaming=True)
    seen, first = set(), True
    for d in ds:
        if first:
            print("columns", list(d.keys()), flush=True)
            first = False
        key = str(d.get("image_id", d.get("filename", d.get("id", len(seen)))))
        if key in seen:
            continue
        seen.add(key)
        yield key, fit_budget(d["image"].convert("RGB"), 448 * 448)
        if len(seen) >= n:
            return


def calibact(src):
    """act_calib_<src>.pt: per-channel min/max of every quantized encoder layer input (encoder weights 8-bit,
    activations not quantized while collecting, as in calib2) over the first 100 (ch100) and 500 (ch500) images."""
    model = load_model(LLM4_ENV)
    proc = proc_for("b448")
    encq = EncQuant2(model)
    encq.set_weights(True)
    st = {n: [None, None] for n, _ in encq.named}

    def h1(name):
        def pre(mod, args):
            lo, hi = _chan_minmax(mod, args[0].float())
            s = st[name]
            s[0] = lo if s[0] is None else torch.minimum(s[0], lo)
            s[1] = hi if s[1] is None else torch.maximum(s[1], hi)
        return pre
    hooks = [m.register_forward_pre_hook(h1(n)) for n, m in encq.named]
    out, names = {}, []
    for key, img in train_images(src, 500):
        encode_only(model, proc, img)
        names.append(key)
        if len(names) in (100, 500):
            out[f"ch{len(names)}"] = {n: (st[n][0].cpu().clone(), st[n][1].cpu().clone()) for n, _ in encq.named}
    for h in hooks:
        h.remove()
    assert len(names) == 500 and len(set(names)) == 500, len(names)
    out["names"] = names
    print(src, "images", len(names), "first", names[:3], "last", names[-1], flush=True)
    if os.path.exists(ACT_PATH):            # compare with the COCO-100 ranges used by a8ch
        ref = torch.load(ACT_PATH)["ch"]
        for k in ("ch100", "ch500"):
            w = [float(((out[k][n][1] - out[k][n][0]) / (ref[n][1] - ref[n][0]).clamp_min(1e-8)).median()) for n, _ in encq.named]
            d = max(float((out[k][n][0] - ref[n][0]).abs().max()) + float((out[k][n][1] - ref[n][1]).abs().max()) for n, _ in encq.named)
            byt = {}
            for (n, _), x in zip(encq.named, w):
                byt.setdefault(ltype(n), []).append(x)
            print(k, "range width / COCO-100 width (median over channels, mean over layers of a type):",
                  {t: round(float(np.mean(v)), 3) for t, v in byt.items()}, "max abs difference of bounds", round(d, 5), flush=True)
    torch.save(out, os.path.join(OUT, f"act_calib_{src}.pt"))
    print("CALIBACT_DONE", src, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "calibact":
        calibact(sys.argv[2])
        raise SystemExit
    if cmd == "lowbit":
        lowbit_extra([tuple(int(x) for x in a.split(":")) for a in sys.argv[2:]])
        raise SystemExit
    if cmd == "fitpca_viz":
        fitpca_viz()
        raise SystemExit
    if cmd == "calib2":
        calib2()
    elif cmd == "calibpca":
        calibpca()
    elif cmd == "xval":
        xval()
    elif cmd == "run":
        run(sys.argv[2:])
    else:
        raise SystemExit(cmd)
