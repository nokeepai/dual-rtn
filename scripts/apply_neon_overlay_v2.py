#!/usr/bin/env python3
"""Standalone bit-exact applier for DeepSeek-V4.1-Flash-1214 Unbound (22.65 MB single-file overlay).

Applies Stage-1 Sign-Damped Dual-RTN weight edits (native FP8 + 4-bit MXFP4 + router gate bias)
and Stage-2 folded low-rank deltas onto native fixed-scale grids with zero runtime overhead,
symlinking all untouched shards (including 197 GB Engram tables and KV-source layers).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from dual_rtn_v2 import dequant_fp8_32x32, dual_rtn_delta_fp8_, dual_rtn_fp4_, dual_rtn_fp8_

PAT_WOB = re.compile(r"^layers\.(\d+)\.attn\.wo_b\.weight$")
PAT_SH = re.compile(r"^layers\.(\d+)\.ffn\.shared_experts\.w2\.weight$")
PAT_EXP = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.w2\.weight$")
PAT_GBIAS = re.compile(r"^layers\.(\d+)\.ffn\.gate\.(?:e_score_correction_bias|bias)$")


def _norm_key(k: str) -> str:
    n = k[len("model."):] if k.startswith("model.") else k
    n = n.replace("self_attn", "attn").replace("mlp", "ffn")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--norm-preserve", action="store_true", default=True)
    ap.add_argument("--extra-delta", "--distill-delta", dest="distill_delta", default="", help="Optional separate delta .safetensors (auto-loaded from --overlay when bundled)")
    ap.add_argument("--delta-alpha", "--distill-alpha", dest="distill_alpha", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    a.head_lora = ""
    a.head_alpha = 0.0

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    ov = load_file(a.overlay)
    dd = load_file(a.distill_delta) if a.distill_delta else ov
    hl = load_file(a.head_lora) if a.head_lora else {}
    dd_sh_layers = {int(k[1:].split(".")[0]) for k in dd if k.endswith(".sh_U") or k.endswith(".U")}
    dd_wob_layers = {int(k[1:].split(".")[0]) for k in dd if k.endswith(".wob_U")}
    dd_gb_layers = {int(k[1:].split(".")[0]) for k in dd if k.endswith(".gate_bias_delta")}

    # Parse per-layer specs (supports both v1 `L{i}.strengths` and v2 `L{i}.s_attn/s_shared/s_routed`)
    layers = {}
    for k in ov:
        if k.endswith(".B"):
            li = int(k[1:-2])
            B = ov[k].float()
            if f"L{li}.s_attn" in ov:
                sa = ov[f"L{li}.s_attn"].float()
                ss = ov[f"L{li}.s_shared"].float()
                sr = ov[f"L{li}.s_routed"].float()
            else:
                st = ov[f"L{li}.strengths"].float()
                sa, ss, sr = float(st[0]), float(st[1]), float(st[2])
            exps = set(ov[f"L{li}.experts"].tolist()) if f"L{li}.experts" in ov else set()
            layers[li] = {"B": B, "attn": sa, "shared": ss, "routed": sr, "experts": exps}

    idx = json.load(open(os.path.join(a.orig, "model.safetensors.index.json")))
    wm = idx["weight_map"]

    def _classify(hf_k: str):
        if hl and (hf_k == "lm_head.weight" or (hf_k.endswith("head.weight") and not hf_k.startswith("mtp."))):
            return ("head", -1, None)
        nk = _norm_key(hf_k)
        m = PAT_WOB.match(nk)
        if m:
            li = int(m.group(1))
            if (li in layers and float(torch.as_tensor(layers[li]["attn"]).max()) > 0) or (li in dd_wob_layers):
                return ("attn", li, None)
        m = PAT_SH.match(nk)
        if m:
            li = int(m.group(1))
            if (li in layers and float(torch.as_tensor(layers[li]["shared"]).max()) > 0) or (li in dd_sh_layers):
                return ("shared", li, None)
        m = PAT_EXP.match(nk)
        if m:
            li, ei = int(m.group(1)), int(m.group(2))
            if li in layers and ei in layers[li]["experts"] and float(torch.as_tensor(layers[li]["routed"]).max()) > 0:
                return ("routed", li, ei)
        m = PAT_GBIAS.match(nk)
        if m:
            li = int(m.group(1))
            if li in dd_gb_layers:
                return ("gbias", li, None)
        return None

    targets = {}
    for hf_k in wm:
        c = _classify(hf_k)
        if c is not None:
            targets[hf_k] = c

    shards_changed = sorted({wm[k] for k in targets})
    for fn in sorted(os.listdir(a.orig)):
        if fn in shards_changed or fn.startswith("."):
            continue
        dst = os.path.join(a.out, fn)
        if os.path.lexists(dst):
            os.remove(dst) if not os.path.isdir(dst) or os.path.islink(dst) else shutil.rmtree(dst)
        os.symlink(os.path.realpath(os.path.join(a.orig, fn)), dst)

    max_u = {"attn": 0.0, "shared": 0.0, "routed": 0.0}
    for sh in shards_changed:
        out_t = {}
        with safe_open(os.path.join(a.orig, sh), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
            keys = list(f.keys())
            for k in keys:
                if k in targets:
                    cls, li, _ei = targets[k]
                    if cls == "head":
                        w = f.get_tensor(k).float().to(a.device)
                        d_h = float(a.head_alpha) * (hl["head_lora_B"].float().to(a.device) @ hl["head_lora_A"].float().to(a.device))
                        out_t[k] = (w + d_h).to(torch.bfloat16).cpu().contiguous()
                        del w, d_h
                        continue
                    if cls == "gbias":
                        w = f.get_tensor(k)
                        db = dd[f"L{li}.gate_bias_delta"].to(dtype=w.dtype)
                        out_t[k] = (w + db).contiguous()
                        continue
                    spec = layers.get(li)
                    w = f.get_tensor(k).to(a.device)
                    s_key = k.replace(".weight", ".weight_scale_inv")
                    if s_key not in keys:
                        s_key = k.replace(".weight", ".scale")
                    sc = f.get_tensor(s_key).to(a.device)
                    if cls == "routed":
                        st = dual_rtn_fp4_(w, sc, spec["B"], spec["routed"], norm_preserve=a.norm_preserve)
                        max_u[cls] = max(max_u[cls], st["undone"])
                    else:
                        if spec is not None and float(torch.as_tensor(spec[cls]).max()) > 0:
                            st = dual_rtn_fp8_(w, sc, spec["B"], spec[cls], norm_preserve=a.norm_preserve)
                            max_u[cls] = max(max_u[cls], st["undone"])
                        if cls == "attn" and li in dd_wob_layers:
                            U = dd[f"L{li}.wob_U"].float().to(a.device)
                            V = dd[f"L{li}.wob_V"].float().to(a.device)
                            u_d = dual_rtn_delta_fp8_(w, sc, U, V, float(a.distill_alpha), iters=16)
                            max_u[cls] = max(max_u[cls], u_d)
                        if cls == "shared" and li in dd_sh_layers:
                            uk = f"L{li}.sh_U" if f"L{li}.sh_U" in dd else f"L{li}.U"
                            vk = f"L{li}.sh_V" if f"L{li}.sh_V" in dd else f"L{li}.V"
                            U = dd[uk].float().to(a.device)
                            V = dd[vk].float().to(a.device)
                            u_d = dual_rtn_delta_fp8_(w, sc, U, V, float(a.distill_alpha), iters=16)
                            max_u[cls] = max(max_u[cls], u_d)
                    out_t[k] = w.cpu()
                    del w, sc
                else:
                    out_t[k] = f.get_tensor(k)
        save_file(out_t, os.path.join(a.out, sh), metadata=meta)
        torch.cuda.empty_cache()

    print(
        f"[apply_v2] baked {len(targets)} tensors across {len(shards_changed)} shards in {time.time()-t0:.1f}s "
        f"max_undone={ {k: round(v, 5) for k, v in max_u.items()} } -> {a.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
