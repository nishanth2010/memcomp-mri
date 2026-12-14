#!/usr/bin/env python3
"""
Vitis AI (vai_q_pytorch) post-training INT8 quantisation of the ResNet-18 backbone + global average pool,
i.e. the 512-value embedding that the feature mask and the integer MLP read. Runs INSIDE the Vitis AI 3.5
PyTorch docker (conda env vitis-ai-pytorch); needs only torch, torchvision and numpy there.

  python vitis_ai/quantize_r18.py --work vitis_ai_work [--calib 400]

Reads <work>/inputs_224.npy, model.pt, sel_embeddings.npz (written by prep_inputs.py).
  1. float check: re-computes the fp32 embeddings and compares them with sel_embeddings.npz;
  2. calibration on --calib training images (quant_mode calib);
  3. quant_mode test: INT8-simulated embeddings of every image -> <work>/q_embeddings.npz (same layout
     as sel_embeddings.npz, so the selection / MLP code reads it unchanged), and the deployable
     <work>/quantized/EmbedNet_int.xmodel (batch 1) for vai_c_xir.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn


class EmbedNet(nn.Module):
    """week-2 train_cnn.Net without its classifier head: body -> global average pool -> flatten."""

    def __init__(self, arch="resnet18"):
        super().__init__()
        import torchvision
        if arch == "resnet18":
            self.body = nn.Sequential(*list(torchvision.models.resnet18().children())[:-2])
        elif arch == "mobilenet_v3_small":
            self.body = torchvision.models.mobilenet_v3_small().features
        else:
            raise ValueError(arch)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        return torch.flatten(self.pool(self.body(x)), 1)


def batches(inputs, rows, bs):
    for s in range(0, len(rows), bs):
        x = torch.from_numpy(np.asarray(inputs[rows[s:s + bs]], np.float32))[:, None]
        yield x.expand(-1, 3, -1, -1).contiguous()


def embed(model, inputs, rows, bs):
    out = []
    with torch.no_grad():
        for x in batches(inputs, rows, bs):
            out.append(model(x).numpy())
    return np.concatenate(out).astype(np.float32)


def export_xmodel(model, inputs, te, qdir):
    """Deployable model. The quantizer records the graph shape of the FIRST forward pass of a quantizer
    instance, and the DPU only runs batch-1 layers: a fresh test-mode quantizer whose only forward pass is
    one image at batch size 1 (otherwise every layer is assigned to the CPU)."""
    from pytorch_nndct.apis import torch_quantizer
    dummy = torch.randn(1, 3, inputs.shape[1], inputs.shape[2])
    q = torch_quantizer("test", model, (dummy,), output_dir=qdir, device=torch.device("cpu"))
    with torch.no_grad():
        q.quant_model(next(batches(inputs, te[:1], 1)))
    q.export_xmodel(output_dir=qdir, deploy_check=False)
    print("xmodel exported at batch size 1", flush=True)


def save_q_embeddings(work, z, qm, inputs, bs, rep):
    """INT8-simulated embeddings of every image -> q_embeddings.npz, written to a temporary file, read back
    and checked, then renamed (a half-written file can never be left under the final name)."""
    out = {k: np.asarray(v) for k, v in z.items()}
    for part in ("train", "holdout", "test"):
        out[f"{part}_emb"] = embed(qm, inputs, z[f"{part}_index"], bs)
        print(f"INT8 embeddings: {part} {out[part + '_emb'].shape}", flush=True)
    qe, fe = out["test_emb"], z["test_emb"].astype(np.float32)
    rep["int8_vs_fp32_test_rel_rmse"] = float(np.sqrt(((qe - fe) ** 2).mean()) / (np.sqrt((fe ** 2).mean()) + 1e-12))
    rep["int8_vs_fp32_test_corr"] = float(np.corrcoef(qe.ravel(), fe.ravel())[0, 1])
    final = os.path.join(work, "q_embeddings.npz")
    tmp = os.path.join(work, "q_embeddings.tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
        fh.flush()
        os.fsync(fh.fileno())
    chk = np.load(tmp, allow_pickle=True)
    assert all(np.array_equal(chk[k], out[k]) for k in ("train_emb", "holdout_emb", "test_emb")), "read-back check failed"
    chk.close()
    if os.path.exists(final):
        os.remove(final)
    os.rename(tmp, final)
    rep["q_embeddings_bytes"] = os.path.getsize(final)
    print(f"q_embeddings.npz written and verified ({rep['q_embeddings_bytes']} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="vitis_ai_work")
    ap.add_argument("--calib", type=int, default=400)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--float-only", action="store_true", help="only the fp32 re-check (no Vitis AI needed)")
    ap.add_argument("--export-only", action="store_true",
                    help="only re-export the deployable batch-1 xmodel from the existing calibration")
    ap.add_argument("--emb-only", action="store_true",
                    help="only re-create q_embeddings.npz from the existing calibration (no calibration, no xmodel export)")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    inputs = np.load(os.path.join(a.work, "inputs_224.npy"), mmap_mode="r")
    z = dict(np.load(os.path.join(a.work, "sel_embeddings.npz"), allow_pickle=True))
    ck = torch.load(os.path.join(a.work, "model.pt"), map_location="cpu")
    model = EmbedNet(ck.get("arch", "resnet18")).eval()
    body = {k: v for k, v in ck["state_dict"].items() if k.startswith("body.")}
    missing, unexpected = model.load_state_dict(body, strict=False)
    assert not unexpected and all(k.startswith("pool") for k in missing), (missing, unexpected)
    rep = {}
    t0 = time.time()
    te = z["test_index"]
    if a.export_only:
        export_xmodel(model, inputs, te, os.path.join(a.work, "quantized"))
        return
    if a.emb_only:
        from pytorch_nndct.apis import torch_quantizer
        dummy = torch.randn(1, 3, inputs.shape[1], inputs.shape[2])
        q = torch_quantizer("test", model, (dummy,), output_dir=os.path.join(a.work, "quantized"), device=torch.device("cpu"))
        save_q_embeddings(a.work, z, q.quant_model, inputs, a.bs, rep)
        print(json.dumps(rep, indent=1))
        return
    e32 = embed(model, inputs, te, a.bs)
    ref = z["test_emb"].astype(np.float32)
    rep["fp32_vs_recorded_max_rel"] = float(np.abs(e32 - ref).max() / (np.abs(ref).max() + 1e-12))
    print(f"fp32 re-check: max |diff| / max |emb| = {rep['fp32_vs_recorded_max_rel']:.2e} "
          f"(recorded embeddings were computed under fp16 autocast)", flush=True)
    if a.float_only:
        return
    from pytorch_nndct.apis import torch_quantizer
    rng = np.random.default_rng(0)
    cal = np.sort(rng.choice(z["train_index"], min(a.calib, len(z["train_index"])), replace=False))
    dummy = torch.randn(1, 3, inputs.shape[1], inputs.shape[2])
    qdir = os.path.join(a.work, "quantized")
    q = torch_quantizer("calib", model, (dummy,), output_dir=qdir, device=torch.device("cpu"))
    qm = q.quant_model
    with torch.no_grad():
        for x in batches(inputs, cal, a.bs):
            qm(x)
    q.export_quant_config()
    q = torch_quantizer("test", model, (dummy,), output_dir=qdir, device=torch.device("cpu"))
    qm = q.quant_model
    save_q_embeddings(a.work, z, qm, inputs, a.bs, rep)
    export_xmodel(model, inputs, te, qdir)
    rep["calib_images"] = int(len(cal))
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(rep, open(os.path.join(a.work, "quantize_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
