"""Train a Transformer mask estimator in the TF domain or the modulation domain.

python train.py --domain mod --steps 2000 --out runs/mod
python train.py --domain tf  --steps 2000 --out runs/tf
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from modenh import data as D
from modenh.common import VAL_SNRS, setup_split, si_sdr_torch
from modenh.models import build_model, n_params
from modenh.transforms import ModulationTransform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", choices=["tf", "mod"], default=None)
    p.add_argument("--rep", default=None, help="freq-amp-mod representation, e.g. erb-log-lin (see modenh/reps.py)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--seg", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--mask_max", type=float, default=2.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--val_every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0, help="model init + training-mixture stream")
    p.add_argument("--data_seed", type=int, default=0, help="speaker split; keep 0 so test speakers stay unseen")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    mt = ModulationTransform()
    if (a.domain is None) == (a.rep is None):
        p.error("give exactly one of --domain or --rep")
    if a.rep:
        from modenh.reps import Rep, RepMaskNet
        model = RepMaskNet(Rep(*a.rep.split("-"), mt=mt), d_model=a.d_model, n_layers=a.layers,
                           n_heads=a.heads, d_ff=a.d_ff)
    else:
        model = build_model(a.domain, mt, d_model=a.d_model, n_layers=a.layers, n_heads=a.heads,
                            d_ff=a.d_ff, mask_max=a.mask_max)
    print(f"domain={a.domain or a.rep} params={n_params(model):,}", flush=True)

    seg = int(a.seg * D.SR)
    tr_speech, tr_noise = setup_split("train", a.data_seed)
    va_speech, va_noise = setup_split("val", a.data_seed)
    sampler = D.MixtureSampler(tr_speech, tr_noise, seg, seed=a.seed)
    val = D.fixed_set(va_speech, va_noise, D.NOISE_TYPES, VAL_SNRS, per_cell=4, seg_len=seg, seed=99)
    v_mix = torch.from_numpy(np.stack([v["mix"] for v in val]))
    v_cln = torch.from_numpy(np.stack([v["clean"] for v in val]))
    print(f"train utts={len(tr_speech)} val mixtures={len(val)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) *
        (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))

    def evaluate():
        model.eval()
        losses, sdrs = [], []
        with torch.no_grad():
            for i in range(0, len(v_mix), 36):
                y, s = v_mix[i:i + 36], v_cln[i:i + 36]
                X = mt.stft(y)
                A_s = mt.compress(mt.stft(s))
                A_hat, _ = model(X)
                losses.append(((A_hat - A_s) ** 2).mean().item())
                s_hat = mt.synthesize_from_A(A_hat, X, y.shape[-1])
                sdrs.append(si_sdr_torch(s_hat, s).mean().item())
        model.train()
        return float(np.mean(losses)), float(np.mean(sdrs))

    log = dict(args=vars(a), params=n_params(model), train=[], val=[])
    best = float("inf")
    t0 = time.time()
    run_loss = 0.0
    for step in range(1, a.steps + 1):
        y, s = sampler.batch(a.bs)
        y, s = torch.from_numpy(y), torch.from_numpy(s)
        X = mt.stft(y)
        A_s = mt.compress(mt.stft(s))
        A_hat, _ = model(X)
        loss = ((A_hat - A_s) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()
        if step % 50 == 0:
            log["train"].append(dict(step=step, loss=run_loss / 50, t=time.time() - t0))
            print(f"step {step} loss {run_loss / 50:.5f} lr {sched.get_last_lr()[0]:.2e} "
                  f"t {time.time() - t0:.0f}s", flush=True)
            run_loss = 0.0
        if step % a.val_every == 0 or step == a.steps:
            vl, vs = evaluate()
            log["val"].append(dict(step=step, loss=vl, si_sdr=vs, t=time.time() - t0))
            print(f"  val loss {vl:.5f}  val SI-SDR {vs:.2f} dB", flush=True)
            if vl < best:
                best = vl
                torch.save(dict(state=model.state_dict(), args=vars(a), step=step),
                           os.path.join(a.out, "best.pt"))
            with open(os.path.join(a.out, "log.json"), "w") as f:
                json.dump(log, f, indent=1)
    log["train_seconds"] = time.time() - t0
    with open(os.path.join(a.out, "log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
