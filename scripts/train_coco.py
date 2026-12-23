"""Train the same CLIP setup (projections W_i, W_t + temperature t, symmetric cross-entropy) on cached COCO embeddings.

A small sweep, every run picked by validation only (test is touched once per run, at the end):
  image feature: CLS token, mean of patch tokens, or both joined
  batch / lr:    256 / 3e-4, 1024 / 1e-3, 4096 / 2e-3   (AdamW, weight decay 0.1)
Each run keeps the epoch with the best validation recall (sum of the six recalls), so overfitting
can't leak into the result. Every image gets one random caption of its five per epoch.
Each run is also logged to Weights & Biases.

    uv run python scripts/train_coco.py large      -> data/coco/runs_large.pt
    uv run python scripts/train_coco.py small      -> data/coco/runs_small.pt
"""
import math, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

COCO = Path(__file__).resolve().parent.parent / "data" / "coco"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


class CLIP(nn.Module):
    def __init__(self, d_img, d_txt, d=256):
        super().__init__()
        self.W_i = nn.Linear(d_img, d, bias=False)
        self.W_t = nn.Linear(d_txt, d, bias=False)
        self.t = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def embed(self, img, txt):
        return F.normalize(self.W_i(img), dim=-1), F.normalize(self.W_t(txt), dim=-1)

    def forward(self, img, txt):
        i, t = self.embed(img, txt)
        logits = i @ t.T * self.t.exp()
        labels = torch.arange(len(img), device=img.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


@torch.no_grad()
def recall(model, img, txt, ks=(1, 5, 10)):
    """img (n, d), txt (n, 5, d). Photo->caption hits if any of its 5 captions is in the top k."""
    n = len(img)
    i, t = model.embed(img, txt.reshape(-1, txt.shape[-1]))
    S = i @ t.T
    owner = torch.arange(n, device=img.device).repeat_interleave(5)
    ar = torch.arange(n, device=img.device)
    i2t, t2i = S.topk(10, dim=1).indices, S.T.topk(10, dim=1).indices
    out = {}
    for k in ks:
        out[f"i2t@{k}"] = (owner[i2t[:, :k]] == ar[:, None]).any(1).float().mean().item()
        out[f"t2i@{k}"] = (t2i[:, :k] == owner[:, None]).any(1).float().mean().item()
    out["rsum"] = sum(out.values())
    return out


def recall_1k(model, img, txt):
    """The other usual COCO number: the 5k test set in five folds of 1k, averaged."""
    folds = [recall(model, img[f:f + 1000], txt[f:f + 1000]) for f in range(0, 5000, 1000)]
    return {k: sum(f[k] for f in folds) / len(folds) for k in folds[0]}


def run(img, txt, split, feature, batch, lr, group, name, epochs=30, wd=0.1, seed=0):
    torch.manual_seed(seed)
    log = wandb.init(project="clip", group=group, name=name,
                     config=dict(feature=feature, batch=batch, lr=lr, epochs=epochs, wd=wd, seed=seed))
    tr, va, te = (torch.tensor(split[k], device=DEV) for k in ("train", "val", "test"))
    model = CLIP(img.shape[1], txt.shape[-1]).to(DEV)
    untrained = recall(model, img[te], txt[te].float())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, val = (-1, -1, None), []
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), device=DEV)]
        pick = torch.randint(0, 5, (len(perm),), device=DEV)
        losses = []
        for b in range(0, len(perm) - batch + 1, batch):
            idx = perm[b:b + batch]
            loss = model(img[idx], txt[idx, pick[b:b + batch]].float())
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                model.t.clamp_(0, math.log(100))
            losses.append(loss.item())
        r = recall(model, img[va], txt[va].float())
        val.append(dict(epoch=ep, train_loss=sum(losses) / len(losses), tau=1 / model.t.exp().item(), **r))
        log.log({"epoch": ep, "train/loss": val[-1]["train_loss"], "train/tau": val[-1]["tau"],
                 **{f"val/{k}": v for k, v in r.items()}})
        if r["rsum"] > best[0]:
            best = (r["rsum"], ep, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    test5k, test1k = recall(model, img[te], txt[te].float()), recall_1k(model, img[te], txt[te].float())
    log.summary.update({"best_epoch": best[1], **{f"test/{k}": v for k, v in test5k.items()}})
    log.finish()
    return dict(feature=feature, batch=batch, lr=lr, wd=wd, epochs=epochs, best_epoch=best[1],
                best_val=best[0], val=val, untrained=untrained, test5k=test5k, test1k=test1k,
                state={k: v.cpu() for k, v in best[2].items()})


def main(tag):
    E = torch.load(COCO / f"emb_{tag}.pt")
    txt = E["txt"].to(DEV)   # kept in fp16 on the GPU (the Qwen captions are 2560-d), cast per batch
    feats = {"cls": E["img_cls"].float(), "mean": E["img_mean"].float()}
    feats["cls+mean"] = torch.cat([feats["cls"], feats["mean"]], 1)
    runs = []
    for feature, img in feats.items():
        img = img.to(DEV)
        for batch, lr in [(256, 3e-4), (1024, 1e-3), (4096, 2e-3)]:
            t0 = time.time()
            r = run(img, txt, E["split"], feature, batch, lr, group=f"sweep-{tag}", name=f"{feature} batch {batch} lr {lr:g}")
            runs.append(r)
            print(f"{tag} {feature:>8} batch {batch:>4} lr {lr:g}: best epoch {r['best_epoch']:>2}  "
                  f"val rsum {r['best_val']:.3f}  test5k i2t@1 {r['test5k']['i2t@1']:.3f} t2i@1 {r['test5k']['t2i@1']:.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            torch.save(dict(runs=runs, models=E["models"]), COCO / f"runs_{tag}.pt")
    best = max(runs, key=lambda r: r["best_val"])           # chosen on validation only
    print("chosen on validation:", best["feature"], best["batch"], best["lr"], "test5k", best["test5k"],
          "test1k", best["test1k"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "large")
