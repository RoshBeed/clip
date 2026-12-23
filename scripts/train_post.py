"""The run the post uses: COCO (Karpathy split), frozen photo and caption models.

Usage: train_post.py IMG_TAG [TXT_TAG] [FEAT]
  IMG_TAG  photo features from data/coco/emb_{IMG_TAG}.pt (e.g. giant)
  TXT_TAG  caption features from data/coco/txt_{TXT_TAG}.pt (e.g. qwen4b); default: emb_{IMG_TAG}.pt's own
  FEAT     cls (CLS token only) or clsmean (CLS + patch average, joined; the sweep's best). Default clsmean.
The post's run is `train_post.py giant`.

Settings come from the sweep (scripts/train_coco.py), picked on validation:
batch 4096, AdamW lr 2e-3, weight decay 0.1, embedding width 256, 50 epochs, one random caption
per photo per epoch, keep the epoch with the best validation recall.

Writes what the post and export_hf.py read:
  data/coco/run.pt       hist (per step), val (per epoch), test, state, untrained_state,
                         best_epoch, snaps (before training + every epoch), settings
  data/coco/post_emb.pt  the 5,000 test photos only: names, img, txt, caps, split, pick
and downloads the 5 example photos into figs/photos/. Every step and epoch is also logged to Weights & Biases.
"""
import math, re, urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

ROOT = Path(__file__).resolve().parent.parent
COCO = ROOT / "data" / "coco"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
WORDS = ["dog", "pizza", "giraffe", "train", "skier"]      # the five example photos


class CLIP(nn.Module):
    def __init__(self, d_img=1024, d_txt=1024, d_e=256, tau=0.07):
        super().__init__()
        self.W_i = nn.Linear(d_img, d_e, bias=False)
        self.W_t = nn.Linear(d_txt, d_e, bias=False)
        self.t = nn.Parameter(torch.tensor(math.log(1 / tau)))

    def embed(self, I_f, T_f):
        return F.normalize(self.W_i(I_f), dim=-1), F.normalize(self.W_t(T_f.float()), dim=-1)   # captions kept fp16

    def forward(self, I_f, T_f):
        I_e, T_e = self.embed(I_f, T_f)
        logits = I_e @ T_e.T * self.t.exp()
        labels = torch.arange(len(I_f), device=I_f.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2, logits


@torch.no_grad()
def recall(model, img, txt, ks=(1, 5, 10)):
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
    return out, i2t[:, 0], owner


def main(tag="large", txt_tag=None, feat="clsmean", epochs=50, batch=4096, lr=2e-3, wd=0.1, seed=0):
    torch.manual_seed(seed)
    E = torch.load(COCO / f"emb_{tag}.pt")
    img = E["img_cls"].float() if feat == "cls" else torch.cat([E["img_cls"].float(), E["img_mean"].float()], 1)
    T_all = torch.load(COCO / f"txt_{txt_tag}.pt") if txt_tag else E["txt"]
    img, txt = img.to(DEV), T_all.half().to(DEV)   # wide captions: fp16 to fit
    tr, va, te = (torch.tensor(E["split"][k], device=DEV) for k in ("train", "val", "test"))
    model = CLIP(img.shape[1], txt.shape[-1]).to(DEV)
    untrained = recall(model, img[te], txt[te])[0]
    untrained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, hist, val, step = (-1, -1, None), [], [], 0
    settings = dict(tag=tag, txt_tag=txt_tag, feat=feat, epochs=epochs, batch=batch, lr=lr, wd=wd, seed=seed, n_train=len(tr))
    log = wandb.init(project="clip", group="post", name=f"{tag} + {txt_tag}" if txt_tag else tag, config=settings)

    def take(done):
        return dict(step=step, epoch=done, t=model.t.item(),
                    W_i=model.W_i.weight.detach().half().cpu().clone(),
                    W_t=model.W_t.weight.detach().half().cpu().clone())

    def mean_loss(idx):
        return torch.stack([model(img[idx[b:b + batch]], txt[idx[b:b + batch], k])[0]
                            for k in range(5) for b in range(0, len(idx) - batch + 1, batch)]).mean().item()

    snap = [take(0)]
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), device=DEV)]
        pick = torch.randint(0, 5, (len(perm),), device=DEV)
        for b in range(0, len(perm) - batch + 1, batch):
            idx = perm[b:b + batch]
            loss, logits = model(img[idx], txt[idx, pick[b:b + batch]])
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                model.t.clamp_(0, math.log(100))
                sim = logits / model.t.exp()
                off = ~torch.eye(len(idx), dtype=bool, device=DEV)
                hist.append(dict(step=step, epoch=ep, loss=loss.item(),
                                 acc=(logits.argmax(1) == torch.arange(len(idx), device=DEV)).float().mean().item(),
                                 pos=sim.diagonal().mean().item(), neg=sim[off].mean().item(),
                                 tau=1 / model.t.exp().item()))
            log.log({f"train/{k}": hist[-1][k] for k in ("loss", "acc", "pos", "neg", "tau")}, step=step)
            step += 1
        snap.append(take(ep + 1))
        with torch.no_grad():
            r = recall(model, img[va], txt[va])[0]
            vl, tl = mean_loss(va), mean_loss(tr[torch.randperm(len(tr), device=DEV)[:5 * batch]])
        rsum = sum(r.values())
        val.append(dict(epoch=ep, val_loss=vl, train_loss=tl, rsum=rsum, **r))
        log.log({"epoch": ep, "val/loss": vl, "val/train_loss": tl, "val/rsum": rsum,
                 **{f"val/{k}": v for k, v in r.items()}}, step=step - 1)   # same step as the epoch's last batch
        if rsum > best[0]:
            best = (rsum, ep, {k: v.detach().clone() for k, v in model.state_dict().items()})
        print(f"epoch {ep:>2}  train {tl:.3f}  val {vl:.3f}  i2t@1 {r['i2t@1']:.3f}  t2i@1 {r['t2i@1']:.3f}  "
              f"tau {hist[-1]['tau']:.4f}", flush=True)
    model.load_state_dict(best[2])
    print(f"best epoch {best[1]} (val rsum {best[0]:.3f})")
    trained, top1, owner = recall(model, img[te], txt[te])
    n = len(te)
    rand = {f"i2t@{k}": 1 - math.comb(5 * n - 5, k) / math.comb(5 * n, k) for k in (1, 5, 10)}
    rand.update({f"t2i@{k}": k / n for k in (1, 5, 10)})
    test = dict(random=rand, untrained=untrained, trained=trained)
    print("test", test)
    log.summary.update({"best_epoch": best[1], **{f"test/{k}": v for k, v in trained.items()}})
    log.finish()
    torch.save(dict(hist=hist, val=val, test=test, state={k: v.cpu() for k, v in model.state_dict().items()},
                    untrained_state=untrained_state, best_epoch=best[1], snaps=snap,
                    settings=settings),
               COCO / "run.pt")

    # the post only needs the test photos
    te_l = te.tolist()
    names = [E["names"][i] for i in te_l]
    caps = [E["caps"][i] for i in te_l]
    hit = (owner[top1] == torch.arange(n, device=DEV)).cpu()       # photo's own caption ranked first
    pick = []
    for w in WORDS:   # first test photo whose first caption has the word and that the model gets right
        rx = re.compile(rf"\b{w}s?\b", re.I)
        pick.append(next(k for k in range(n) if rx.search(caps[k][0]) and hit[k]))
    torch.save(dict(names=names, img=img[te].float().cpu(), txt=txt[te].half().cpu(), caps=caps, feat=feat,
                    split=dict(test=list(range(n))), pick=pick, words=WORDS, models=E["models"]),
               COCO / "post_emb.pt")
    out = ROOT / "figs" / "photos"; out.mkdir(parents=True, exist_ok=True)
    for k in pick:
        f = out / Path(names[k]).name
        if not f.exists():
            urllib.request.urlretrieve(f"http://images.cocodataset.org/{names[k]}", f)
        print("example:", Path(names[k]).name, "|", caps[k][0])


if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    main(a[0] if a else "large", a[1] if len(a) > 1 else None, a[2] if len(a) > 2 else "clsmean")
