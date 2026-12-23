"""Every photo model against every caption model, with the same training.

Photo features come from data/coco/emb_{tag}.pt (img_cls + img_mean), caption features from
data/coco/emb_{tag}.pt or data/coco/txt_{tag}.pt. Both are in the same photo order (Karpathy split).
One setting for all, the winner of the sweep in train_coco.py: CLS + patch-mean photo features, batch 4096,
AdamW lr 2e-3, wd 0.1, width 256, 30 epochs, keep the epoch with the best validation recall.
Writes data/coco/grid.pt: {(photo, caption): dict(val=[...], test5k=..., test1k=..., best_epoch=...)}

    uv run python scripts/train_grid.py small:DINOv2-small large:DINOv2-large giant:DINOv2-giant -- \
        small:MiniLM large:BGE-large qwen4b:Qwen3-4B giant:Qwen3-8B
"""
import sys, time
from pathlib import Path
import torch
from train_post import COCO, DEV
from train_coco import run   # same loop and recall as the sweep


def photos(tag):
    E = torch.load(COCO / f"emb_{tag}.pt")
    return E["names"], E["split"], torch.cat([E["img_cls"].float(), E["img_mean"].float()], 1)   # as train_coco.py


def captions(tag):
    f = COCO / f"txt_{tag}.pt"
    return torch.load(f) if f.exists() else torch.load(COCO / f"emb_{tag}.pt")["txt"]


def main(img_tags, txt_tags):
    grid_f = COCO / "grid.pt"
    grid = torch.load(grid_f) if grid_f.exists() else {}
    names0 = None
    for it, iname in img_tags:
        names, split, img = photos(it)
        img = img.to(DEV)
        if names0 is None:
            names0 = names
        assert names == names0, it
        for tt, tname in txt_tags:
            if (iname, tname) in grid:
                continue
            txt = captions(tt).half().to(DEV)
            t0 = time.time()
            r = run(img, txt, split, "cls+mean", 4096, 2e-3, group="grid", name=f"{iname} + {tname}")
            grid[(iname, tname)] = r
            torch.save(grid, grid_f)
            print(f"{iname:>14} + {tname:<10} test5k i2t@1 {r['test5k']['i2t@1']:.3f} t2i@1 {r['test5k']['t2i@1']:.3f}"
                  f"  i2t@10 {r['test5k']['i2t@10']:.3f}  best ep {r['best_epoch']}  {time.time() - t0:.0f}s", flush=True)
            del txt
        del img


if __name__ == "__main__":
    a = sys.argv[1:]; k = a.index("--")
    split = lambda xs: [tuple(x.split(":", 1)) for x in xs]
    main(split(a[:k]), split(a[k + 1:]))
