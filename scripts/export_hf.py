"""Export the trained projections and temperature, plus the embedded COCO test set, for Hugging Face.

    uv run python scripts/export_hf.py OUT_DIR

Needs run.pt and post_emb.pt from `train_post.py giant`, plus emb_large.pt and grid.pt.

One folder per encoder pair:
  model.safetensors      W_i, W_t, t
  config.json            which encoders, how the features are made, test recall
  coco_test.safetensors  the 5,000 test photos and their 25,000 captions, already projected to 256 numbers
and coco_test.json at the top: photo paths and caption texts, in the same order.
"""
import json, sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

COCO = Path(__file__).resolve().parent.parent / "data" / "coco"
OUT = Path(sys.argv[1])


def recall(S):
    owner = torch.arange(len(S)).repeat_interleave(5)
    i2t, t2i = S.topk(10, 1).indices, S.T.topk(10, 1).indices
    out = {}
    for k in (1, 5, 10):
        out[f"photo_to_caption@{k}"] = (owner[i2t[:, :k]] == torch.arange(len(S))[:, None]).any(1).float().mean().item()
        out[f"caption_to_photo@{k}"] = (t2i[:, :k] == owner[:, None]).any(1).float().mean().item()
    return {k: round(v, 4) for k, v in out.items()}


def export(folder, image_model, text_model, state, img, txt, stored, training):
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    W_i, W_t, t = (state[k].float().contiguous().clone() for k in ("W_i.weight", "W_t.weight", "t"))
    i = F.normalize(img.float() @ W_i.T, dim=-1)
    c = F.normalize(txt.float().reshape(-1, txt.shape[-1]) @ W_t.T, dim=-1)
    r = recall(i @ c.T)
    # the exported weights have to give the recall that was measured right after training
    for ours, theirs in (("photo_to_caption@1", "i2t@1"), ("caption_to_photo@1", "t2i@1")):
        assert abs(r[ours] - stored[theirs]) < 0.002, (folder, ours, r[ours], stored[theirs])
    save_file(dict(W_i=W_i, W_t=W_t, t=t), d / "model.safetensors")
    save_file(dict(images=i.half().contiguous(), captions=c.half().contiguous()), d / "coco_test.safetensors")
    (d / "config.json").write_text(json.dumps(dict(
        image_model=image_model, text_model=text_model, image_features="cls + mean of patch tokens, joined",
        width=W_i.shape[0], scale=round(t.exp().item(), 4), temperature=round(1 / t.exp().item(), 5),
        training=training, coco_test_5k_recall=r), indent=2) + "\n")
    print(folder, r, "scale", t.exp().item())


P = torch.load(COCO / "post_emb.pt", map_location="cpu", weights_only=False)
R = torch.load(COCO / "run.pt", map_location="cpu", weights_only=False)
s = R["settings"]
assert (s["tag"], s["txt_tag"], s["feat"]) == ("giant", None, "clsmean")
export("dinov2-giant_qwen3-embedding-8b", "facebook/dinov2-giant", "Qwen/Qwen3-Embedding-8B", R["state"],
       P["img"], P["txt"], R["test"]["trained"],
       dict(epochs=s["epochs"], kept_epoch=R["best_epoch"] + 1, batch=s["batch"], lr=s["lr"], weight_decay=s["wd"]))

E = torch.load(COCO / "emb_large.pt", map_location="cpu", mmap=True, weights_only=False)
g = torch.load(COCO / "grid.pt", map_location="cpu", weights_only=False)[("DINOv2-large", "BGE-large")]
te = torch.tensor(E["split"]["test"])
assert [E["names"][i] for i in te.tolist()] == P["names"] and [E["caps"][i] for i in te.tolist()] == P["caps"]
export("dinov2-large_bge-large", E["models"]["image"], E["models"]["text"], g["state"],
       torch.cat([E["img_cls"][te].float(), E["img_mean"][te].float()], 1), E["txt"][te], g["test5k"],
       dict(epochs=g["epochs"], kept_epoch=g["best_epoch"] + 1, batch=g["batch"], lr=g["lr"], weight_decay=g["wd"]))

(OUT / "coco_test.json").write_text(json.dumps(dict(images=P["names"], captions=P["caps"]), ensure_ascii=False))
