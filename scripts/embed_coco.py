"""Run frozen models once over COCO (Karpathy split) and cache every embedding.

Fetches each image from images.cocodataset.org into memory, encodes it and throws it away, so
the 19 GB of photos never touch the disk. If train2014.zip / val2014.zip are in data/coco, it
reads from those instead. The split comes from data/coco/dataset_coco.json, in
https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip (Karpathy). Train = train + restval (113,287), val 5,000, test 5,000.
Five captions per image (the first five; a few images have six or seven).

    uv run python scripts/embed_coco.py giant    # DINOv2-giant + Qwen3-Embedding-8B, the pair in the post -> data/coco/emb_giant.pt
    uv run python scripts/embed_coco.py large    # DINOv2-large + BGE-large   -> data/coco/emb_large.pt
    uv run python scripts/embed_coco.py small    # DINOv2-small + MiniLM-L6   -> data/coco/emb_small.pt

Saves image features two ways, CLS (the model's summary token, after the final layer norm)
and mean of the patch tokens, so training can choose on validation.
Image and caption work is saved in shards so a crash or restart picks up where it stopped.
`--text-only` just encodes the captions (data/coco/txt_{tag}.pt).
"""
import io, json, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
COCO = ROOT / "data" / "coco"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MODELS = {
    "large": ("facebook/dinov2-large", "BAAI/bge-large-en-v1.5"),
    "small": ("facebook/dinov2-small", "sentence-transformers/all-MiniLM-L6-v2"),
    # the pair in the post
    "giant": ("facebook/dinov2-giant", "Qwen/Qwen3-Embedding-8B"),
    # one more caption model for train_grid.py, run with --text-only
    "qwen4b": (None, "Qwen/Qwen3-Embedding-4B"),
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SHARD = 4096


def load_split():
    d = json.load(open(COCO / "dataset_coco.json"))
    rows = []
    for im in d["images"]:
        sp = {"restval": "train"}.get(im["split"], im["split"])
        caps = [s["raw"].strip() for s in im["sentences"]][:5]
        assert len(caps) == 5, im["filename"]
        rows.append((f'{im["filepath"]}/{im["filename"]}', sp, caps))
    rows.sort(key=lambda r: ({"train": 0, "val": 1, "test": 2}[r[1]], r[0]))
    split = {k: [i for i, r in enumerate(rows) if r[1] == k] for k in ("train", "val", "test")}
    print({k: len(v) for k, v in split.items()}, flush=True)
    return [r[0] for r in rows], [r[2] for r in rows], split


def prep(data):
    """DINOv2's own preprocessing: shortest side to 256 (bicubic), centre crop 224, ImageNet mean/std."""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    x = (np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def fetch(path, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(f"http://images.cocodataset.org/{path}", timeout=60) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def encode_images(name, paths, tag, bs=64):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(name).to(DEV).eval()
    if DEV == "mps":
        model = model.half()
    zips = {p: zipfile.ZipFile(COCO / f"{p}.zip") for p in ("train2014", "val2014") if (COCO / f"{p}.zip").exists()}
    net = ThreadPoolExecutor(32)
    shard_dir = COCO / f"shards_{tag}"; shard_dir.mkdir(exist_ok=True)
    pool = ThreadPoolExecutor(8)
    t0 = time.time()
    for s in range(0, len(paths), SHARD):
        f = shard_dir / f"{s:06d}.pt"
        if f.exists():
            continue
        cls, mean = [], []
        chunk = paths[s:s + SHARD]
        # all 4096 downloads start at once (32 at a time) and arrive in order while the GPU works
        if all(p.split("/")[0] in zips for p in chunk):
            stream = iter([zips[p.split("/")[0]].read(p) for p in chunk])
        else:
            stream = net.map(fetch, chunk)
        for b in range(0, len(chunk), bs):
            raw = [next(stream) for _ in chunk[b:b + bs]]
            x = torch.stack(list(pool.map(prep, raw))).to(DEV)
            with torch.no_grad():
                o = model(pixel_values=x.half() if DEV == "mps" else x)
            cls.append(o.pooler_output.float().cpu())
            mean.append(o.last_hidden_state[:, 1:].float().mean(1).cpu())
        torch.save(dict(cls=torch.cat(cls).half(), mean=torch.cat(mean).half()), f)
        done = s + len(chunk)
        rate = done / (time.time() - t0 + 1e-9)
        print(f"images {done}/{len(paths)}  {rate:.1f}/s  eta {(len(paths) - done) / max(rate, 1e-9) / 60:.0f} min",
              flush=True)
    parts = [torch.load(shard_dir / f"{s:06d}.pt") for s in range(0, len(paths), SHARD)]
    return torch.cat([p["cls"] for p in parts]), torch.cat([p["mean"] for p in parts])


def encode_text(name, caps, tag, bs=256, chunk=16384):
    """Captions in chunks, each saved as it finishes, so a restart only loses the current chunk."""
    f = COCO / f"txt_{tag}.pt"
    if f.exists():
        return torch.load(f)
    flat = [c for cs in caps for c in cs]
    # sort by length so batches have little padding, then put back in order
    order = sorted(range(len(flat)), key=lambda i: len(flat[i]))
    shard_dir = COCO / f"shards_txt_{tag}"; shard_dir.mkdir(exist_ok=True)
    st, t0, done0 = None, time.time(), None
    for s in range(0, len(order), chunk):
        g = shard_dir / f"{s:07d}.pt"
        if g.exists():
            continue
        if st is None:
            from sentence_transformers import SentenceTransformer
            st = SentenceTransformer(name, device=DEV,
                                     model_kwargs={"torch_dtype": torch.float16} if DEV == "mps" else {})
            done0 = s
        out = st.encode([flat[i] for i in order[s:s + chunk]], batch_size=bs, convert_to_tensor=True,
                        normalize_embeddings=False, show_progress_bar=False).float().cpu().half()
        torch.save(out, g)
        done = min(s + chunk, len(order))
        rate = (done - done0) / (time.time() - t0)
        print(f"captions {done}/{len(order)}  {rate:.1f}/s  eta {(len(order) - done) / rate / 60:.0f} min", flush=True)
    out = torch.cat([torch.load(shard_dir / f"{s:07d}.pt") for s in range(0, len(order), chunk)])
    txt = torch.empty_like(out); txt[torch.tensor(order)] = out
    txt = txt.view(len(caps), 5, -1)
    torch.save(txt, f)
    return txt


def main(tag, text_only=False):
    img_name, txt_name = MODELS[tag]
    paths, caps, split = load_split()
    txt = encode_text(txt_name, caps, tag, bs={"giant": 16, "qwen4b": 32}.get(tag, 256))
    if text_only:   # just make data/coco/txt_{tag}.pt and stop
        print("text only: saved", COCO / f"txt_{tag}.pt", tuple(txt.shape))
        return
    print("text", tuple(txt.shape), "length", txt.float().norm(dim=-1).mean().item(), flush=True)
    if img_name is None:   # reuse the large photo features
        L = torch.load(COCO / "emb_large.pt")
        assert L["names"] == paths
        cls, mean, img_name = L["img_cls"], L["img_mean"], L["models"]["image"]
        del L
    else:
        cls, mean = encode_images(img_name, paths, tag)
    torch.save(dict(names=paths, caps=caps, split=split, img_cls=cls, img_mean=mean, txt=txt,
                    models=dict(image=img_name, text=txt_name)), COCO / f"emb_{tag}.pt")
    print("saved", tag, tuple(cls.shape), tuple(txt.shape),
          "cls length", cls.float().norm(dim=1).mean().item(), "mean length", mean.float().norm(dim=1).mean().item())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "large", text_only="--text-only" in sys.argv)
