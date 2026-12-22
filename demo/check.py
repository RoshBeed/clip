"""Does a running container give COCO test photos and captions the embeddings stored on Hugging Face?

    uv run --no-project --with safetensors,numpy,huggingface_hub,pillow,pillow-heif check.py http://localhost:8000
"""
import io, json, sys, urllib.error, urllib.request

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image
from pillow_heif import register_heif_opener
from safetensors.numpy import load_file

register_heif_opener()
URL, PAIR = sys.argv[1], "dinov2-large_bge-large"
get = lambda f: hf_hub_download("roshbeed/clip", f)
stored = load_file(get(f"{PAIR}/coco_test.safetensors"))
coco = json.load(open(get("coco_test.json")))
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
imgs, caps = unit(stored["images"].astype("f4")), unit(stored["captions"].astype("f4"))


def post(path, data):
    data = data if isinstance(data, bytes) else json.dumps(data).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, data), timeout=120))


picks, mine = (0, 127, 1000, 2500, 4900), []
for k in picks:
    raw = urllib.request.urlopen(f"http://images.cocodataset.org/{coco['images'][k]}", timeout=60).read()
    out = post("/api/photo", raw)
    mine.append(out["emb"])
    same = float(np.dot(unit(np.array(out["emb"])), imgs[k]))
    want = caps[5 * k:5 * k + 5] @ imgs[k]
    got = np.array([c["cos"] for c in post("/api/score", dict(emb=out["emb"], captions=coco["captions"][k]))])
    found = post("/api/search", dict(prompt=coco["captions"][k][0]))
    best = np.argsort(-(imgs @ caps[5 * k]))[0]
    print(f"photo {k}: embedding cos {same:.5f}, worst score gap {abs(got - want).max():.4f}, top caption: {out['near'][0]['text']}")
    assert same > 0.999 and abs(got - want).max() < 0.01 and found[0]["url"].endswith(coco["images"][best])

# "My photos": every photo comes back once, best first, and each one wins for its own caption
for n, k in enumerate(picks):
    out = post("/api/search", dict(prompt=coco["captions"][k][0], embs=mine))
    cos = [o["cos"] for o in out]
    assert sorted(o["i"] for o in out) == list(range(len(picks))) and cos == sorted(cos, reverse=True) and out[0]["i"] == n

# the page's samples: each one picks its own word, and each word picks its own sample
words = ["cat", "dog", "plane"]
embs = [post("/api/photo", urllib.request.urlopen(f"{URL}/samples/{w}.jpg").read())["emb"] for w in words]
for n, w in enumerate(words):
    out = post("/api/score", dict(emb=embs[n], captions=words))
    print(w, [f'{x["text"]} {x["share"]:.1%} {x["cos"]:.2f}' for x in out])
    assert max(out, key=lambda x: x["cos"])["text"] == w and post("/api/search", dict(prompt=w, embs=embs))[0]["i"] == n

# a sideways JPEG with a rotation flag and a HEIC, as phones make them, must match the original photo
im = Image.open(io.BytesIO(raw)).convert("RGB")
ex = Image.Exif(); ex[0x0112] = 6
jpg, heic = io.BytesIO(), io.BytesIO()
im.transpose(Image.ROTATE_90).save(jpg, "JPEG", quality=95, exif=ex)
im.save(heic, "HEIF", quality=95)
for f in (jpg, heic):
    out = post("/api/photo", f.getvalue())
    assert (out["w"], out["h"]) == im.size and np.dot(unit(np.array(out["emb"])), imgs[k]) > 0.98
try:
    post("/api/photo", b"not a photo")
    raise AssertionError("accepted a file that isn't a photo")
except urllib.error.HTTPError as e:
    assert e.code == 400
print("all checks passed")
