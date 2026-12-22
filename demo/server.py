"""The demo page from the post, as a container: a photo finds the closest COCO captions, a prompt finds photos.

The first run downloads the trained projections, the embedded COCO test set and the two frozen encoders
from Hugging Face into /models. Photos are encoded in memory and never stored.

Settings (environment variables):
  CLIP_REPO  Hugging Face repo with the trained weights
  CLIP_PAIR  folder in that repo, one per encoder pair
"""
import base64, io, json, os, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener
from safetensors.torch import load_file

register_heif_opener()                            # iPhone photos

REPO = os.environ.get("CLIP_REPO", "roshbeed/clip")
PAIR = os.environ.get("CLIP_PAIR", "dinov2-large_bge-large")
PORT = 8000
MAX_BYTES = 60_000_000
SAMPLES = {f"/samples/{w}.jpg" for w in ("cat", "dog", "plane")}
MAX_CAPTIONS, MAX_CHARS = 30, 300
MAX_PHOTOS = 100                                  # about 1 to 2.5 seconds each on a laptop CPU; the page has the same limit
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class BadInput(Exception):
    pass


def prep(im):
    """The training photos' preprocessing: shortest side to 256 (bicubic), centre crop 224, ImageNet mean/std."""
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    x = (np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def project(x, W):
    return F.normalize(x.float() @ W.T, dim=-1)


class Clip:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModel
        get = lambda f: hf_hub_download(REPO, f)
        config = json.loads(Path(get(f"{PAIR}/config.json")).read_text())
        W = load_file(get(f"{PAIR}/model.safetensors"))
        self.W_i, self.W_t, self.scale = W["W_i"], W["W_t"], W["t"].exp().item()
        coco = load_file(get(f"{PAIR}/coco_test.safetensors"))      # already projected
        self.coco_img, self.coco_cap = coco["images"].float(), coco["captions"].float()
        d = json.loads(Path(get("coco_test.json")).read_text())
        self.names, self.texts = d["images"], [c for cs in d["captions"] for c in cs]
        S = self.coco_img @ self.coco_cap.T
        match = S[torch.arange(len(S)).repeat_interleave(5), torch.arange(S.shape[1])]
        self.typical = dict(match=match.median().item(), other=S.flatten()[::97].median().item())
        print(f"downloading and loading {config['image_model']} and {config['text_model']}", flush=True)
        self.img = AutoModel.from_pretrained(config["image_model"]).eval()
        self.txt = SentenceTransformer(config["text_model"], device="cpu")
        self.lock = threading.Lock()              # one encoding job at a time

    def photo(self, im):
        with self.lock, torch.no_grad():
            o = self.img(pixel_values=prep(im)[None])
        return project(torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1), self.W_i)[0]

    def captions(self, caps):
        with self.lock:
            return project(self.txt.encode(caps, convert_to_tensor=True, show_progress_bar=False), self.W_t)


CLIP = None
FAILED = None                                     # why loading failed, shown on the page


def load():
    global CLIP, FAILED
    t0 = time.time()
    try:
        CLIP = Clip()
    except Exception as e:
        traceback.print_exc()
        FAILED = f"The models didn't load: {e}"
        return
    print(f"ready after {time.time() - t0:.0f}s: open http://localhost:{PORT}", flush=True)


def photo(data):
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")   # phones store photos sideways
    except (UnidentifiedImageError, OSError):
        raise BadInput("That file doesn't look like a photo I can read.")
    emb = CLIP.photo(im)
    sims = CLIP.coco_cap @ emb
    near, seen = [], set()
    for i in sims.topk(60).indices.tolist():      # best caption from each COCO photo
        if i // 5 not in seen:
            seen.add(i // 5)
            near.append(dict(text=CLIP.texts[i], cos=sims[i].item()))
    im.thumbnail((1200, 1200))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return dict(emb=emb.tolist(), near=near[:8], w=im.width, h=im.height,
                preview="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())


def score(body):
    caps = [c for c in (str(c).strip() for c in body["captions"]) if c]
    if not caps or len(caps) > MAX_CAPTIONS or max(map(len, caps)) > MAX_CHARS:
        raise BadInput(f"Use 1 to {MAX_CAPTIONS} captions of up to {MAX_CHARS} characters each.")
    emb = torch.tensor(body["emb"], dtype=torch.float32)
    if emb.shape != (CLIP.W_i.shape[0],):
        raise BadInput("Add the photo again.")
    cos = CLIP.captions(caps) @ emb
    share = (cos * CLIP.scale).softmax(0)
    return [dict(text=c, cos=s, share=p) for c, s, p in zip(caps, cos.tolist(), share.tolist())]


def search(body):
    """The closest COCO photos to a prompt or, given "embs" (the user's own photos), all of those ranked."""
    prompt = str(body["prompt"]).strip()
    if not prompt or len(prompt) > MAX_CHARS:
        raise BadInput(f"Write a prompt of up to {MAX_CHARS} characters.")
    if "embs" in body:
        embs = torch.tensor(body["embs"], dtype=torch.float32)
        if embs.ndim != 2 or embs.shape[1] != CLIP.W_i.shape[0] or len(embs) > MAX_PHOTOS:
            raise BadInput(f"Add 1 to {MAX_PHOTOS} photos.")
        order = (embs @ CLIP.captions([prompt])[0]).sort(descending=True)
        return [dict(i=i, cos=c) for c, i in zip(order.values.tolist(), order.indices.tolist())]
    top = (CLIP.coco_img @ CLIP.captions([prompt])[0]).topk(9)
    return [dict(url=f"http://images.cocodataset.org/{CLIP.names[i]}", text=CLIP.texts[5 * i], cos=c)
            for c, i in zip(top.values.tolist(), top.indices.tolist())]


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):                 # the page asks for the status every 2 seconds
        pass

    def do_GET(self):
        if self.path == "/":
            self.reply(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path in SAMPLES:
            self.reply(200, Path(__file__).with_name("samples").joinpath(Path(self.path).name).read_bytes(), "image/jpeg")
        elif self.path == "/api/status":
            self.reply(200, dict(ready=CLIP is not None, error=FAILED, typical=CLIP and CLIP.typical))
        else:
            self.reply(404, dict(error="Not found"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_BYTES:
            self.close_connection = True
            return self.reply(413, dict(error="That photo is over 60 MB."))
        data = self.rfile.read(n)
        if CLIP is None:
            return self.reply(503, dict(error=FAILED or "The models are still loading."))
        try:
            if self.path == "/api/photo":
                self.reply(200, photo(data))
            elif self.path == "/api/score":
                self.reply(200, score(json.loads(data)))
            elif self.path == "/api/search":
                self.reply(200, search(json.loads(data)))
            else:
                self.reply(404, dict(error="Not found"))
        except BadInput as e:
            self.reply(400, dict(error=str(e)))
        except Exception:
            traceback.print_exc()
            self.reply(500, dict(error="Something broke while running the model. The container's log has the details."))


if __name__ == "__main__":
    threading.Thread(target=load, daemon=True).start()
    print(f"starting {PAIR}. The first run downloads the models, which can take a few minutes.", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
