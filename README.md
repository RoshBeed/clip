# CLIP: learning which caption goes with which photo

[![Docker image](https://github.com/RoshBeed/clip/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/RoshBeed/clip/actions/workflows/docker.yml)

The code behind [my post on CLIP](https://roshbeed.com/posts/2026-12-19-clip/), which explains it one step at a time.

An image model and a text model, both frozen, get matched up so that each photo is closest to its own caption. Only two matrices and a temperature are trained. On COCO's 5,000 test photos and their 25,000 captions, the post's model puts a right caption first for 59.9% of the photos and the right photo first for 43.6% of the captions.

## The model

`I_f` and `T_f` are the frozen models' outputs for a batch of matching pairs, so the right answers are on the diagonal of the scores.

```python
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
```

The training loop is in [`scripts/train_post.py`](scripts/train_post.py), and the trained weights are on [Hugging Face](https://huggingface.co/roshbeed/clip).

## Try the demo

```bash
docker run --rm -p 8000:8000 roshb/clip
```

Then open http://localhost:8000 and search captions with a photo, or photos with a caption. It downloads about 2.5 GB of models when it starts.

![The demo scoring a photo of a cat against the words cat, dog and plane](figs/demo-cat.png)

Changes to `demo/` on `main` are tested and pushed to [Docker Hub](https://hub.docker.com/r/roshb/clip) by a GitHub Action.

## Which encoders work best?

I trained all 12 pairs of three photo models and four caption models for 30 epochs each. A bigger model on either side helped every time.

| Photos | Captions | Right caption first | Right photo first |
|---|---|---|---|
| DINOv2-giant | Qwen3-Embedding-8B | 58.9% | 43.8% |
| DINOv2-large | Qwen3-Embedding-8B | 57.7% | 42.0% |
| DINOv2-giant | Qwen3-Embedding-4B | 56.9% | 42.7% |
| DINOv2-large | Qwen3-Embedding-4B | 55.4% | 41.1% |
| DINOv2-giant | BGE-large | 54.8% | 41.3% |
| DINOv2-large | BGE-large | 53.3% | 39.0% |
| DINOv2-small | Qwen3-Embedding-8B | 49.5% | 35.5% |
| DINOv2-giant | MiniLM | 49.5% | 37.2% |
| DINOv2-small | Qwen3-Embedding-4B | 47.5% | 33.9% |
| DINOv2-large | MiniLM | 47.3% | 34.5% |
| DINOv2-small | BGE-large | 44.5% | 32.0% |
| DINOv2-small | MiniLM | 37.8% | 27.3% |

The demo runs DINOv2-large with BGE-large. The top pair is the one in the post, which scores slightly differently because it trained for 50 epochs.

These charts are from the [Weights & Biases report](https://forge.coreweave.com/wandb/roshbeed/clip-runs/reports/Frozen-encoder-grid:-3-photo-models-x-4-caption-models--VmlldzoxODQ2OTQwNg==?accessToken=oxuqjx60grp549zt5nl7s3jmoobkojxkkutxh2jmo8zp776h1bwadx6n9i1nrbes), where you can explore all 12 runs.

![Bar charts of the test scores for all 12 pairs](figs/wandb-test-r1.png)

![Validation recall, training loss and temperature over 30 epochs for all 12 pairs](figs/wandb-curves.png)

## Licence

[MIT](LICENSE) for the code. COCO and the frozen models have their own licences, and the demo's sample photos are [CC0](demo/samples/SOURCES.md).
