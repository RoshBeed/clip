# CLIP: learning which caption goes with which photo

The code behind [the post on my site](https://roshbeed.com/posts/2026-12-19-clip/), which explains how it all works one step at a time. This repo has the demo, the training code and the setup that puts the demo on Docker Hub.

CLIP trains an image model and a text model so that each photo is closer to its own caption than to the other captions, and each caption is closer to its own photo. Here both models are existing ones and stay frozen. The only trained parts are two matrices, which project photos and captions into a shared space of 256 numbers, and a temperature.

On the 5,000 photos and 25,000 captions of the COCO test split (Karpathy's), none of them seen in training:

| Photos | Captions | Right caption first | Right photo first |
|---|---|---|---|
| DINOv2-giant | Qwen3-Embedding-8B | 59.9% | 43.6% |
| DINOv2-large | BGE-large | 53.3% | 39.0% |

The first pair is the one in the post. The second is much smaller, and it's what the demo runs.

## Try the demo

With Docker running:

```bash
docker run --rm -p 8000:8000 roshb/clip
```

Then open http://localhost:8000. Give it a photo to find the closest captions, or describe a photo to find the closest ones. It downloads about 2.5 GB of models each time it starts. To keep them for next time, add `-v clip:/models` before `roshb/clip`.

![The demo scoring a photo of a cat against the words cat, dog and plane](figs/demo-cat.png)

The trained weights for both pairs are at [huggingface.co/roshbeed/clip](https://huggingface.co/roshbeed/clip), with an example of using them from Python.

## What's here

- `demo/`: the demo's server, page and Dockerfile.
- `scripts/train_post.py`: the model, the loss and the training run in the post.
- `scripts/embed_coco.py`: runs the frozen models over COCO once and saves what they output.
- `scripts/train_coco.py`: the sweep that picked the photo features, batch size and learning rate.
- `scripts/train_grid.py`: every photo model against every caption model.
- `scripts/export_hf.py`: packs the trained weights for Hugging Face.
- `.github/workflows/docker.yml`: tests the demo and puts it on Docker Hub.

## Build the demo

```bash
docker build -t clip-demo demo
docker run --rm -p 8000:8000 clip-demo
```

When a change to `demo/` is pushed to `main`, a GitHub Action builds the image, starts it, checks its answers against the published embeddings and pushes it to [roshb/clip](https://hub.docker.com/r/roshb/clip) for Intel/AMD and Apple Silicon. Pull requests get the same build and check, without the push. It logs in with a Docker Hub access token stored as the `DOCKERHUB_TOKEN` repository secret.

## Train it yourself

You need [uv](https://docs.astral.sh/uv/). I ran it on a Mac Studio with 32 GB of memory. It uses the Mac's GPU if there is one and the CPU otherwise. There's no CUDA support.

Install the packages and get the captions and splits (37 MB):

```bash
uv sync
mkdir -p data/coco
curl -L -o data/coco/captions.zip https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
unzip data/coco/captions.zip dataset_coco.json -d data/coco
```

Run the frozen models over COCO. This is the slow part, about 3 and a half hours for the photos and 6 for the captions. The photos are streamed from COCO's site and not saved. If it stops, run it again and it carries on from where it was.

```bash
uv run python scripts/embed_coco.py giant
```

Then train, which takes a few minutes:

```bash
uv run python scripts/train_post.py giant
```

The training scripts log to a [Weights & Biases](https://wandb.ai) project called `clip`: the loss and temperature as they train, and recall on the validation photos after each epoch. `train_post.py` logs every step, with the average score of the matching and non-matching pairs too. Sign in once with `uv run wandb login`, or put `WANDB_MODE=disabled` in front of the command to train without it.

For something lighter, use `large` or `small` instead of `giant` in both scripts. `small` is DINOv2-small and MiniLM.

## Licence

The code is under the [MIT licence](LICENSE). The sample photos in `demo/samples` are CC0, with their sources listed there. COCO and the frozen models have their own licences.
