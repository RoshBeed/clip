# CLIP: learning which caption goes with which photo

The demo from [the post](https://roshbeed.com/posts/2026-12-19-clip/). Give it a photo and it finds the closest captions, or describe a photo and it finds the closest ones, from COCO or your own.

```bash
docker run --rm -p 8000:8000 roshb/clip
```

Then open http://localhost:8000. It downloads about 2.5 GB of models from Hugging Face each time it starts, and stopping it deletes them. To keep them for next time, add `-v clip:/models` before `roshb/clip`.

It runs on the CPU, on Apple Silicon or Intel/AMD, and uses about 2 GB of memory. The image has no model weights in it. The ones I trained are at [huggingface.co/roshbeed/clip](https://huggingface.co/roshbeed/clip).
