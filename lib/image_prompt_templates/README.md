# Image prompt upsampler templates

System prompts that expand a short request into the long caption an image
model was trained on. `lib/image_prompts.py` loads them; both servers run
the expansion through the active profile's vision model.

| File | Source | License |
|------|--------|---------|
| `flux3_system_prompts.json` | [black-forest-labs/flux-3-image-klein-pup](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup), `system_prompts.json`, unmodified | Apache License 2.0 (`LICENSE-APACHE-2.0.txt`) |
| `ming_t2i_rewriter_system_prompt.txt` | [inclusionAI/Ming-Image](https://github.com/inclusionAI/Ming-Image), `assets/t2i_rewriter_system_prompt.txt`, unmodified | MIT, Copyright (c) 2026 inclusionAI (`LICENSE-MIT-Ming-Image.txt`) |
