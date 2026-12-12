# SDXL LoRA Fine-Tuning

An experimental pipeline for preparing image-caption pairs, fine-tuning a LoRA adapter for Stable Diffusion XL, and generating images with the base model or adapter.

```mermaid
flowchart LR
    I[User-provided images] --> P[Resize and prepare]
    P --> C[Image-caption pairs]
    C --> T[Train UNet LoRA]
    B[SDXL base checkpoint] --> T
    T --> A[Adapter checkpoint]
    A --> G[Image generation]
```

## What is included

- `scripts/prepare_dataset.py`: resize and center-crop user-provided images
- `scripts/simple_caption.py` or `scripts/auto_caption.py`: optional BLIP caption generation
- `scripts/train_lora.py`: Diffusers/PEFT training entry point
- `scripts/generate_images.py`: generate a base-model comparison and, when supplied, an adapter comparison
- `config/`: example training settings and prompts

No training images, captions, adapter weights, or generated outputs are included. Use only images you have permission to train on. The SDXL base model and external captioning models have their own terms.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

The included Kohya configuration files are alternatives for users who already have `kohya_ss` installed; the Diffusers script below does not read those files.

## Prepare data

Put source images in a local folder and create the processed dataset:

```bash
python scripts/prepare_dataset.py \
  --input_dir /path/to/your-images \
  --output_dir dataset/processed \
  --size 1024
```

Add one `.txt` caption beside each processed image, or generate captions with one of the captioning scripts:

```bash
python scripts/simple_caption.py --image_dir dataset/processed --trigger "your trigger phrase"
```

Captioning downloads a pretrained model. Review generated captions before training.

## Train and generate

These scripts target a CUDA GPU. The training script saves a PEFT adapter to `output/lora/lora_adapter/`.

```bash
python scripts/train_lora.py \
  --data_dir dataset/processed \
  --output_dir output/lora \
  --epochs 10 \
  --lora_rank 128

python scripts/generate_images.py \
  --prompt "A landscape with a mountain lake" \
  --output_dir output/generated_images
```

The generation command above uses the base model. To compare it with an adapter, pass `--lora_path` pointing to Diffusers-compatible LoRA weights. The training script saves PEFT weights for the UNet, so compatibility with the generation command requires a separate export or conversion. Training and generation both require substantial model downloads. The output directories are local working data and are ignored by Git.

## Results and limitations

This release contains no trained adapter or measured generation results. Earlier simulated training metrics and hand-created comparison scores have been removed; no performance claim is made. Compare outputs using a documented prompt set, fixed seeds, and a clearly described evaluation method before reporting results.

## Provenance

The training code loads `stabilityai/stable-diffusion-xl-base-1.0` through Diffusers and applies low-rank adapters with PEFT. Check the terms for that base model, the captioning model, and every training image source before use or redistribution.
