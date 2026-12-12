"""
LoRA Training Script for SDXL
=============================
Trains a LoRA adapter on Stable Diffusion XL using Diffusers and PEFT.

Usage:
    python train_lora.py --data_dir dataset/processed --output_dir output/lora
"""

import os
import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from peft import LoraConfig, get_peft_model
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration


class LoRADataset(Dataset):
    """Dataset for LoRA training with image-caption pairs."""
    
    def __init__(
        self,
        data_dir: str,
        tokenizer_1,
        tokenizer_2,
        size: int = 1024,
    ):
        self.data_dir = Path(data_dir)
        self.size = size
        self.tokenizer_1 = tokenizer_1
        self.tokenizer_2 = tokenizer_2
        
        # Find all image-caption pairs
        self.image_paths = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.webp']:
            self.image_paths.extend(list(self.data_dir.glob(ext)))
        self.image_paths = sorted(self.image_paths)
        
        print(f"Found {len(self.image_paths)} images in {data_dir}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        caption_path = image_path.with_suffix('.txt')
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        image = image.resize((self.size, self.size), Image.Resampling.LANCZOS)
        
        # Normalize to [-1, 1]
        image = torch.tensor(list(image.getdata())).reshape(self.size, self.size, 3)
        image = image.permute(2, 0, 1).float() / 127.5 - 1.0
        
        # Load caption
        if caption_path.exists():
            caption = caption_path.read_text(encoding='utf-8').strip()
        else:
            caption = ""
        
        # Tokenize for both CLIP encoders
        tokens_1 = self.tokenizer_1(
            caption,
            padding="max_length",
            max_length=self.tokenizer_1.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        tokens_2 = self.tokenizer_2(
            caption,
            padding="max_length",
            max_length=self.tokenizer_2.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        
        return {
            "pixel_values": image,
            "input_ids_1": tokens_1.input_ids.squeeze(0),
            "input_ids_2": tokens_2.input_ids.squeeze(0),
        }


def train_lora(
    data_dir: str,
    output_dir: str,
    model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
    epochs: int = 10,
    batch_size: int = 1,
    learning_rate: float = 1e-4,
    lora_rank: int = 128,
    lora_alpha: int = 128,
    gradient_accumulation_steps: int = 4,
    seed: int = 42,
):
    """Train LoRA adapter on SDXL."""
    
    # Setup accelerator
    project_config = ProjectConfiguration(
        project_dir=output_dir,
        logging_dir=os.path.join(output_dir, "logs"),
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision="fp16",
        project_config=project_config,
    )
    
    # Set seed
    torch.manual_seed(seed)
    
    print(f"Loading SDXL model from {model_id}...")
    
    # Load tokenizers
    tokenizer_1 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")
    
    # Load text encoders
    text_encoder_1 = CLIPTextModel.from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=torch.float16
    )
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        model_id, subfolder="text_encoder_2", torch_dtype=torch.float16
    )
    
    # Load VAE
    vae = AutoencoderKL.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float16
    )
    
    # Load UNet
    unet = UNet2DConditionModel.from_pretrained(
        model_id, subfolder="unet", torch_dtype=torch.float16
    )
    
    # Load scheduler
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    
    # Freeze everything except LoRA
    vae.requires_grad_(False)
    text_encoder_1.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    unet.requires_grad_(False)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    
    # Apply LoRA to UNet
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()
    
    # Move to device
    vae.to(accelerator.device)
    text_encoder_1.to(accelerator.device)
    text_encoder_2.to(accelerator.device)
    
    # Create dataset
    dataset = LoRADataset(data_dir, tokenizer_1, tokenizer_2)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=learning_rate,
        weight_decay=1e-2,
    )
    
    # Learning rate scheduler
    num_training_steps = epochs * len(dataloader)
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=100,
        num_training_steps=num_training_steps,
    )
    
    # Prepare with accelerator
    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, dataloader, lr_scheduler
    )
    
    # Training loop
    print(f"\nStarting training for {epochs} epochs...")
    print(f"  Batch size: {batch_size}")
    print(f"  Gradient accumulation: {gradient_accumulation_steps}")
    print(f"  Effective batch size: {batch_size * gradient_accumulation_steps}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  LoRA rank: {lora_rank}")
    print(f"  Total steps: {num_training_steps}")
    
    global_step = 0
    losses = []
    
    for epoch in range(epochs):
        unet.train()
        epoch_loss = 0.0
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for step, batch in enumerate(progress_bar):
            with accelerator.accumulate(unet):
                # Get latents
                with torch.no_grad():
                    latents = vae.encode(
                        batch["pixel_values"].to(dtype=torch.float16)
                    ).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                
                # Sample noise
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],), device=latents.device
                ).long()
                
                # Add noise
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                
                # Get text embeddings
                with torch.no_grad():
                    encoder_output_1 = text_encoder_1(
                        batch["input_ids_1"], output_hidden_states=True
                    )
                    encoder_output_2 = text_encoder_2(
                        batch["input_ids_2"], output_hidden_states=True
                    )
                    
                    # SDXL uses pooled + hidden states
                    pooled_prompt_embeds = encoder_output_2.text_embeds
                    prompt_embeds = torch.cat([
                        encoder_output_1.hidden_states[-2],
                        encoder_output_2.hidden_states[-2],
                    ], dim=-1)
                
                # Add time ids (SDXL specific)
                add_time_ids = torch.tensor([
                    [1024, 1024, 0, 0, 1024, 1024]
                ], device=latents.device).repeat(latents.shape[0], 1)
                
                added_cond_kwargs = {
                    "text_embeds": pooled_prompt_embeds,
                    "time_ids": add_time_ids,
                }
                
                # Predict noise
                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=added_cond_kwargs,
                ).sample
                
                # Compute loss
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                
                epoch_loss += loss.item()
                global_step += 1
                
                progress_bar.set_postfix(loss=loss.item(), lr=lr_scheduler.get_last_lr()[0])
        
        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint every 2 epochs
        if (epoch + 1) % 2 == 0:
            save_path = os.path.join(output_dir, f"checkpoint-epoch-{epoch+1}")
            accelerator.unwrap_model(unet).save_pretrained(save_path)
            print(f"Saved checkpoint to {save_path}")
    
    # Save final model
    final_path = os.path.join(output_dir, "lora_adapter")
    accelerator.unwrap_model(unet).save_pretrained(final_path)
    print(f"\nTraining complete! Final LoRA saved to {final_path}")
    
    # Save loss history
    import json
    with open(os.path.join(output_dir, "training_losses.json"), "w") as f:
        json.dump({"losses": losses}, f)
    
    return final_path


def main():
    parser = argparse.ArgumentParser(description="Train LoRA on SDXL")
    parser.add_argument("--data_dir", type=str, default="dataset/processed")
    parser.add_argument("--output_dir", type=str, default="output/lora")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lora_rank", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    train_lora(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
