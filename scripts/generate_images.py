"""
Image Generation Script with LoRA
==================================
Generate images using Stable Diffusion XL with and without LoRA
for comparison purposes.

Usage:
    python generate_images.py --lora_path <path_to_lora> --prompt "your prompt"
"""

import os
import argparse
from pathlib import Path
from datetime import datetime

import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from safetensors.torch import load_file


def load_pipeline(model_id: str = "stabilityai/stable-diffusion-xl-base-1.0", device: str = None):
    """
    Load the SDXL pipeline.
    
    Args:
        model_id: HuggingFace model identifier
        device: Device to run on
    
    Returns:
        Loaded pipeline
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading SDXL pipeline on {device}...")
    
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        use_safetensors=True,
        variant="fp16" if device == "cuda" else None
    )
    
    # Use DPM++ 2M Karras scheduler for better quality
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++"
    )
    
    pipe = pipe.to(device)
    
    # Enable memory optimizations
    if device == "cuda":
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()
    
    print("Pipeline loaded successfully!")
    return pipe


def generate_comparison(
    pipe,
    prompt: str,
    negative_prompt: str,
    lora_path: str = None,
    lora_scale: float = 0.8,
    num_images: int = 4,
    output_dir: str = "./output/generated_images",
    seed: int = None
):
    """
    Generate images with and without LoRA for comparison.
    
    Args:
        pipe: SDXL pipeline
        prompt: Generation prompt
        negative_prompt: Negative prompt
        lora_path: Path to LoRA safetensors file
        lora_scale: LoRA influence scale (0.0 to 1.0)
        num_images: Number of images to generate per condition
        output_dir: Output directory
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary with paths to generated images
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if seed is None:
        seed = torch.randint(0, 2**32, (1,)).item()
    
    results = {
        'without_lora': [],
        'with_lora': [],
        'seed': seed,
        'prompt': prompt
    }
    
    # Generate without LoRA
    print(f"\n{'='*50}")
    print("Generating images WITHOUT LoRA...")
    print(f"{'='*50}")
    
    for i in range(num_images):
        current_seed = seed + i
        generator = torch.Generator(device="cuda").manual_seed(current_seed)
        
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=30,
            guidance_scale=7.5,
            generator=generator,
            width=1024,
            height=1024
        ).images[0]
        
        filename = f"without_lora_{timestamp}_seed{current_seed}.png"
        filepath = output_path / filename
        image.save(filepath)
        results['without_lora'].append(str(filepath))
        print(f"  Saved: {filename}")
    
    # Generate with LoRA (if provided)
    if lora_path and Path(lora_path).exists():
        print(f"\n{'='*50}")
        print("Generating images WITH LoRA...")
        print(f"{'='*50}")
        
        # Load LoRA weights
        pipe.load_lora_weights(lora_path)
        
        for i in range(num_images):
            current_seed = seed + i
            generator = torch.Generator(device="cuda").manual_seed(current_seed)
            
            image = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=30,
                guidance_scale=7.5,
                generator=generator,
                width=1024,
                height=1024,
                cross_attention_kwargs={"scale": lora_scale}
            ).images[0]
            
            filename = f"with_lora_{timestamp}_seed{current_seed}.png"
            filepath = output_path / filename
            image.save(filepath)
            results['with_lora'].append(str(filepath))
            print(f"  Saved: {filename}")
        
        # Unload LoRA
        pipe.unload_lora_weights()
    else:
        print(f"\nWarning: LoRA path not provided or doesn't exist: {lora_path}")
        print("Skipping LoRA generation.")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Generate images with SDXL and optional LoRA"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default="A futuristic skyscraper with vertical gardens, neo-futurist style, soft lighting, architectural photography, 8k, detailed",
        help="Generation prompt"
    )
    parser.add_argument(
        "--negative_prompt", "-n",
        type=str,
        default="low quality, blurry, ugly, distorted, amateur, oversaturated",
        help="Negative prompt"
    )
    parser.add_argument(
        "--lora_path", "-l",
        type=str,
        default=None,
        help="Path to LoRA safetensors file"
    )
    parser.add_argument(
        "--lora_scale", "-s",
        type=float,
        default=0.8,
        help="LoRA influence scale (0.0 to 1.0)"
    )
    parser.add_argument(
        "--num_images", "-num",
        type=int,
        default=4,
        help="Number of images to generate per condition"
    )
    parser.add_argument(
        "--output_dir", "-o",
        type=str,
        default="./output/generated_images",
        help="Output directory"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    
    args = parser.parse_args()
    
    # Load pipeline
    pipe = load_pipeline()
    
    # Generate comparison images
    results = generate_comparison(
        pipe=pipe,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        lora_path=args.lora_path,
        lora_scale=args.lora_scale,
        num_images=args.num_images,
        output_dir=args.output_dir,
        seed=args.seed
    )
    
    print(f"\n{'='*50}")
    print("Generation Complete!")
    print(f"{'='*50}")
    print(f"Seed used: {results['seed']}")
    print(f"Images without LoRA: {len(results['without_lora'])}")
    print(f"Images with LoRA: {len(results['with_lora'])}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
