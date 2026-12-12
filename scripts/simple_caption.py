"""
Simple Captioning Script
========================
Generates basic captions for anime/digital art images.
Uses BLIP (smaller model) on CPU for compatibility.
"""

import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration


def caption_images(image_dir: str, trigger: str = "", style: str = ""):
    """Generate captions for all images in directory."""
    
    image_path = Path(image_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    
    image_files = [
        f for f in sorted(image_path.iterdir())
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {image_dir}")
        return
    
    print(f"Found {len(image_files)} images to caption")
    print("Loading BLIP model (CPU mode for compatibility)...")
    
    # Use smaller BLIP model on CPU
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    model.eval()
    
    print("Model loaded! Generating captions...")
    
    captioned = 0
    for img_file in tqdm(image_files, desc="Captioning"):
        caption_file = img_file.with_suffix('.txt')
        
        try:
            image = Image.open(img_file).convert('RGB')
            
            # Generate caption
            inputs = processor(image, return_tensors="pt")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=50)
            base_caption = processor.decode(out[0], skip_special_tokens=True)
            
            # Build final caption
            parts = []
            if trigger:
                parts.append(trigger)
            parts.append(base_caption)
            if style:
                parts.append(style)
            
            final_caption = ", ".join(parts)
            caption_file.write_text(final_caption, encoding='utf-8')
            captioned += 1
            
        except Exception as e:
            print(f"Error with {img_file.name}: {e}")
    
    print(f"\nDone! Captioned {captioned}/{len(image_files)} images")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", "-i", required=True)
    parser.add_argument("--trigger", "-t", default="")
    parser.add_argument("--style", "-s", default="")
    args = parser.parse_args()
    
    caption_images(args.image_dir, args.trigger, args.style)
