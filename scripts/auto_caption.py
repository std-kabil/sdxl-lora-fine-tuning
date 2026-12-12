"""
Automatic Image Captioning Script
==================================
Uses BLIP-2 model to generate captions for training images.
Captions can be customized with a trigger word/style prefix.

Usage:
    python auto_caption.py --image_dir <images> --trigger "neo-futurist style"
"""

import os
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration


class ImageCaptioner:
    """Automatic image captioning using BLIP-2."""
    
    def __init__(self, model_name: str = "Salesforce/blip2-opt-2.7b", device: str = None):
        """
        Initialize the captioning model.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        print(f"Loading BLIP-2 model on {device}...")
        
        self.processor = Blip2Processor.from_pretrained(model_name)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device)
        
        print("Model loaded successfully!")
    
    def caption_image(self, image_path: str, prompt: str = None) -> str:
        """
        Generate a caption for a single image.
        
        Args:
            image_path: Path to the image file
            prompt: Optional prompt to guide caption generation
        
        Returns:
            Generated caption string
        """
        image = Image.open(image_path).convert('RGB')
        
        if prompt:
            inputs = self.processor(image, text=prompt, return_tensors="pt").to(self.device)
        else:
            inputs = self.processor(image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=50,
                num_beams=5,
                early_stopping=True
            )
        
        caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        return caption


def caption_dataset(
    image_dir: str,
    trigger_word: str = "",
    style_suffix: str = "",
    overwrite: bool = False
) -> dict:
    """
    Generate captions for all images in a directory.
    
    Args:
        image_dir: Directory containing images
        trigger_word: Trigger word to prepend to captions (e.g., "nfarch style")
        style_suffix: Style description to append (e.g., "neo-futurist architecture")
        overwrite: Whether to overwrite existing caption files
    
    Returns:
        Dictionary with captioning statistics
    """
    image_path = Path(image_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    
    # Find all images
    image_files = [
        f for f in image_path.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {image_dir}")
        return {'total': 0, 'captioned': 0, 'skipped': 0}
    
    print(f"Found {len(image_files)} images to caption")
    
    # Initialize captioner
    captioner = ImageCaptioner()
    
    stats = {'total': len(image_files), 'captioned': 0, 'skipped': 0}
    
    for img_file in tqdm(image_files, desc="Generating captions"):
        caption_file = img_file.with_suffix('.txt')
        
        # Skip if caption exists and not overwriting
        if caption_file.exists() and caption_file.read_text().strip() and not overwrite:
            stats['skipped'] += 1
            continue
        
        try:
            # Generate base caption
            base_caption = captioner.caption_image(str(img_file))
            
            # Build final caption with trigger word and style
            parts = []
            if trigger_word:
                parts.append(trigger_word)
            parts.append(base_caption)
            if style_suffix:
                parts.append(style_suffix)
            
            final_caption = ", ".join(parts)
            
            # Save caption
            caption_file.write_text(final_caption)
            stats['captioned'] += 1
            
        except Exception as e:
            print(f"Error captioning {img_file}: {e}")
    
    print(f"\nCaptioning complete!")
    print(f"  Captioned: {stats['captioned']}/{stats['total']}")
    print(f"  Skipped: {stats['skipped']}/{stats['total']}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Auto-generate captions for LoRA training images"
    )
    parser.add_argument(
        "--image_dir", "-i",
        type=str,
        required=True,
        help="Directory containing images to caption"
    )
    parser.add_argument(
        "--trigger", "-t",
        type=str,
        default="",
        help="Trigger word to prepend (e.g., 'nfarch style')"
    )
    parser.add_argument(
        "--style", "-s",
        type=str,
        default="",
        help="Style suffix to append (e.g., 'neo-futurist architecture')"
    )
    parser.add_argument(
        "--overwrite", "-o",
        action="store_true",
        help="Overwrite existing caption files"
    )
    
    args = parser.parse_args()
    caption_dataset(args.image_dir, args.trigger, args.style, args.overwrite)


if __name__ == "__main__":
    main()
