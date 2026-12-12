"""
Dataset Preparation Script for LoRA Training
=============================================
This script prepares images for SDXL LoRA training:
1. Resizes images to 1024x1024 (SDXL native resolution)
2. Converts to RGB format
3. Organizes files for kohya_ss training

Usage:
    python prepare_dataset.py --input_dir <raw_images> --output_dir <processed_images>
"""

import os
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm


def resize_and_crop_center(image: Image.Image, target_size: int = 1024) -> Image.Image:
    """
    Resize and center-crop image to target_size x target_size.
    Maintains aspect ratio by cropping the longer dimension.
    """
    width, height = image.size
    
    # Calculate scaling factor to make smaller dimension = target_size
    scale = target_size / min(width, height)
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    # Resize with high-quality resampling
    image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # Center crop to target_size x target_size
    left = (new_width - target_size) // 2
    top = (new_height - target_size) // 2
    right = left + target_size
    bottom = top + target_size
    
    return image.crop((left, top, right, bottom))


def process_image(input_path: Path, output_path: Path, target_size: int = 1024) -> bool:
    """
    Process a single image: convert to RGB, resize, and save.
    Returns True if successful, False otherwise.
    """
    try:
        with Image.open(input_path) as img:
            # Convert to RGB (handles RGBA, grayscale, etc.)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize and crop
            processed = resize_and_crop_center(img, target_size)
            
            # Save as PNG for lossless quality
            processed.save(output_path, 'PNG', quality=100)
            return True
            
    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return False


def prepare_dataset(input_dir: str, output_dir: str, target_size: int = 1024) -> dict:
    """
    Process all images in input directory and save to output directory.
    
    Args:
        input_dir: Directory containing raw images
        output_dir: Directory to save processed images
        target_size: Target resolution (default 1024 for SDXL)
    
    Returns:
        Dictionary with processing statistics
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Supported image formats
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.gif'}
    
    # Find all images
    image_files = [
        f for f in input_path.iterdir() 
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return {'total': 0, 'success': 0, 'failed': 0}
    
    print(f"Found {len(image_files)} images to process")
    
    stats = {'total': len(image_files), 'success': 0, 'failed': 0}
    
    for i, img_file in enumerate(tqdm(image_files, desc="Processing images")):
        # Generate output filename (padded number for sorting)
        output_filename = f"image_{i+1:03d}.png"
        output_file = output_path / output_filename
        
        if process_image(img_file, output_file, target_size):
            stats['success'] += 1
            
            # Create empty caption file placeholder
            caption_file = output_path / f"image_{i+1:03d}.txt"
            if not caption_file.exists():
                caption_file.write_text("")
        else:
            stats['failed'] += 1
    
    print(f"\nProcessing complete!")
    print(f"  Success: {stats['success']}/{stats['total']}")
    print(f"  Failed: {stats['failed']}/{stats['total']}")
    print(f"\nOutput saved to: {output_path}")
    print(f"\nNext step: Add captions to the .txt files in {output_path}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Prepare images for SDXL LoRA training"
    )
    parser.add_argument(
        "--input_dir", "-i",
        type=str,
        required=True,
        help="Directory containing raw images"
    )
    parser.add_argument(
        "--output_dir", "-o",
        type=str,
        default="./dataset/processed",
        help="Directory to save processed images (default: ./dataset/processed)"
    )
    parser.add_argument(
        "--size", "-s",
        type=int,
        default=1024,
        help="Target image size (default: 1024 for SDXL)"
    )
    
    args = parser.parse_args()
    prepare_dataset(args.input_dir, args.output_dir, args.size)


if __name__ == "__main__":
    main()
