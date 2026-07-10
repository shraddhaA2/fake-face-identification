import os
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from PIL import Image
import random
from pathlib import Path

def get_class_distribution(data_dir):
    """Analyze class distribution in the dataset."""
    splits = ['train', 'val', 'test']
    classes = ['real', 'fake']
    
    print("\n=== Class Distribution ===")
    
    for split in splits:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            print(f"\n{split.capitalize()} directory not found at {split_dir}")
            continue
            
        print(f"\n--- {split.upper()} SET ---")
        total = 0
        
        for class_name in classes:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: {class_dir} not found")
                continue
                
            num_images = len([f for f in os.listdir(class_dir) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            print(f"{class_name.upper()}: {num_images} images")
            total += num_images
            
        print(f"TOTAL: {total} images")

def visualize_samples(data_dir, num_samples=5):
    """Visualize random samples from each class."""
    splits = ['train', 'val']
    classes = ['real', 'fake']
    
    for split in splits:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            continue
            
        print(f"\n=== {split.upper()} SET SAMPLES ===")
        
        fig, axes = plt.subplots(2, num_samples, figsize=(20, 8))
        fig.suptitle(f'Sample Images - {split.upper()} Set', fontsize=16)
        
        for i, class_name in enumerate(classes):
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            # Get random samples
            image_files = [f for f in os.listdir(class_dir) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            if not image_files:
                print(f"No images found in {class_dir}")
                continue
                
            samples = random.sample(image_files, min(num_samples, len(image_files)))
            
            # Plot samples
            for j, img_file in enumerate(samples):
                img_path = os.path.join(class_dir, img_file)
                try:
                    img = Image.open(img_path).convert('RGB')
                    axes[i, j].imshow(img)
                    axes[i, j].set_title(f"{class_name}\n{img.size[0]}x{img.size[1]}")
                    axes[i, j].axis('off')
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        plt.tight_layout()
        plt.show()

def check_data_leakage(data_dir):
    """Check for potential data leakage between train/val/test sets."""
    print("\n=== Checking for Data Leakage ===")
    
    # Get all image hashes across all splits
    image_hashes = {}
    duplicates = set()
    
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            continue
            
        for class_name in ['real', 'fake']:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            for img_file in os.listdir(class_dir):
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                    
                img_path = os.path.join(class_dir, img_file)
                try:
                    # Simple hash using file size and first 1KB of content
                    file_size = os.path.getsize(img_path)
                    with open(img_path, 'rb') as f:
                        file_hash = hash((file_size, f.read(1024)))
                        
                    if file_hash in image_hashes:
                        duplicates.add((img_path, image_hashes[file_hash]))
                    else:
                        image_hashes[file_hash] = img_path
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
    
    if duplicates:
        print("\n⚠️  Potential data leakage found! The following images appear in multiple sets:")
        for dup in list(duplicates)[:10]:  # Show first 10 duplicates
            print(f"- {dup[0]}")
            print(f"  is duplicate of {dup[1]}")
        if len(duplicates) > 10:
            print(f"... and {len(duplicates)-10} more duplicates")
    else:
        print("✅ No duplicate images found across different sets")

if __name__ == "__main__":
    data_dir = os.path.join('data', 'raw')  # Update this path if needed
    
    print(f"Analyzing dataset at: {os.path.abspath(data_dir)}")
    
    # Run analyses
    get_class_distribution(data_dir)
    visualize_samples(data_dir, num_samples=5)
    check_data_leakage(data_dir)
