import os
import shutil
from pathlib import Path
from tqdm import tqdm

def setup_faceforensics_structure():
    """Create the directory structure for the FaceForensics++ dataset."""
    # Base directories
    base_dirs = {
        'original': 'original_sequences/youtube',
        'deepfakes': 'manipulated_sequences/Deepfakes',
        'face2face': 'manipulated_sequences/Face2Face',
        'faceswap': 'manipulated_sequences/FaceSwap',
        'neuraltextures': 'manipulated_sequences/NeuralTextures',
        'deepfakedetection': 'manipulated_sequences/DeepFakeDetection'
    }
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        os.makedirs(f'data/faceforensics/{split}/real', exist_ok=True)
        os.makedirs(f'data/faceforensics/{split}/fake', exist_ok=True)
    
    return base_dirs

def get_video_splits():
    """Return the train/val/test split for FaceForensics++ videos."""
    # These are the original splits from the paper
    train_videos = list(range(0, 720))
    val_videos = list(range(720, 840))
    test_videos = list(range(840, 1000))
    
    return {
        'train': [f'{i:03d}' for i in train_videos],
        'val': [f'{i:03d}' for i in val_videos],
        'test': [f'{i:03d}' for i in test_videos]
    }

def process_dataset(ffpp_dir, compression='c23'):
    """Process the FaceForensics++ dataset and organize it for our training.
    
    Args:
        ffpp_dir: Path to the root directory of the FaceForensics++ dataset
        compression: Which compression level to use ('c0', 'c23', or 'c40')
    """
    print("Setting up directory structure...")
    base_dirs = setup_faceforensics_structure()
    splits = get_video_splits()
    
    # Process original videos (real)
    print("\nProcessing original videos (real)...")
    orig_dir = os.path.join(ffpp_dir, base_dirs['original'], compression, 'images')
    process_videos(orig_dir, 'real', splits)
    
    # Process manipulated videos (fake)
    for method in ['deepfakes', 'face2face', 'faceswap', 'neuraltextures']:
        print(f"\nProcessing {method} videos (fake)...")
        manip_dir = os.path.join(ffpp_dir, base_dirs[method], compression, 'images')
        process_videos(manip_dir, 'fake', splits)

def process_videos(src_dir, label, splits):
    """Process videos from a source directory and copy them to the appropriate split."""
    if not os.path.exists(src_dir):
        print(f"Warning: Directory not found: {src_dir}")
        return
    
    # Get all video folders
    video_folders = [f for f in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, f))]
    
    for video in tqdm(video_folders, desc=f"Processing {label} videos"):
        # Determine which split this video belongs to
        video_id = video.split('_')[0]
        split = None
        
        if video_id in splits['train']:
            split = 'train'
        elif video_id in splits['val']:
            split = 'val'
        elif video_id in splits['test']:
            split = 'test'
        else:
            continue  # Skip videos not in any split
        
        # Create destination directory
        dest_dir = f'data/faceforensics/{split}/{label}'
        
        # Copy all frames
        src_video_dir = os.path.join(src_dir, video)
        for frame in os.listdir(src_video_dir):
            if frame.lower().endswith(('.png', '.jpg', '.jpeg')):
                src_path = os.path.join(src_video_dir, frame)
                dest_path = os.path.join(dest_dir, f"{video}_{frame}")
                
                # Create a symlink instead of copying to save space
                try:
                    if not os.path.exists(dest_path):
                        os.symlink(os.path.abspath(src_path), dest_path)
                except OSError as e:
                    # If symlink fails (e.g., on Windows without admin), copy the file
                    if not os.path.exists(dest_path):
                        shutil.copy2(src_path, dest_path)

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare FaceForensics++ dataset for training')
    parser.add_argument('--ffpp_dir', type=str, required=True,
                        help='Path to the root directory of the FaceForensics++ dataset')
    parser.add_argument('--compression', type=str, default='c23',
                        choices=['c0', 'c23', 'c40'],
                        help='Compression level to use (c0=raw, c23=HQ, c40=LQ)')
    
    args = parser.parse_args()
    
    print(f"Preparing FaceForensics++ dataset from: {args.ffpp_dir}")
    print(f"Using compression level: {args.compression}")
    
    process_dataset(args.ffpp_dir, args.compression)
    
    print("\nDataset preparation complete!")
    print("Dataset structure:")
    print("data/faceforensics/")
    print("├── train/")
    print("│   ├── real/     # Training real images")
    print("│   └── fake/     # Training fake images")
    print("├── val/")
    print("│   ├── real/     # Validation real images")
    print("│   └── fake/     # Validation fake images")
    print("└── test/")
    print("    ├── real/     # Test real images")
    print("    └── fake/     # Test fake images")

if __name__ == "__main__":
    main()
