import os
import sys
from src.data.dataset import DeepFakeDataset

def check_dataset(data_dir):
    """Check dataset loading and print detailed information"""
    print("\n" + "="*50)
    print("DATASET LOADING TEST")
    print("="*50)
    
    for split in ['train', 'val', 'test']:
        print(f"\n{'='*50}")
        print(f"CHECKING {split.upper()} SPLIT")
        print(f"{'='*50}")
        
        try:
            # Create dataset with minimal transforms
            dataset = DeepFakeDataset(
                data_dir=data_dir,
                split=split,
                transform=None  # No transforms for testing
            )
            
            # Print first 3 samples
            print("\nFirst 3 samples:")
            for i in range(min(3, len(dataset))):
                sample = dataset[i]  # This will trigger __getitem__
                print(f"\nSample {i+1}:")
                print(f"  Path: {sample['image_path']}")
                print(f"  Label: {sample['label']} (0=real, 1=fake)")
                print(f"  Image shape: {sample['image'].shape}")
                print(f"  Image range: {sample['image'].min()} to {sample['image'].max()}")
            
            # Print class distribution
            real_count = sum(1 for x in dataset.samples if x['label'] == 0)
            fake_count = len(dataset.samples) - real_count
            
            print("\nClass Distribution:")
            print(f"  Real: {real_count} samples")
            print(f"  Fake: {fake_count} samples")
            print(f"  Total: {len(dataset.samples)} samples")
            
            if fake_count == 0:
                print("\n❌ WARNING: No fake images found in this split!")
            
        except Exception as e:
            print(f"\n❌ Error loading {split} split: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = os.path.join('data', 'raw')
    
    print(f"Using data directory: {os.path.abspath(data_dir)}")
    check_dataset(data_dir)
