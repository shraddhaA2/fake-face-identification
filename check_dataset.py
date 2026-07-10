import os
import sys
from src.data.dataset import DeepFakeDataset

def check_dataset(data_dir):
    # Check each split
    for split in ['train', 'val', 'test']:
        print(f"\nChecking {split} dataset...")
        try:
            # Create dataset instance
            dataset = DeepFakeDataset(
                data_dir=data_dir,
                split=split,
                transform=None  # No transforms needed for counting
            )
            
            # Count samples per class
            class_counts = {0: 0, 1: 0}
            for sample in dataset.samples:
                class_counts[sample['label']] += 1
            
            print(f"Total samples: {len(dataset.samples)}")
            print(f"Real samples: {class_counts[0]} ({class_counts[0]/len(dataset.samples)*100:.1f}%)")
            print(f"Fake samples: {class_counts[1]} ({class_counts[1]/len(dataset.samples)*100:.1f}%)")
            
            # Print first few samples for verification
            print("\nSample paths and labels:")
            for i in range(min(5, len(dataset.samples))):
                sample = dataset.samples[i]
                print(f"  {os.path.basename(sample['image_path'])}: {'real' if sample['label'] == 0 else 'fake'}")
                
        except Exception as e:
            print(f"Error processing {split} split: {str(e)}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = os.path.join('data', 'raw')
    
    print(f"Checking dataset in: {os.path.abspath(data_dir)}")
    check_dataset(data_dir)
