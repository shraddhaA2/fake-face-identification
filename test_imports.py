import sys
import io
from pathlib import Path

# Set console output encoding to UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Add project root to Python path
project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print("Python path:", sys.path)

try:
    from src.data.dataset import DeepFakeDataset
    print("[SUCCESS] Imported DeepFakeDataset")
    
    # Test dataset loading
    print("\nTesting dataset loading...")
    dataset = DeepFakeDataset(
        data_dir='data/raw',  # Update this path if needed
        split='train',
        transform=None
    )
    
    # Print dataset info
    print(f"\n[SUCCESS] Dataset loaded with {len(dataset)} samples")
    
    # Print first few samples
    print("\nFirst 5 samples:")
    for i in range(min(5, len(dataset))):
        sample = dataset[i]
        print(f"  Sample {i+1}:")
        print(f"    Path: {sample['path']}")
        print(f"    Label: {sample['label']} (0=real, 1=fake)")
    
    # Check class distribution
    real_count = sum(1 for i in range(len(dataset)) if dataset[i]['label'] == 0)
    fake_count = len(dataset) - real_count
    print(f"\nClass distribution:")
    print(f"  Real: {real_count} samples ({real_count/len(dataset)*100:.1f}%)")
    print(f"  Fake: {fake_count} samples ({fake_count/len(dataset)*100:.1f}%)")
    
    # Check for any potential issues
    if fake_count == 0:
        print("\n⚠️  WARNING: No fake samples found in the dataset!")
    if real_count == 0:
        print("\n⚠️  WARNING: No real samples found in the dataset!")
    
    print("\n[SUCCESS] All tests completed!")
    
except ImportError as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
    
    # Print directory structure for debugging
    print("\nCurrent directory structure:")
    import os
    for root, dirs, files in os.walk('.'):
        level = root.replace('.', '').count(os.sep)
        indent = ' ' * 4 * level
        if os.path.basename(root):
            print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 4 * (level + 1)
        for f in files:
            if f.endswith('.py') or f.endswith('.pyc') or f == '__pycache__':
                print(f"{subindent}{f}")
