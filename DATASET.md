# FaceForensics++ Dataset Setup

This guide explains how to set up and use the FaceForensics++ dataset for deepfake detection.

## Prerequisites

1. Download the FaceForensics++ dataset from the official source:
   - [FaceForensics++ GitHub](https://github.com/ondyari/FaceForensics/)
   - [Official Dataset Page](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md#download)

2. Extract the dataset to a directory of your choice (e.g., `C:/datasets/faceforensics++`)

## Directory Structure

The dataset should have the following structure:

```
FaceForensics++/
├── downloaded_videos/
├── original_sequences/
│   └── youtube/
│       ├── c0/
│       ├── c23/
│       └── c40/
└── manipulated_sequences/
    ├── Deepfakes/
    │   ├── c0/
    │   ├── c23/
    │   └── c40/
    ├── Face2Face/
    ├── FaceSwap/
    └── NeuralTextures/
```

## Preparing the Dataset

1. Run the preparation script to organize the dataset:

```bash
python prepare_faceforensics.py --ffpp_dir /path/to/FaceForensics++ --compression c23
```

Arguments:
- `--ffpp_dir`: Path to the root directory of the FaceForensics++ dataset
- `--compression`: Compression level to use (`c0`=raw, `c23`=HQ, `c40`=LQ, default: `c23`)

2. The script will create the following structure in `data/faceforensics/`:

```
data/faceforensics/
├── train/
│   ├── real/     # Training real images
│   └── fake/     # Training fake images
├── val/
│   ├── real/     # Validation real images
│   └── fake/     # Validation fake images
└── test/
    ├── real/     # Test real images
    └── fake/     # Test fake images
```

## Using the Dataset

You can now use the dataset with the `DeepFakeDataset` class in `src/data/dataset.py`:

```python
from src.data.dataset import DeepFakeDataset
from torch.utils.data import DataLoader

# Create dataset
dataset = DeepFakeDataset(
    data_dir='data/faceforensics',
    split='train',  # 'train', 'val', or 'test'
    transform=your_transforms
)

# Create dataloader
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
```

## Dataset Statistics

- **Training set**: 720 videos (0-719)
- **Validation set**: 120 videos (720-839)
- **Test set**: 140 videos (840-979)

Each video has been manipulated using 4 different methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures), resulting in a large number of training examples.

## Notes

- The dataset is quite large (several hundred GB for all compression levels)
- Consider using the `c23` (HQ) compression level for a good balance between quality and size
- The preparation script creates symlinks by default to save disk space
- On Windows, you might need to run the script as Administrator to create symlinks
