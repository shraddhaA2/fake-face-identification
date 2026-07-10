# Exposing Fake Faces Through Deep Neural Networks

This project implements a deep learning-based approach to detect deepfake images by combining content and trace feature extractors.

## Project Structure
```
.
├── data/                   # Dataset storage
│   ├── raw/               # Raw dataset files
│   └── processed/         # Processed datasets
├── models/                # Saved model checkpoints
├── notebooks/             # Jupyter notebooks for experiments
├── results/               # Evaluation results and plots
├── src/                   # Source code
│   ├── data/             # Data loading and preprocessing
│   ├── models/           # Model architectures
│   ├── features/         # Feature extraction modules
│   ├── train.py          # Training script
│   └── evaluate.py       # Evaluation script
├── utils/                 # Utility scripts
├── environment.yml        # Conda environment
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Setup
1. Create conda environment:
```bash
conda env create -f environment.yml
conda activate deepfake-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage
1. Prepare your dataset in the `data/raw` directory
2. Train the model:
```bash
python src/train.py --data_dir data/raw --model_dir models
```
3. Evaluate the model:
```bash
python src/evaluate.py --data_dir data/processed --model_path models/best_model.pth
```

## Datasets
- FaceForensics++
- Celeb-DF
- Custom datasets (place in `data/raw`)

## Model Architecture
- Content Feature Extractor: ResNet50
- Trace Feature Extractor: PRNU + Frequency Analysis
- Classifier: Multi-layer Perceptron

## License
MIT
