import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import os
def diagnose_model(model, dataloader, device, class_names=None):
    """
    Comprehensive model diagnosis including metrics, visualizations, and prediction analysis.
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_features = []
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Running diagnosis"):
            inputs = inputs.to(device)
            outputs, features_dict = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
            if 'features' in features_dict:
                all_features.append(features_dict['features'].cpu().numpy())
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    # Set default class names if not provided
    if class_names is None:
        class_names = [f'Class {i}' for i in range(all_probs.shape[1])]
    # Print diagnostic header
    print("\n" + "="*60)
    print("MODEL DIAGNOSIS REPORT".center(60))
    print("="*60)
    # 1. Basic Prediction Analysis
    print("\n" + "="*30)
    print("PREDICTION ANALYSIS".center(30))
    print("="*30)
    # Class distribution in predictions
    unique, counts = np.unique(all_preds, return_counts=True)
    pred_dist = dict(zip([class_names[u] for u in unique], counts))
    print(f"\nPrediction Distribution: {pred_dist}")
    # Confidence analysis
    print("\nConfidence Analysis:")
    print(f"  Average confidence: {all_probs.max(axis=1).mean():.4f}")
    print(f"  Min confidence: {all_probs.max(axis=1).min():.4f}")
    print(f"  Max confidence: {all_probs.max(axis=1).max():4f}")
    # 2. Performance Metrics
    print("\n" + "="*30)
    print("PERFORMANCE METRICS".center(30))
    print("="*30)
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(cm)
    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))
    # 3. Visualization
    print("\nGenerating visualizations...")
    try:
        plt.figure(figsize=(15, 5))
        # Confusion matrix heatmap
        plt.subplot(1, 2, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        # Confidence distribution
        plt.subplot(1, 2, 2)
        for i in range(len(class_names)):
            sns.kdeplot(all_probs[all_labels == i, i], label=f'{class_names[i]} (True)')
        plt.title('Prediction Confidence by True Class')
        plt.xlabel('Confidence')
        plt.ylabel('Density')
        plt.legend()
        # Save the figure
        os.makedirs('diagnostics', exist_ok=True)
        plt.tight_layout()
        plt.savefig('diagnostics/diagnosis_plots.png')
        plt.close()
        print("Visualizations saved to 'diagnostics/diagnosis_plots.png'")
    except Exception as e:
        print(f"Could not generate visualizations: {str(e)}")
    return {
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'confusion_matrix': cm,
        'class_names': class_names
    }
def check_data_loading(dataset, num_samples=5):
    """Verify that data is being loaded and preprocessed correctly."""
    print("\n" + "="*60)
    print("DATA LOADING VERIFICATION".center(60))
    print("="*60)
    print(f"\nDataset size: {len(dataset)} samples")
    print(f"Number of classes: {len(set(dataset.targets)) if hasattr(dataset, 'targets') else 'N/A'}")
    if hasattr(dataset, 'class_to_idx'):
        print("\nClass mappings:")
        for class_name, idx in dataset.class_to_idx.items():
            print(f"  {class_name}: {idx}")
    # Check sample data
    print("\nSample data points:")
    for i in range(min(num_samples, len(dataset))):
        try:
            img, label = dataset[i]
            print(f"\nSample {i+1}:")
            print(f"  Label: {label} ({dataset.classes[label] if hasattr(dataset, 'classes') else 'N/A'})")
            print(f"  Image type: {type(img)}")
            if isinstance(img, torch.Tensor):
                print(f"  Shape: {tuple(img.shape)}")
                print(f"  Value range: {img.min().item():.3f} to {img.max().item():.3f}")
                print(f"  Mean: {img.mean().item():.3f}, Std: {img.std().item():.3f}")
                if torch.any(torch.isnan(img)):
                    print("  WARNING: Image contains NaN values!")
                if torch.all(img == 0):
                    print("  WARNING: Image contains only zeros!")
        except Exception as e:
            print(f"Error checking sample {i}: {str(e)}")
            continue
if __name__ == "__main__":
    print("This is a diagnostic module. Import these functions into your training script:")
    print("  from diagnose import diagnose_model, check_data_loading")
