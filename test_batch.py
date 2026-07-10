import torch
from torchvision import transforms
from PIL import Image
import os
import glob
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

class DeepfakeTester:
    def __init__(self, model_path='deepfake_detector.pth'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = self.load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self, model_path):
        import torchvision.models as models
        model = models.efficientnet_b0(weights=None)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(num_ftrs, 2)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        model.to(self.device)
        return model
    
    def predict_image(self, image_path):
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                fake_prob = probabilities[0][1].item()
                
            return {
                'prediction': 1 if fake_prob > 0.5 else 0,
                'confidence': max(fake_prob, 1 - fake_prob),
                'fake_probability': fake_prob
            }
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return None

def find_images(directory):
    extensions = ['*.jpg', '*.jpeg', '*.png']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(directory, ext), recursive=True))
    return image_paths

def main():
    # Initialize tester
    tester = DeepfakeTester()
    
    # Define paths
    base_dir = 'data/processed/train'
    real_dir = os.path.join(base_dir, 'real')
    fake_dir = os.path.join(base_dir, 'fake')
    
    # Find all images
    real_images = find_images(real_dir)
    fake_images = find_images(fake_dir)
    
    print(f"Found {len(real_images)} real images")
    print(f"Found {len(fake_images)} fake images")
    
    # Test real images
    print("\nTesting real images...")
    real_results = []
    for img_path in real_images:
        result = tester.predict_image(img_path)
        if result:
            real_results.append((0, result['prediction'], result['fake_probability']))
    
    # Test fake images
    print("\nTesting fake images...")
    fake_results = []
    for img_path in fake_images:
        result = tester.predict_image(img_path)
        if result:
            fake_results.append((1, result['prediction'], result['fake_probability']))
    
    # Combine results
    all_results = real_results + fake_results
    if not all_results:
        print("No valid results to analyze.")
        return
    
    y_true = [x[0] for x in all_results]
    y_pred = [x[1] for x in all_results]
    y_score = [x[2] for x in all_results]
    
    # Calculate metrics
    print("\n" + "="*50)
    print("Classification Report:")
    print("="*50)
    print(classification_report(y_true, y_pred, target_names=['Real', 'Fake']))
    
    print("\nConfusion Matrix:")
    print("="*50)
    print(confusion_matrix(y_true, y_pred))
    print("\n(Note: [True Negative, False Positive]")
    print("       [False Negative, True Positive])")
    
    # Calculate accuracy
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    print(f"\nOverall Accuracy: {accuracy*100:.2f}%")
    
    # Save detailed results
    with open('detection_results.csv', 'w') as f:
        f.write("image_path,true_label,predicted_label,fake_probability,correct\n")
        for i, (true, pred, score) in enumerate(real_results):
            img_path = real_images[i] if i < len(real_images) else "unknown"
            f.write(f'"{img_path}",0,{pred},{score},{true==pred}\n')
        for i, (true, pred, score) in enumerate(fake_results):
            img_path = fake_images[i] if i < len(fake_images) else "unknown"
            f.write(f'"{img_path}",1,{pred},{score},{true==pred}\n')
    
    print("\nDetailed results saved to 'detection_results.csv'")

if __name__ == '__main__':
    main()
