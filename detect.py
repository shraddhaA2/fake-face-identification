import torch
from torchvision import transforms
from PIL import Image
import os
import sys

class DeepfakeDetector:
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
        
        if not os.path.exists(model_path):
            print(f"Model not found at {model_path}")
            return None
            
        model = models.efficientnet_b0(weights=None)  # Updated to use new weights API
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(num_ftrs, 2)
        
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        model.to(self.device)
        print(f"Model loaded from {model_path}")
        return model
    
    def predict(self, image_path):
        try:
            # Handle paths with spaces by removing any quotes
            image_path = image_path.strip('"\'')
            
            if not os.path.exists(image_path):
                return {'error': 'Image not found', 'path': image_path}
            
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                fake_prob = probabilities[0][1].item()
                
            return {
                'is_fake': fake_prob > 0.5,
                'confidence': max(fake_prob, 1 - fake_prob),
                'fake_probability': fake_prob
            }
        except Exception as e:
            return {'error': str(e), 'type': type(e).__name__}

def main():
    if len(sys.argv) < 2:
        print("Usage: python detect.py <path_to_image>")
        return
    
    image_path = sys.argv[1]
    detector = DeepfakeDetector()
    
    if detector.model is None:
        print("Failed to load model")
        return
    
    result = detector.predict(image_path)
    
    print("\n=== Deepfake Detection Result ===")
    if 'error' in result:
        print(f"Error: {result['error']}")
        if 'type' in result:
            print(f"Type: {result['type']}")
        if 'path' in result:
            print(f"Path: {result['path']}")
    else:
        print(f"Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
        print(f"Confidence: {result['confidence']*100:.2f}%")
        print(f"Fake Probability: {result['fake_probability']*100:.2f}%")

if __name__ == '__main__':
    main()
