import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
from torchvision import transforms, models
import numpy as np
from pathlib import Path

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def load_model(model_path='best_model.pth'):
    """Load the trained model with weights"""
    # Check if model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please train the model first.")
    
    # Initialize the model architecture (must match training)
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)  # Binary classification
    
    # Load the trained weights
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model

def preprocess_image(image_path):
    """Preprocess the image for model prediction"""
    try:
        # Define the same transforms as used during training
        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225]),
        ])
        
        # Open and validate image
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        return preprocess(image).unsqueeze(0)
        
    except Exception as e:
        print(f"Error preprocessing image: {str(e)}")
        raise

# Load the trained model
try:
    model = load_model('best_model.pth')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {str(e)}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if not any(file.filename.lower().endswith(f'.{ext}') for ext in ALLOWED_EXTENSIONS):
        return jsonify({'error': 'Invalid file type. Please upload a JPG, JPEG, or PNG image.'}), 400
    
    try:
        # Save the uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Preprocess the image
        input_tensor = preprocess_image(filepath)
        
        # Make prediction
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1)
            fake_prob = probabilities[0][1].item()  # Probability of being fake
            is_fake = fake_prob > 0.5
            confidence = max(fake_prob, 1 - fake_prob) * 100  # Confidence in the prediction
            
            # Get the class probabilities
            real_prob = 1 - fake_prob
            
            # Prepare the result
            result = {
                'is_fake': bool(is_fake),
                'confidence': round(confidence, 2),
                'probabilities': {
                    'real': round(real_prob * 100, 2),
                    'fake': round(fake_prob * 100, 2)
                },
                'image_url': f'/static/uploads/{filename}'
            }
            
            return jsonify(result)
            
    except Exception as e:
        # Clean up the uploaded file if there was an error
        if 'filepath' in locals() and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)
