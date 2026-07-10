from flask import Flask, render_template, request, jsonify
import os
import torch
from PIL import Image
import numpy as np
import io
import base64
from torchvision import transforms
from src.models.deepfake_detector import build_model

app = Flask(__name__)

# Initialize model
model = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_model():
    global model
    # Initialize with the same architecture as during training
    model = build_model(
        model_name='deepfake_detector',
        content_backbone='resnet50',
        content_pretrained=False,
        num_classes=2
    )
    # Load your trained weights here
    # model.load_state_dict(torch.load('path/to/your/model.pth', map_location=device))
    model = model.to(device)
    model.eval()

# Preprocess image function
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0).to(device)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        # Read and preprocess image
        image = Image.open(file.stream).convert('RGB')
        input_tensor = preprocess_image(image)
        
        # Make prediction
        with torch.no_grad():
            logits, _ = model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred].item()
        
        # Convert image to base64 for display
        buffered = io.BytesIO()
        image.thumbnail((400, 400))
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            'prediction': 'Fake' if pred == 1 else 'Real',
            'confidence': float(confidence),
            'image': f'data:image/png;base64,{img_str}'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)
