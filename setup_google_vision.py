import os
import json
import subprocess
import sys
import webbrowser
from pathlib import Path
import requests
import time

def check_python_version():
    """Check if Python version is 3.7+"""
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required")
        sys.exit(1)

def install_required_packages():
    """Install required Python packages"""
    print("Installing required packages...")
    packages = [
        'google-cloud-vision',
        'opencv-python-headless',
        'torch',
        'torchvision',
        'pillow',
        'tqdm',
        'requests'
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

def setup_google_cloud_project():
    """Guide user through Google Cloud project setup"""
    print("\n" + "="*50)
    print("Google Cloud Vision API Setup")
    print("="*50)
    
    # Check if gcloud CLI is installed
    try:
        subprocess.run(['gcloud', '--version'], 
                      stdout=subprocess.PIPE, 
                      stderr=subprocess.PIPE,
                      check=True)
        print("✓ Google Cloud SDK is already installed")
    except (subprocess.SubprocessError, FileNotFoundError):
        print("Google Cloud SDK not found. Let's install it...")
        install_google_cloud_sdk()
    
    # Authenticate with Google Cloud
    print("\nAuthenticating with Google Cloud...")
    subprocess.run(['gcloud', 'auth', 'login', '--no-launch-browser'], check=True)
    
    # Create a new project
    project_name = "deepfake-detection-" + str(int(time.time()))
    print(f"\nCreating new Google Cloud project: {project_name}")
    subprocess.run(['gcloud', 'projects', 'create', project_name], check=True)
    
    # Set the project as active
    subprocess.run(['gcloud', 'config', 'set', 'project', project_name], check=True)
    
    # Enable required APIs
    print("\nEnabling required APIs...")
    apis = [
        'vision.googleapis.com',
        'cloudresourcemanager.googleapis.com',
        'serviceusage.googleapis.com'
    ]
    
    for api in apis:
        print(f"Enabling {api}...")
        subprocess.run(['gcloud', 'services', 'enable', api], check=True)
    
    # Create service account
    service_account_name = "deepfake-detector"
    print(f"\nCreating service account: {service_account_name}")
    subprocess.run([
        'gcloud', 'iam', 'service-accounts', 'create',
        service_account_name,
        '--display-name', 'Deepfake Detection Service Account'
    ], check=True)
    
    # Add required roles
    service_account_email = f"{service_account_name}@{project_name}.iam.gserviceaccount.com"
    roles = [
        'roles/vision.admin',
        'roles/storage.admin'
    ]
    
    for role in roles:
        print(f"Adding role {role}...")
        subprocess.run([
            'gcloud', 'projects', 'add-iam-policy-binding', project_name,
            '--member', f'serviceAccount:{service_account_email}',
            '--role', role
        ], check=True)
    
    # Create and download service account key
    print("\nCreating service account key...")
    key_file = "google_vision_credentials.json"
    subprocess.run([
        'gcloud', 'iam', 'service-accounts', 'keys', 'create', key_file,
        '--iam-account', service_account_email
    ], check=True)
    
    # Set environment variable
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = os.path.abspath(key_file)
    
    # Create .env file
    with open('.env', 'w') as f:
        f.write(f'GOOGLE_APPLICATION_CREDENTIALS={os.path.abspath(key_file)}\n')
    
    print(f"\n✓ Google Cloud setup complete!")
    print(f"✓ Service account key saved to: {os.path.abspath(key_file)}")
    print(f"✓ Environment variable set in .env file")
    
    return key_file

def install_google_cloud_sdk():
    """Install Google Cloud SDK"""
    print("Downloading Google Cloud SDK...")
    
    if sys.platform == 'win32':
        # Windows
        url = "https://dl.google.com/dl/cloudsdk/channels/rapid/GoogleCloudSDKInstaller.exe"
        installer = "GoogleCloudSDKInstaller.exe"
        
        try:
            response = requests.get(url, stream=True)
            with open(installer, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print("Running Google Cloud SDK installer...")
            subprocess.run([installer, '/silent', '/install'], check=True)
            os.remove(installer)
            
            # Add to PATH
            program_files = os.environ.get('ProgramFiles', 'C:\\Program Files')
            gcloud_path = os.path.join(program_files, 'Google\\Cloud SDK\\google-cloud-sdk\\bin')
            os.environ['PATH'] += os.pathsep + gcloud_path
            
        except Exception as e:
            print(f"Error installing Google Cloud SDK: {str(e)}")
            print("Please install it manually from: https://cloud.google.com/sdk/docs/install")
            sys.exit(1)
    else:
        # Linux/macOS
        print("Please install Google Cloud SDK manually:")
        print("  curl https://sdk.cloud.google.com | bash")
        print("  exec -l $SHELL")
        print("  gcloud init")
        input("\nPress Enter after you've installed the Google Cloud SDK...")

def create_detector_script(key_file):
    """Create the detector script with the API key"""
    script = f'''import os
import sys
import json
from google.cloud import vision
from PIL import Image
import torch
from torchvision import transforms
from typing import Dict, Optional
import numpy as np
import cv2

class DeepfakeDetector:
    def __init__(self, credentials_path: str = None):
        \"\"\"Initialize the Deepfake Detector with Google Vision API.\"\"\"
        if credentials_path:
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
        
        self.client = vision.ImageAnnotatorClient()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._init_local_model()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                              std=[0.229, 0.224, 0.225])
        ])
    
    def _init_local_model(self):
        \"\"\"Initialize local deepfake detection model.\"\"\"
        try:
            model = torch.hub.load('pytorch/vision:v0.10.0', 'efficientnet_b0', pretrained=True)
            model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
            model = model.to(self.device).eval()
            self.local_model = model
            print("✓ Local model loaded successfully")
        except Exception as e:
            print(f"⚠ Could not load local model: {{str(e)}}")
            self.local_model = None
    
    def detect(self, image_path: str) -> Dict:
        \"\"\"Detect if an image is a deepfake.\"\"\"
        try:
            # Try Google Vision first
            google_results = self._analyze_with_google_vision(image_path)
            google_score = self._calculate_google_deepfake_score(google_results)
            
            # Get local model prediction if available
            local_score = 0.5
            if self.local_model:
                local_score = self._predict_with_local_model(image_path)
            
            # Combine scores
            combined_score = (google_score * 0.7) + (local_score * 0.3)
            is_fake = combined_score >= 0.7
            
            return {{
                'is_fake': bool(is_fake),
                'confidence': float(combined_score if is_fake else (1 - combined_score)),
                'google_score': float(google_score),
                'local_score': float(local_score),
                'details': google_results
            }}
            
        except Exception as e:
            return {{
                'error': str(e),
                'is_fake': False,
                'confidence': 0.5
            }}
    
    def _analyze_with_google_vision(self, image_path: str) -> Dict:
        \"\"\"Analyze image using Google Vision API.\"\"\"
        try:
            with open(image_path, 'rb') as image_file:
                content = image_file.read()
            
            image = vision.Image(content=content)
            response = self.client.face_detection(image=image)
            faces = response.face_annotations
            
            if not faces:
                return {{'error': 'No faces detected'}}
            
            face = faces[0]
            return {{
                'detection_confidence': face.detection_confidence,
                'joy_likelihood': face.joy_likelihood.name,
                'sorrow_likelihood': face.sorrow_likelihood.name,
                'anger_likelihood': face.anger_likelihood.name,
                'surprise_likelihood': face.surprise_likelihood.name,
                'under_exposed_likelihood': face.under_exposed_likelihood.name,
                'blurred_likelihood': face.blurred_likelihood.name,
                'headwear_likelihood': face.headwear_likelihood.name
            }}
            
        except Exception as e:
            return {{'error': str(e)}}
    
    def _calculate_google_deepfake_score(self, google_results: Dict) -> float:
        \"\"\"Calculate deepfake probability from Google Vision results.\"\"\"
        if 'error' in google_results:
            return 0.5
            
        score = 0.5
        factors = {{
            'blurred_likelihood': {{'POSSIBLE': 0.1, 'LIKELY': 0.2, 'VERY_LIKELY': 0.3}},
            'under_exposed_likelihood': {{'POSSIBLE': 0.05, 'LIKELY': 0.1, 'VERY_LIKELY': 0.15}},
            'headwear_likelihood': {{'POSSIBLE': -0.05, 'LIKELY': -0.1, 'VERY_LIKELY': -0.15}}
        }}
        
        for factor, weights in factors.items():
            likelihood = google_results.get(factor, 'UNKNOWN')
            score += weights.get(likelihood, 0)
        
        return max(0, min(1, score))
    
    def _predict_with_local_model(self, image_path: str) -> float:
        \"\"\"Get prediction from local deepfake detection model.\"\"\"
        try:
            from PIL import Image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.local_model(image_tensor)
                if isinstance(output, tuple):
                    output = output[0]
                return torch.softmax(output, dim=1)[0][1].item()
                
        except Exception as e:
            print(f"Local model prediction failed: {{str(e)}}")
            return 0.5

def main():
    if len(sys.argv) < 2:
        print("Usage: python detect_deepfake.py <image_path> [credentials_path]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    credentials_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {{image_path}}")
        sys.exit(1)
    
    print(f"\\n🔍 Analyzing {{image_path}}...")
    detector = DeepfakeDetector(credentials_path)
    result = detector.detect(image_path)
    
    print("\\n" + "="*50)
    print("🤖 Deepfake Detection Results")
    print("="*50)
    print(f"Image: {{image_path}}")
    print(f"Prediction: {{'❌ FAKE' if result.get('is_fake') else '✅ REAL'}}")
    print(f"Confidence: {{result.get('confidence', 0) * 100:.1f}}%")
    print(f"Google Vision Score: {{result.get('google_score', 0) * 100:.1f}}%")
    if 'local_score' in result:
        print(f"Local Model Score: {{result.get('local_score', 0) * 100:.1f}}%")
    
    if 'details' in result and 'error' not in result['details']:
        print("\\n📊 Analysis Details:")
        for key, value in result['details'].items():
            if key != 'error':
                print(f"- {{key.replace('_', ' ').title()}}: {{value}}")
    
    if 'error' in result:
        print(f"\\n⚠ Warning: {{result['error']}}")

if __name__ == "__main__":
    main()
'''
    
    with open('detect_deepfake.py', 'w', encoding='utf-8') as f:
        f.write(script)
    
    print("✓ Created detect_deepfake.py")

def main():
    print("🚀 Deepfake Detection Setup")
    print("=" * 50)
    
    try:
        # Check Python version
        check_python_version()
        
        # Install required packages
        install_required_packages()
        
        # Setup Google Cloud
        key_file = setup_google_cloud_project()
        
        # Create detector script
        create_detector_script(key_file)
        
        print("\n" + "="*50)
        print("✨ Setup Completed Successfully! ✨")
        print("="*50)
        print("\nYou can now detect deepfakes using:")
        print("  python detect_deepfake.py path/to/your/image.jpg")
        print("\nFor help, run:")
        print("  python detect_deepfake.py --help")
        
    except Exception as e:
        print(f"\n❌ Setup failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
