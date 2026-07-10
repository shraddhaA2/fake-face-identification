import os
from PIL import Image

def check_data_structure():
    base_dir = 'data/train'
    classes = ['real', 'fake']
    
    print("Checking data structure...")
    
    # Check if directories exist
    if not os.path.exists(base_dir):
        print(f"Error: Directory not found: {base_dir}")
        return False
    
    # Check each class directory
    for cls in classes:
        cls_dir = os.path.join(base_dir, cls)
        if not os.path.exists(cls_dir):
            print(f"Error: Directory not found: {cls_dir}")
            return False
        
        # Count images
        images = [f for f in os.listdir(cls_dir) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"Found {len(images)} images in {cls_dir}")
        
        # Check first image
        if images:
            try:
                img_path = os.path.join(cls_dir, images[0])
                img = Image.open(img_path)
                print(f"  Sample image: {images[0]} ({img.size[0]}x{img.size[1]})")
            except Exception as e:
                print(f"  Error loading image: {e}")
                return False
    
    return True

if __name__ == '__main__':
    if check_data_structure():
        print("\nData structure is valid. You can proceed with training.")
        print("Run: python train_model.py")
    else:
        print("\nPlease fix the data structure issues before training.")
