import os
import cv2
import numpy as np

def create_sample_image(size=(256, 256), color=(0, 0, 0), text="Sample", text_color=(255, 255, 255)):
    """Create a simple image with text in the center"""
    img = np.ones((size[1], size[0], 3), dtype=np.uint8)
    img[:] = color
    
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(text, font, 1, 2)[0]
    text_x = (size[0] - text_size[0]) // 2
    text_y = (size[1] + text_size[1]) // 2
    cv2.putText(img, text, (text_x, text_y), font, 1, text_color, 2, cv2.LINE_AA)
    
    return img

def create_test_dataset():
    # Create directories if they don't exist
    os.makedirs('data/raw/train/real', exist_ok=True)
    os.makedirs('data/raw/train/fake', exist_ok=True)
    os.makedirs('data/raw/val/real', exist_ok=True)
    os.makedirs('data/raw/val/fake', exist_ok=True)
    os.makedirs('data/raw/test/real', exist_ok=True)
    os.makedirs('data/raw/test/fake', exist_ok=True)
    
    # Create sample images for training set
    for i in range(5):  # 5 real and 5 fake training images
        # Real images (green background)
        real_img = create_sample_image(
            color=(0, 100, 0),  # Green
            text=f"REAL_{i+1}",
            text_color=(255, 255, 255)
        )
        cv2.imwrite(f'data/raw/train/real/real_{i+1}.jpg', real_img)
        
        # Fake images (red background)
        fake_img = create_sample_image(
            color=(0, 0, 100),  # Red
            text=f"FAKE_{i+1}",
            text_color=(255, 255, 255)
        )
        cv2.imwrite(f'data/raw/train/fake/fake_{i+1}.jpg', fake_img)
    
    # Create sample images for validation set
    for i in range(2):  # 2 real and 2 fake validation images
        real_img = create_sample_image(
            color=(0, 100, 0),
            text=f"VAL_REAL_{i+1}",
            text_color=(255, 255, 255)
        )
        cv2.imwrite(f'data/raw/val/real/val_real_{i+1}.jpg', real_img)
        
        fake_img = create_sample_image(
            color=(0, 0, 100),
            text=f"VAL_FAKE_{i+1}",
            text_color=(255, 255, 255)
        )
        cv2.imwrite(f'data/raw/val/fake/val_fake_{i+1}.jpg', fake_img)
    
    # Create sample images for test set
    for i in range(2):  # 2 real and 2 fake test images
        real_img = create_sample_image(
            color=(0, 100, 0),
            text=f"TEST_REAL_{i+1}",
            text_color=(255, 255, 255)
        )
        cv2.imwrite(f'data/raw/test/real/test_real_{i+1}.jpg', real_img)
        
        fake_img = create_sample_image(
            color=(0, 0, 100),
            text=f"TEST_FAKE_{i+1}",
            text_color=(255, 255, 255)
        )
        cv2.imwrite(f'data/raw/test/fake/test_fake_{i+1}.jpg', fake_img)
    
    print("Test dataset created successfully!")
    print("Training set: 5 real, 5 fake images")
    print("Validation set: 2 real, 2 fake images")
    print("Test set: 2 real, 2 fake images")

if __name__ == "__main__":
    create_test_dataset()
