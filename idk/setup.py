    `om setuptools import setup, find_packages

setup(
    name="deepfake-detection",
    version="0.1",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=1.9.0",
        "torchvision>=0.10.0",
        "numpy>=1.19.5",
        "opencv-python>=4.5.3",
        "tqdm>=4.62.0",
        "Pillow>=8.3.1",
    ],
    python_requires=">=3.7",
)
