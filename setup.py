from setuptools import find_packages, setup

setup(
    name="multimodal-biometrics-mlops",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "hydra-core>=1.3.0",
        "omegaconf>=2.3.0",
        "ray>=2.9.0",
        "pyarrow>=14.0.0",
        "psycopg2-binary>=2.9.9",
        "Pillow>=10.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "tqdm>=4.65.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.5.0",
        "mlflow>=2.10.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "prefect>=3.0.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": ["ruff", "mypy", "pytest", "httpx"],
        "dvc": ["dvc>=3.30.0"],
    },
)
