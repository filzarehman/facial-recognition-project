# End-to-End Facial Recognition System

A facial recognition system developed for the ANN and Deep Learning Lab semester project. It uses a PyTorch Siamese neural network to generate face embeddings and compare facial identities.

## Features

- Face detection using YOLOv8n-Face.
- Facial feature extraction using a Siamese neural network.
- Triplet loss for embedding learning.
- Image-based facial recognition.
- Live webcam recognition.
- Person registration using reference images.
- Face verification between two images.
- Registered identity database.
- Unknown-person rejection using distance and identity-margin checks.
- FastAPI backend and HTML, CSS, JavaScript frontend.

## Technology Stack

- Python
- PyTorch
- OpenCV
- Ultralytics YOLO
- FastAPI
- Uvicorn
- HTML, CSS, JavaScript
- Bootstrap

## Project Structure

```text
facial-recognition-project/
├── backend/
│   └── main.py
├── data/
│   └── processed/
│       └── identity_splits.json
├── frontend/
│   ├── index.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
├── notebooks/
├── results/
│   ├── training_curve.png
│   ├── test_metrics.json
│   └── roc_curve.png
├── saved_models/
│   ├── best_model.pth
│   └── face_detection/
│       └── yolov8n-face.pt
├── src/
│   ├── dataset/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── recognition/
│   └── utils/
├── tests/
│   └── test_model.py
├── .gitignore
├── requirements.txt
├── run_project.bat
└── README.md
```

## Dataset

The project uses the Labeled Faces in the Wild (LFW) dataset.

The dataset loader uses:

- Minimum images per identity: 10
- Image resize factor: 0.5
- Grayscale images
- Input dimensions: 62 × 47 pixels

The dataset is divided into training, validation, and testing identity splits to keep identities separate across these sets.

The dataset is downloaded locally when required by the data-loading script.

## Model Architecture

The project uses a custom convolutional Siamese neural network.

The network:

1. Accepts grayscale face images.
2. Extracts facial features using convolutional layers.
3. Generates a 128-dimensional embedding.
4. L2-normalizes the embedding.
5. Uses Euclidean distance to compare face embeddings.

### Training

- Loss function: Triplet Loss
- Mining strategy: Online semi-hard negative mining
- Optimizer: Adam
- Learning rate: 0.0005
- Maximum epochs: 15
- Batch size: 32
- Embedding dimension: 128

The best trained checkpoint is saved as:

`saved_models/best_model.pth`

## Evaluation

The model was evaluated using 2,000 randomly generated image pairs from the independent test split: 1,000 genuine pairs and 1,000 impostor pairs.

| Metric | Result |
|---|---:|
| Accuracy | 73.20% |
| Precision | 75.78% |
| Recall | 68.20% |
| F1-score | 71.79% |
| ROC-AUC | 82.51% |
| False Acceptance Rate | 21.80% |
| False Rejection Rate | 31.80% |

The verification threshold was calibrated using validation data.

These results measure pair-based face verification. They do not represent a separately measured accuracy for gallery-based identification or unknown-person rejection.

Detailed results and plots are available in the `results/` directory.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/filzarehman/facial-recognition-project.git
cd facial-recognition-project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Prepare model files

Ensure these model files are present:

```text
saved_models/best_model.pth
saved_models/face_detection/yolov8n-face.pt
```

The LFW dataset loader downloads the dataset when needed.

## Running the Application

### 1. Start the FastAPI backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload
```

Backend address:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 2. Start the frontend

Open another terminal from the project root:

```bash
python -m http.server 5500 --directory frontend
```

Open the application:

`http://127.0.0.1:5500`

## Application Modules

### Image Recognition
Upload an image to detect and recognize a registered person.

### Live Webcam
Use the computer's camera for live face detection and recognition.

### Person Registration
Register a person's reference images in the local database.

### Face Verification
Compare two images and determine whether their face embeddings match according to the verification threshold.

### Registered Database
View registered identities and their reference-image counts.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| GET | `/database` | Registered identities |
| POST | `/embed` | Generate face embedding |
| POST | `/verify` | Compare two faces |
| POST | `/register` | Register one reference image |
| POST | `/register-batch` | Register multiple reference images |
| POST | `/recognize` | Recognize a face in an image |
| POST | `/recognize-frame` | Recognize faces in a webcam frame |
| PUT | `/people/{name}` | Replace a person's references |
| DELETE | `/people/{name}` | Remove a registered person |

## Limitations

- Recognition performance depends on image quality, lighting, pose, and face detection.
- The model was trained on LFW and may not generalize equally well to every real-world environment.
- Pair-verification metrics do not establish open-set identification performance.
- The system is an academic project and should not be used as the sole basis for consequential identity decisions.

## Academic Project

**Department:** Department of Computing, IST  
**Program:** BS Artificial Intelligence  
**Course:** Artificial Neural Networks and Deep Learning Lab  
**Semester:** Fall 2026

## License

This repository is intended for academic and educational use.