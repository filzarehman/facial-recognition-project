import json
from pathlib import Path
import tempfile
import cv2
import numpy as np
import torch
import shutil

from ultralytics import YOLO
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.background import BackgroundTask
from fastapi.responses import FileResponse

from src.models.siamese_network import SiameseNetwork


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "saved_models" / "best_model.pth"

DATABASE_PATH = (
    PROJECT_ROOT / "saved_models" / "registered_faces.json"
)

FACE_DETECTOR_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "face_detection"
    / "yolov8n-face.pt"
)

DEVICE = torch.device("cpu")

EMBEDDING_SIZE = 128

IMAGE_WIDTH = 47
IMAGE_HEIGHT = 62

# Separate thresholds for image and video recognition.
IMAGE_THRESHOLD = 0.829249
VIDEO_THRESHOLD = 0.45

# Required gap between the best and second-best identity.
IDENTITY_MARGIN = 0.05

# Number of closest references used for each identity.
TOP_K_REFERENCES = 2

YOLO_CONFIDENCE = 0.25
YOLO_IMAGE_SIZE = 640

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_REGISTRATION_FILES = 20

# Video recognition configuration
MAX_VIDEO_SIZE = 100 * 1024 * 1024
MAX_VIDEO_DURATION = 300
DEFAULT_FRAME_SKIP = 3

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm"
}


# ============================================================
# 2. LOAD SIAMESE NETWORK
# ============================================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Siamese model not found: {MODEL_PATH}"
    )

model = SiameseNetwork(
    embedding_dim=EMBEDDING_SIZE
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if isinstance(checkpoint, dict):
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()


# ============================================================
# 3. LOAD YOLO FACE DETECTOR
# ============================================================

if not FACE_DETECTOR_PATH.is_file():
    raise FileNotFoundError(
        "YOLO face detector not found.\n"
        f"Expected location: {FACE_DETECTOR_PATH}"
    )

face_detector = YOLO(str(FACE_DETECTOR_PATH))


# ============================================================
# 4. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="LFW Facial Recognition API",
    description=(
        "Face detection using YOLOv8n-Face and facial "
        "embedding comparison using a custom PyTorch "
        "Siamese Network trained on LFW."
    ),
    version="6.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Total-Frames",
        "X-Processed-Frames",
        "X-Frame-Skip",
        "X-Original-FPS",
        "X-Recognition-Summary"
    ],
)


# ============================================================
# 5. EMBEDDING VALIDATION AND DISTANCE
# ============================================================

def normalize_embedding(embedding):

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    ).reshape(-1)

    if embedding.shape != (EMBEDDING_SIZE,):
        raise ValueError(
            f"Expected {EMBEDDING_SIZE}-dimensional embedding."
        )

    if not np.all(np.isfinite(embedding)):
        raise ValueError(
            "Embedding contains invalid values."
        )

    norm = float(np.linalg.norm(embedding))

    if norm <= 1e-12:
        raise ValueError(
            "Embedding has zero or invalid norm."
        )

    return embedding / norm


def euclidean_distance(embedding1, embedding2):

    embedding1 = normalize_embedding(embedding1)
    embedding2 = normalize_embedding(embedding2)

    return float(
        np.linalg.norm(embedding1 - embedding2)
    )


# ============================================================
# 6. REGISTRATION DATABASE
# ============================================================

def load_database():

    if not DATABASE_PATH.exists():
        return {}

    try:
        with open(
            DATABASE_PATH,
            "r",
            encoding="utf-8-sig"
        ) as file:
            raw_database = json.load(file)

        if not isinstance(raw_database, dict):
            raise ValueError(
                "Registration database must be a JSON object."
            )

    except (json.JSONDecodeError, OSError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read registration database: {error}"
        )

    database = {}

    for name, saved_data in raw_database.items():

        if not isinstance(name, str):
            continue

        try:
            array = np.asarray(
                saved_data,
                dtype=np.float32
            )

            if array.ndim == 1:
                embeddings = [array]

            elif array.ndim == 2:
                embeddings = list(array)

            else:
                continue

            valid_embeddings = []

            for embedding in embeddings:
                try:
                    normalized = normalize_embedding(embedding)

                    valid_embeddings.append(
                        normalized.tolist()
                    )

                except ValueError:
                    continue

            if valid_embeddings:
                database[name] = valid_embeddings

        except (TypeError, ValueError):
            continue

    return database


def save_database(database):

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = DATABASE_PATH.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            database,
            file,
            indent=4
        )

    temporary_path.replace(DATABASE_PATH)


def database_summary(database):

    return {
        "registered_people": len(database),

        "total_reference_images": sum(
            len(items)
            for items in database.values()
        ),

        "people": {
            name: len(items)
            for name, items in database.items()
        }
    }


# ============================================================
# 7. INPUT VALIDATION
# ============================================================

def validate_name(name):

    if not isinstance(name, str):
        raise HTTPException(
            status_code=400,
            detail="Name must be text."
        )

    name = name.strip()

    if not name or len(name) > 80:
        raise HTTPException(
            status_code=400,
            detail="Name must contain between 1 and 80 characters."
        )

    return name


def validate_files(files):

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Upload at least one image."
        )

    if len(files) > MAX_REGISTRATION_FILES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Upload a maximum of "
                f"{MAX_REGISTRATION_FILES} images at once."
            )
        )


async def read_upload_file(file):

    image_bytes = await file.read()

    if not image_bytes:
        raise ValueError("Uploaded file is empty.")

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise ValueError("Image exceeds the 10 MB limit.")

    return image_bytes


def decode_image(image_bytes):

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Invalid image file.")

    return image


# ============================================================
# 8. YOLO FACE DETECTION
# ============================================================

def detect_faces(image):

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Input image must be a three-channel BGR image."
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    predictions = face_detector.predict(
        source=image,
        conf=YOLO_CONFIDENCE,
        imgsz=YOLO_IMAGE_SIZE,
        device="cpu",
        verbose=False
    )

    if not predictions:
        return gray, []

    boxes = predictions[0].boxes

    if boxes is None or len(boxes) == 0:
        return gray, []

    detected_faces = boxes.xyxy.cpu().numpy()

    height, width = gray.shape

    detected_boxes = []

    for box in detected_faces:

        x1, y1, x2, y2 = map(
            int,
            box[:4]
        )

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(width, x2)
        y2 = min(height, y2)

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width > 0 and box_height > 0:
            detected_boxes.append(
                (x1, y1, box_width, box_height)
            )

    return gray, detected_boxes


# ============================================================
# 9. FACE PREPROCESSING
# ============================================================

def preprocess_face(face):
    """
    Convert a face crop into the model input format.

    Output:
        Shape: (62, 47)
        Type: float32
        Pixel range: [0.0, 1.0]
    """

    if face is None or face.size == 0:
        raise ValueError("Empty face crop.")

    if face.ndim == 3:
        face = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

    if face.ndim != 2:
        raise ValueError(
            "Face image must be grayscale."
        )

    face = cv2.resize(
        face,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    face = face.astype(np.float32) / 255.0

    return np.ascontiguousarray(face)


# ============================================================
# 10. EMBEDDING GENERATION
# ============================================================

def generate_face_embedding(face):

    processed_face = preprocess_face(face)

    tensor = torch.from_numpy(
        processed_face
    ).unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    with torch.inference_mode():
        embedding = model(tensor)

    embedding = (
        embedding
        .squeeze(0)
        .cpu()
        .numpy()
    )

    return normalize_embedding(embedding)


def generate_embedding(image_bytes):

    image = decode_image(image_bytes)

    gray, faces = detect_faces(image)

    if not faces:
        return None, False

    # Select the largest detected face.
    best_face = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    x, y, width, height = best_face

    face = gray[
        y:y + height,
        x:x + width
    ]

    if face.size == 0:
        return None, False

    embedding = generate_face_embedding(face)

    return embedding, True


async def generate_multiple_embeddings(image_files):

    embeddings = []
    errors = []

    for image_file in image_files:

        try:
            image_bytes = await read_upload_file(image_file)

            embedding, detected = generate_embedding(
                image_bytes
            )

            if detected:
                embeddings.append(
                    embedding.tolist()
                )
            else:
                errors.append(
                    f"{image_file.filename}: no face detected"
                )

        except Exception as error:
            errors.append(
                f"{image_file.filename}: {str(error)}"
            )

    return embeddings, errors


# ============================================================
# 11. IDENTITY MATCHING
# ============================================================

def find_best_match(
    embedding,
    database,
    threshold=IMAGE_THRESHOLD
):

    try:
        embedding = normalize_embedding(embedding)

    except ValueError as error:
        return {
            "name": "Unknown",
            "recognized": False,
            "distance": None,
            "second_best_distance": None,
            "margin": None,
            "reference_distances": [],
            "threshold": threshold,
            "reason": str(error)
        }

    identity_distances = {}
    identity_reference_distances = {}

    # Compare the query against every registered reference.
    for name, saved_embeddings in database.items():

        reference_distances = []

        for saved_embedding in saved_embeddings:

            try:
                distance = euclidean_distance(
                    embedding,
                    saved_embedding
                )

                reference_distances.append(distance)

            except (ValueError, TypeError):
                continue

        if len(reference_distances) < TOP_K_REFERENCES:
            continue

        reference_distances.sort()

        # Average the closest two references.
        selected_distances = reference_distances[
            :TOP_K_REFERENCES
        ]

        identity_distances[name] = float(
            np.mean(selected_distances)
        )

        identity_reference_distances[name] = [
            float(distance)
            for distance in selected_distances
        ]

    if not identity_distances:
        return {
            "name": "Unknown",
            "recognized": False,
            "distance": None,
            "second_best_distance": None,
            "margin": None,
            "reference_distances": [],
            "threshold": threshold,
            "reason": (
                "No identity has enough valid reference images."
            )
        }

    # Rank identities by distance.
    ranked = sorted(
        identity_distances.items(),
        key=lambda item: item[1]
    )

    best_name, best_distance = ranked[0]

    second_best_distance = (
        ranked[1][1]
        if len(ranked) > 1
        else None
    )

    margin = (
        second_best_distance - best_distance
        if second_best_distance is not None
        else None
    )

    # Recognition conditions.
    passes_distance = (
        best_distance <= threshold
    )

    passes_margin = (
        margin is not None
        and margin >= IDENTITY_MARGIN
    )

    recognized = (
        passes_distance
        and passes_margin
    )

    if not passes_distance:
        reason = (
            "Euclidean distance is above the threshold."
        )

    elif not passes_margin:
        reason = (
            "Insufficient separation between identities."
        )

    else:
        reason = "Match accepted."

    return {
        "name": best_name if recognized else "Unknown",
        "recognized": bool(recognized),

        "distance": float(best_distance),

        "second_best_distance": (
            float(second_best_distance)
            if second_best_distance is not None
            else None
        ),

        "margin": (
            float(margin)
            if margin is not None
            else None
        ),

        "reference_distances": (
            identity_reference_distances[best_name]
        ),

        "threshold": threshold,
        "identity_margin_threshold": IDENTITY_MARGIN,

        "reason": reason
    }


# ============================================================
# 12. RESPONSE FORMATTING
# ============================================================

def recognition_response(result):

    return {
        "recognized": result["recognized"],
        "name": result["name"],

        "distance": (
            round(result["distance"], 6)
            if result["distance"] is not None
            else None
        ),

        "second_best_distance": (
            round(result["second_best_distance"], 6)
            if result["second_best_distance"] is not None
            else None
        ),

        "margin": (
            round(result["margin"], 6)
            if result["margin"] is not None
            else None
        ),

        "reference_distances": [
            round(distance, 6)
            for distance in result.get(
                "reference_distances", []
            )
        ],

        "threshold": result.get(
            "threshold",
            IMAGE_THRESHOLD
        ),

        "identity_margin_threshold": IDENTITY_MARGIN,

        "metric": "Euclidean distance",
        "reason": result["reason"]
    }


# ============================================================
# 13. HOME AND HEALTH
# ============================================================

@app.get("/")
def home():

    return {
        "message": "LFW Facial Recognition API is running.",
        "version": "6.1"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "face_detector": "YOLOv8n-Face",
        "device": str(DEVICE),
        "embedding_size": EMBEDDING_SIZE,
        "matching_method": "Euclidean distance",
        "preprocessing": (
            "Grayscale resize to 62x47, "
            "float32, pixel range 0-1"
        ),
        "image_threshold": IMAGE_THRESHOLD,
        "video_threshold": VIDEO_THRESHOLD,
        "identity_margin": IDENTITY_MARGIN,
        "top_k_references": TOP_K_REFERENCES
    }


# ============================================================
# 14. DATABASE INFORMATION
# ============================================================

@app.get("/database")
def database_information():

    return database_summary(
        load_database()
    )


# ============================================================
# 15. CREATE FACE EMBEDDING
# ============================================================

@app.post("/embed")
async def create_embedding(file: UploadFile = File(...)):

    try:
        image_bytes = await read_upload_file(file)

        embedding, detected = generate_embedding(
            image_bytes
        )

        if not detected:
            raise HTTPException(
                status_code=400,
                detail="No face detected."
            )

        return {
            "embedding": embedding.tolist(),
            "embedding_size": len(embedding),
            "embedding_norm": float(
                np.linalg.norm(embedding)
            ),
            "face_detected": True
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# ============================================================
# 16. FACE VERIFICATION
# ============================================================

@app.post("/verify")
async def verify_faces(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...)
):

    try:
        image_bytes1 = await read_upload_file(image1)
        image_bytes2 = await read_upload_file(image2)

        embedding1, detected1 = generate_embedding(
            image_bytes1
        )

        embedding2, detected2 = generate_embedding(
            image_bytes2
        )

        if not detected1 or not detected2:
            raise HTTPException(
                status_code=400,
                detail=(
                    "A face was not detected in both images."
                )
            )

        distance = euclidean_distance(
            embedding1,
            embedding2
        )

        match = distance <= IMAGE_THRESHOLD

        return {
            "match": bool(match),

            "result": (
                "The embeddings are within the verification threshold."
                if match
                else "The embeddings exceed the verification threshold."
            ),

            "distance": round(distance, 6),
            "threshold": IMAGE_THRESHOLD,
            "metric": "Euclidean distance",
            "comparison": "distance <= threshold",

            "face1_detected": detected1,
            "face2_detected": detected2
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# ============================================================
# 17. REGISTER MULTIPLE REFERENCE IMAGES
# ============================================================

@app.post("/register-batch")
async def register_batch(
    name: str = Form(...),
    files: list[UploadFile] = File(...)
):

    name = validate_name(name)
    validate_files(files)

    embeddings, errors = await generate_multiple_embeddings(
        files
    )

    if not embeddings:
        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    "No valid face embeddings were generated."
                ),
                "errors": errors
            }
        )

    database = load_database()

    if name not in database:
        database[name] = []

    database[name].extend(embeddings)

    save_database(database)

    return {
        "message": "Registration images saved.",
        "name": name,
        "images_added": len(embeddings),
        "total_reference_images": len(database[name]),
        "failed_images": errors
    }


# ============================================================
# 18. REGISTER SINGLE IMAGE
# ============================================================

@app.post("/register")
async def register_person(
    name: str = Form(...),
    file: UploadFile = File(...)
):

    name = validate_name(name)

    try:
        image_bytes = await read_upload_file(file)

        embedding, detected = generate_embedding(
            image_bytes
        )

        if not detected:
            raise HTTPException(
                status_code=400,
                detail="No face detected in uploaded image."
            )

        database = load_database()

        if name not in database:
            database[name] = []

        database[name].append(
            embedding.tolist()
        )

        save_database(database)

        return {
            "message": "Reference image registered successfully.",
            "name": name,
            "total_reference_images": len(database[name])
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# ============================================================
# 19. ADD REFERENCE IMAGES
# ============================================================

@app.post("/people/{name}/references")
async def add_references(
    name: str,
    files: list[UploadFile] = File(...)
):

    name = validate_name(name)
    validate_files(files)

    database = load_database()

    if name not in database:
        raise HTTPException(
            status_code=404,
            detail="Person is not registered."
        )

    embeddings, errors = await generate_multiple_embeddings(
        files
    )

    if not embeddings:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "No valid images were processed.",
                "errors": errors
            }
        )

    database[name].extend(embeddings)

    save_database(database)

    return {
        "message": "Reference images added.",
        "name": name,
        "images_added": len(embeddings),
        "total_reference_images": len(database[name]),
        "failed_images": errors
    }


# ============================================================
# 20. REPLACE PERSON REFERENCES
# ============================================================

@app.put("/people/{name}")
async def replace_person_references(
    name: str,
    files: list[UploadFile] = File(...)
):

    name = validate_name(name)
    validate_files(files)

    database = load_database()

    if name not in database:
        raise HTTPException(
            status_code=404,
            detail="Person is not registered."
        )

    embeddings, errors = await generate_multiple_embeddings(
        files
    )

    if not embeddings:
        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    "No valid images were processed. "
                    "Existing references were kept."
                ),
                "errors": errors
            }
        )

    database[name] = embeddings

    save_database(database)

    return {
        "message": "All reference images replaced successfully.",
        "name": name,
        "images_added": len(embeddings),
        "total_reference_images": len(database[name]),
        "failed_images": errors
    }


# ============================================================
# 21. DELETE REGISTERED PERSON
# ============================================================

@app.delete("/people/{name}")
def delete_person(name: str):

    name = validate_name(name)

    database = load_database()

    if name not in database:
        raise HTTPException(
            status_code=404,
            detail="Person is not registered."
        )

    deleted_count = len(database[name])

    del database[name]

    save_database(database)

    return {
        "message": "Person deleted successfully.",
        "name": name,
        "deleted_reference_images": deleted_count
    }


# ============================================================
# 22. RECOGNIZE PERSON IN SINGLE IMAGE
# ============================================================

@app.post("/recognize")
async def recognize_person(file: UploadFile = File(...)):

    try:
        image_bytes = await read_upload_file(file)

        embedding, detected = generate_embedding(
            image_bytes
        )

        if not detected:
            return {
                "recognized": False,
                "name": "Unknown",
                "face_detected": False,
                "message": "No face detected."
            }

        database = load_database()

        if not database:
            return {
                "recognized": False,
                "name": "Unknown",
                "face_detected": True,
                "message": "No registered people found."
            }

        # Image recognition uses IMAGE_THRESHOLD.
        result = find_best_match(
            embedding,
            database,
            threshold=IMAGE_THRESHOLD
        )

        response = recognition_response(result)
        response["face_detected"] = True

        return response

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# ============================================================
# 23. RECOGNIZE MULTIPLE FACES IN A FRAME
# ============================================================

def recognize_faces_in_frame(image):

    gray, faces = detect_faces(image)

    database = load_database()

    results = []

    for x, y, width, height in faces:

        face = gray[
            y:y + height,
            x:x + width
        ]

        if face.size == 0:
            continue

        embedding = generate_face_embedding(face)

        if database:

            # Video and webcam recognition use VIDEO_THRESHOLD.
            result = find_best_match(
                embedding,
                database,
                threshold=VIDEO_THRESHOLD
            )

        else:
            result = {
                "name": "Unknown",
                "recognized": False,
                "distance": None,
                "second_best_distance": None,
                "margin": None,
                "reference_distances": [],
                "threshold": VIDEO_THRESHOLD,
                "reason": "No registered people."
            }

        face_result = recognition_response(result)

        face_result["box"] = [
            x,
            y,
            width,
            height
        ]

        results.append(face_result)

    return results


# ============================================================
# 24. LIVE WEBCAM FRAME
# ============================================================

@app.post("/recognize-frame")
async def recognize_frame(file: UploadFile = File(...)):

    try:
        image_bytes = await read_upload_file(file)

        image = decode_image(image_bytes)

        results = recognize_faces_in_frame(image)

        return {
            "faces_detected": len(results),
            "faces": results
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# ============================================================
# 25. VIDEO RECOGNITION
# ============================================================

@app.post("/recognize-video")
async def recognize_video(
    file: UploadFile = File(...),
    frame_skip: int = Form(DEFAULT_FRAME_SKIP)
):
    """
    Upload a video, recognize registered people,
    annotate detected faces, and return the processed MP4.

    Recognition statistics are returned through HTTP headers.
    """

    temporary_directory = None

    try:

        # 1. Validate frame skipping
        if frame_skip < 1 or frame_skip > 30:
            raise HTTPException(
                status_code=400,
                detail="Frame skip must be between 1 and 30."
            )

        # 2. Validate video extension
        extension = Path(
            file.filename or ""
        ).suffix.lower()

        if extension not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unsupported video format. "
                    "Use MP4, AVI, MOV, MKV or WEBM."
                )
            )

        # 3. Read and validate uploaded video
        video_bytes = await file.read(
            MAX_VIDEO_SIZE + 1
        )

        if not video_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty."
            )

        if len(video_bytes) > MAX_VIDEO_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Video exceeds the 100 MB limit."
            )

        # 4. Create temporary input and output files
        temporary_directory = tempfile.mkdtemp(
            prefix="face_recognition_video_"
        )

        input_path = (
            Path(temporary_directory)
            / f"input_video{extension}"
        )

        output_path = (
            Path(temporary_directory)
            / "recognized_video.mp4"
        )

        input_path.write_bytes(video_bytes)

        # 5. Open input video
        video_capture = cv2.VideoCapture(
            str(input_path)
        )

        if not video_capture.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Could not open the uploaded video."
            )

        fps = video_capture.get(
            cv2.CAP_PROP_FPS
        )

        width = int(
            video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total_frames = int(
            video_capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or width <= 0 or height <= 0:
            video_capture.release()

            raise HTTPException(
                status_code=400,
                detail="Invalid video properties."
            )

        duration = (
            total_frames / fps
            if total_frames > 0
            else 0
        )

        if duration > MAX_VIDEO_DURATION:
            video_capture.release()

            raise HTTPException(
                status_code=400,
                detail="Maximum video duration is 5 minutes."
            )

        # 6. Prepare output video
        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )

        video_writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height)
        )

        if not video_writer.isOpened():
            video_capture.release()

            raise HTTPException(
                status_code=500,
                detail="Could not create output video."
            )

        # 7. Initialize processing and statistics
        frame_index = 0
        processed_frames = 0

        cached_results = []

        recognized_people = {}
        unknown_detections = 0
        total_faces_detected = 0

        # 8. Process video frames
        try:

            while True:

                success, frame = video_capture.read()

                if not success:
                    break

                # Process every Nth frame.
                if frame_index % frame_skip == 0:

                    cached_results = (
                        recognize_faces_in_frame(frame)
                    )

                    processed_frames += 1

                    # Collect recognition statistics.
                    for face in cached_results:

                        total_faces_detected += 1

                        if face["recognized"]:

                            person_name = face["name"]

                            recognized_people[person_name] = (
                                recognized_people.get(
                                    person_name, 0
                                ) + 1
                            )

                        else:

                            unknown_detections += 1

                # Draw recognition results on the current frame.
                for face in cached_results:

                    x, y, box_width, box_height = (
                        face["box"]
                    )

                    name = face["name"]
                    distance = face["distance"]

                    if face["recognized"]:
                        box_color = (0, 200, 0)
                    else:
                        box_color = (0, 0, 255)

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + box_width, y + box_height),
                        box_color,
                        2
                    )

                    if distance is not None:

                        label = (
                            f"{name} | {distance:.3f}"
                        )

                    else:

                        label = name

                    label_y = max(
                        y - 10,
                        25
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        box_color,
                        2
                    )

                video_writer.write(frame)

                frame_index += 1

        finally:

            video_capture.release()
            video_writer.release()

        # 9. Validate output video
        if frame_index == 0 or not output_path.exists():
            raise HTTPException(
                status_code=400,
                detail="No video frames could be processed."
            )

        if output_path.stat().st_size == 0:
            raise HTTPException(
                status_code=500,
                detail="Output video is empty."
            )

        # 10. Prepare recognition summary
        recognition_summary = {
            "recognized_people": [
                {
                    "name": name,
                    "detections": count
                }
                for name, count in sorted(
                    recognized_people.items()
                )
            ],

            "unknown_detections": unknown_detections,

            "total_faces_detected": total_faces_detected,

            "processed_frames": processed_frames,

            "total_frames": frame_index,

            "frame_skip": frame_skip
        }

        summary_header = json.dumps(
            recognition_summary,
            ensure_ascii=True,
            separators=(",", ":")
        )

        # 11. Return annotated video and summary
        cleanup_task = BackgroundTask(
            shutil.rmtree,
            temporary_directory,
            ignore_errors=True
        )

        return FileResponse(
            path=str(output_path),
            media_type="video/mp4",
            filename="recognized_video.mp4",
            background=cleanup_task,
            headers={
                "X-Total-Frames": str(frame_index),
                "X-Processed-Frames": str(processed_frames),
                "X-Frame-Skip": str(frame_skip),
                "X-Original-FPS": str(round(fps, 2)),
                "X-Recognition-Summary": summary_header
            }
        )

    except HTTPException:

        if temporary_directory:
            shutil.rmtree(
                temporary_directory,
                ignore_errors=True
            )

        raise

    except Exception as error:

        if temporary_directory:
            shutil.rmtree(
                temporary_directory,
                ignore_errors=True
            )

        raise HTTPException(
            status_code=500,
            detail=f"Video recognition failed: {str(error)}"
        )


# ============================================================
# 26. IDENTITY DIAGNOSTICS
# ============================================================

@app.post("/diagnose/{name}")
async def diagnose_registered_identity(
    name: str,
    file: UploadFile = File(...)
):

    name = validate_name(name)

    try:
        image_bytes = await read_upload_file(file)

        query_embedding, detected = generate_embedding(
            image_bytes
        )

        if not detected:
            raise HTTPException(
                status_code=400,
                detail="No face detected in test image."
            )

        database = load_database()

        if name not in database:
            raise HTTPException(
                status_code=404,
                detail=f"{name} is not registered."
            )

        distances = []

        for index, reference in enumerate(database[name]):

            distance = euclidean_distance(
                query_embedding,
                reference
            )

            distances.append({
                "reference": index + 1,
                "distance": round(distance, 6)
            })

        distances.sort(
            key=lambda item: item["distance"]
        )

        return {
            "identity": name,
            "total_references": len(distances),
            "reference_distances": distances,
            "average_distance": round(
                float(np.mean([
                    item["distance"]
                    for item in distances
                ])),
                6
            )
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )