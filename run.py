import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import numpy as np

##############################################
# 1. LOAD MODELS
##############################################

# Load YOLOv8 face detection model
face_detector = YOLO('yolov8m-face.pt')  # path to pretrained face model

# Load CNN feature extractor (MobileNetV2)
# Try to load from state_dict if available, otherwise attempt to load full object
cnn_model = None
try:
    # Prefer loading state_dict (safer)
    cnn_model = models.mobilenet_v2(weights=None)
    cnn_model.classifier = nn.Identity()
    state_path = "mobilenetv2_face_feature.pth"
    if os.path.exists(state_path):
        cnn_model.load_state_dict(torch.load(state_path, map_location="cpu"))
        print("Loaded MobileNetV2 state_dict from", state_path)
    else:
        # fallback: try to load a full-model file
        full_path = "mobilenetv2_face_feature.pt"
        if os.path.exists(full_path):
            cnn_model = torch.load(full_path, map_location="cpu")
            print("Loaded full MobileNetV2 model from", full_path)
        else:
            # final fallback: load torchvision pretrained weights
            cnn_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
            cnn_model.classifier = nn.Identity()
            print("Loaded torchvision pretrained MobileNetV2 as fallback")
except Exception as e:
    raise RuntimeError("Failed to load MobileNetV2 model: ") from e

cnn_model.eval()

# Preprocessing transform for CNN
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

##############################################
# 2. FACE DETECTION + CROPPING
##############################################

def detect_and_crop_face(image_path):
    """
    Detect faces and return the largest face crop and its bbox (x1,y1,x2,y2).
    Returns (PIL.Image face_img, (x1,y1,x2,y2)) or (None, None) if no face.
    """
    image = Image.open(image_path).convert("RGB")
    results = face_detector(image)

    # results[0].boxes.xyxy is a tensor of shape (N,4)
    boxes_tensor = results[0].boxes.xyxy if len(results) > 0 and results[0].boxes is not None else None
    if boxes_tensor is None or len(boxes_tensor) == 0:
        print("No face detected.")
        return None, None

    boxes = boxes_tensor.cpu().numpy()

    # compute areas and keep largest
    areas = []
    for b in boxes:
        x1, y1, x2, y2 = b.astype(int)
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        areas.append(w * h)

    max_idx = int(np.argmax(areas))
    x1, y1, x2, y2 = boxes[max_idx].astype(int)

    # clip coordinates to image bounds
    w_img, h_img = image.size
    x1 = max(0, min(x1, w_img - 1))
    x2 = max(0, min(x2, w_img))
    y1 = max(0, min(y1, h_img - 1))
    y2 = max(0, min(y2, h_img))

    face = image.crop((x1, y1, x2, y2))
    return face, (x1, y1, x2, y2)

##############################################
# 3. EXTRACT FEATURE VECTOR
##############################################

def extract_feature_vector(face_img):
    tensor_img = preprocess(face_img).unsqueeze(0)
    with torch.no_grad():
        feat = cnn_model(tensor_img)
    # Convert to numpy vector
    return feat.squeeze().cpu().numpy()

##############################################
# 4. LOAD DATABASE FEATURE VECTORS
##############################################

def load_database(db_path="database"):
    database = {}
    for person in os.listdir(db_path):
        person_dir = os.path.join(db_path, person)
        if not os.path.isdir(person_dir):
            continue

        feats = []
        for file in os.listdir(person_dir):
            if file.endswith(".npy"):
                vec = np.load(os.path.join(person_dir, file))
                feats.append(vec)

        if len(feats) > 0:
            database[person] = np.stack(feats)

    return database

##############################################
# 5. SEMANTIC SIMILARITY (COSINE)
##############################################

def cosine_similarity(v1, v2):
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0:
        return 0.0
    return float(np.dot(v1, v2) / denom)

##############################################
# 6. MATCHING AGAINST DATABASE
##############################################

def identify_feature(feature_vec, database):
    best_person = None
    best_score = -1.0

    for person, feats in database.items():
        for vec in feats:
            if feature_vec.shape != vec.shape:
                # skip mismatched shapes
                continue
            sim = cosine_similarity(feature_vec, vec)
            if sim > best_score:
                best_score = sim
                best_person = person

    return best_person, best_score

##############################################
# 7. SAVE PREDICTION RESULT + ANNOTATED IMAGE
##############################################

def save_prediction(image_path, person, score, bbox, out_dir="predictions"):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(image_path).rsplit('.', 1)[0]

    # Save text result
    out_txt = os.path.join(out_dir, base + "_result.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"Image: {image_path}\n")
        f.write(f"Predicted person: {person}\n")
        f.write(f"Similarity score: {score:.4f}\n")

    # Save annotated image
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = bbox
    draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
    text = f"{person} (cosine= {score:.2f})"

    # Try to load a truetype font; fallback to default
    try:
        font = ImageFont.truetype("arial.ttf", size=18)
    except Exception:
        font = None

    text_xy = (x1, max(0, y1 - 22))
    draw.text(text_xy, text, fill="red", font=font)

    out_img = os.path.join(out_dir, base + "_annotated.jpg")
    img.save(out_img)

    print("Saved result to:", out_txt)
    print("Saved annotated image to:", out_img)

##############################################
# 8. MAIN PIPELINE
##############################################

def run_pipeline(image_path, db_path="database"):
    face, bbox = detect_and_crop_face(image_path)
    if face is None:
        return None

    feat_vec = extract_feature_vector(face)
    print("Feature vector shape:", feat_vec.shape)

    database = load_database(db_path)
    if len(database) == 0:
        print("Database is empty or no .npy files found.")
        return None

    person, score = identify_feature(feat_vec, database)

    print(f"Best match: {person}, similarity={score:.4f}")

    # Save result (text + annotated image)
    save_prediction(image_path, person, score, bbox)

    return person, score

# Example usage:
run_pipeline("input.jpg", db_path="database")
