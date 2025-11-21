import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

##############################################
# 1. LOAD FEATURE EXTRACTOR (MobileNetV2)
##############################################

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier = nn.Identity()   # bỏ classifier → output 1280 chiều
model.eval()

##############################################
# 2. PREPROCESSING
##############################################

preprocess = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

def extract_feature(img_path):
    img = Image.open(img_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        feat = model(tensor).squeeze().numpy()  # shape (1280,)
    return feat

##############################################
# 3. SCAN DATABASE AND GENERATE .NPY FILES
##############################################

db_path = "database"

for person in os.listdir(db_path):
    person_dir = os.path.join(db_path, person)
    if not os.path.isdir(person_dir):
        continue

    print(f"\nProcessing person: {person}")

    for file in os.listdir(person_dir):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):

            img_path = os.path.join(person_dir, file)
            print("  Extracting:", img_path)

            feat = extract_feature(img_path)

            out_path = img_path.rsplit(".", 1)[0] + ".npy"
            np.save(out_path, feat)

            print("    Saved feature:", out_path, "shape =", feat.shape)

print("\n🎉 Done! All features generated successfully.")
