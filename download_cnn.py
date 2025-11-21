import torch
import torch.nn as nn
from torchvision import models

# Load pretrained MobileNetV2
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

# Remove classifier for feature extraction
model.classifier = nn.Identity()

# Save only weights
torch.save(model.state_dict(), "mobilenetv2_face_feature.pth")
print("Saved state_dict to mobilenetv2_face_feature.pth")
