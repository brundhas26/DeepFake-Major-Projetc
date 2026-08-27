import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms


# ============================================================
# SETTINGS
# ============================================================

VIDEO_PATH = r"C:\Users\brund\OneDrive\Desktop\Deepfake_Project\videos\test_video.mp4"

MODEL_PATH = "models/video_model.pth"

OUTPUT_DIR = "outputs"

NUM_FRAMES = 20


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading ResNet18...")

model = models.resnet18(weights=None)

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    2
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("Model loaded successfully!")


# ============================================================
# GRAD-CAM HOOK
# ============================================================

activations = None
gradients = None


def forward_hook(module, input, output):

    global activations

    activations = output


def backward_hook(module, grad_input, grad_output):

    global gradients

    gradients = grad_output[0]


# ResNet18 final convolutional layer
target_layer = model.layer4[-1]

target_layer.register_forward_hook(
    forward_hook
)

target_layer.register_full_backward_hook(
    backward_hook
)


# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    print("ERROR: Could not open video.")

    exit()


total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

print(
    "Total video frames:",
    total_frames
)


# ============================================================
# FACE DETECTOR
# ============================================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)


# ============================================================
# FIND MOST SUSPICIOUS FRAME
# ============================================================

frame_positions = np.linspace(
    0,
    total_frames - 1,
    NUM_FRAMES,
    dtype=int
)


best_score = -1

best_frame = None

best_face = None

best_frame_number = None


print()
print("Searching for most suspicious frame...")


for frame_number in frame_positions:

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        int(frame_number)
    )

    success, frame = cap.read()

    if not success:
        continue


    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )


    if len(faces) == 0:
        continue


    # Largest face
    x, y, w, h = max(
        faces,
        key=lambda box: box[2] * box[3]
    )


    face = frame[
        y:y+h,
        x:x+w
    ]


    face_rgb = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )


    image = Image.fromarray(
        face_rgb
    )


    input_tensor = transform(
        image
    ).unsqueeze(0).to(device)


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    model.zero_grad()

    output = model(
        input_tensor
    )


    probabilities = torch.softmax(
        output,
        dim=1
    )


    # Class 0 = deepfake
    deepfake_score = (
        probabilities[0][0]
    )


    score = deepfake_score.item()


    print(
        f"Frame {frame_number}: "
        f"Deepfake = {score * 100:.2f}%"
    )


    if score > best_score:

        best_score = score

        best_frame = frame.copy()

        best_face = (
            x,
            y,
            w,
            h
        )

        best_frame_number = frame_number


cap.release()


# ============================================================
# CHECK RESULT
# ============================================================

if best_frame is None:

    print()
    print("ERROR: No face was detected.")

    exit()


print()
print("=" * 60)

print(
    "Most suspicious frame:",
    best_frame_number
)

print(
    f"Deepfake score: "
    f"{best_score * 100:.2f}%"
)

print("=" * 60)


# ============================================================
# RUN GRAD-CAM ON BEST FRAME
# ============================================================

x, y, w, h = best_face


face = best_frame[
    y:y+h,
    x:x+w
]


face_rgb = cv2.cvtColor(
    face,
    cv2.COLOR_BGR2RGB
)


image = Image.fromarray(
    face_rgb
)


input_tensor = transform(
    image
).unsqueeze(0).to(device)


# Forward pass
model.zero_grad()

output = model(
    input_tensor
)


probabilities = torch.softmax(
    output,
    dim=1
)


deepfake_score = probabilities[
    0, 0
]


# Backward pass
deepfake_score.backward()


# ============================================================
# CALCULATE GRAD-CAM
# ============================================================

weights = gradients.mean(
    dim=(2, 3),
    keepdim=True
)


cam = (
    weights * activations
).sum(
    dim=1
)


cam = torch.relu(
    cam
)


cam = cam.squeeze().detach().cpu().numpy()


# Normalize
cam -= cam.min()

if cam.max() != 0:

    cam /= cam.max()


# Resize heatmap to face size
cam = cv2.resize(
    cam,
    (face.shape[1], face.shape[0])
)


# Convert to 0-255
heatmap = np.uint8(
    255 * cam
)


heatmap = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)


# Original face
original = cv2.cvtColor(
    face,
    cv2.COLOR_BGR2RGB
)


# Heatmap
heatmap_rgb = cv2.cvtColor(
    heatmap,
    cv2.COLOR_BGR2RGB
)


# Overlay
overlay = cv2.addWeighted(
    original,
    0.55,
    heatmap_rgb,
    0.45,
    0
)


# ============================================================
# SAVE RESULTS
# ============================================================

original_path = os.path.join(
    OUTPUT_DIR,
    "suspicious_face.jpg"
)


heatmap_path = os.path.join(
    OUTPUT_DIR,
    "gradcam_heatmap.jpg"
)


overlay_path = os.path.join(
    OUTPUT_DIR,
    "gradcam_overlay.jpg"
)


Image.fromarray(
    original
).save(
    original_path
)


Image.fromarray(
    heatmap_rgb
).save(
    heatmap_path
)


Image.fromarray(
    overlay
).save(
    overlay_path
)


# ============================================================
# DISPLAY
# ============================================================

plt.figure(
    figsize=(8, 8)
)

plt.imshow(
    overlay
)

plt.title(
    f"Grad-CAM | Deepfake Score: "
    f"{best_score * 100:.2f}%"
)

plt.axis("off")

plt.tight_layout()

plt.show()


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 60)

print("GRAD-CAM COMPLETED!")

print("=" * 60)

print(
    "Original face:",
    original_path
)

print(
    "Heatmap:",
    heatmap_path
)

print(
    "Overlay:",
    overlay_path
)