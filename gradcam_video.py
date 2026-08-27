import os
import cv2
import torch
import torch.nn as nn
import numpy as np

from PIL import Image
from torchvision import models, transforms


# ============================================================
# SETTINGS
# ============================================================

VIDEO_PATH = r"C:\Users\brund\OneDrive\Desktop\Deepfake_Project\videos\test_video.mp4"
MODEL_PATH = "models/video_model.pth"

OUTPUT_DIR = "outputs"

NUM_FRAMES = 30


# ============================================================
# OUTPUT FOLDER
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
# GRAD-CAM VARIABLES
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
# FACE DETECTOR
# ============================================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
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

fps = cap.get(
    cv2.CAP_PROP_FPS
)


print()
print("Video information:")
print("Total frames:", total_frames)
print("FPS:", fps)


# ============================================================
# SAMPLE FRAMES
# ============================================================

frame_positions = np.linspace(
    0,
    total_frames - 1,
    NUM_FRAMES,
    dtype=int
)


# ============================================================
# FIND MOST SUSPICIOUS FRAME
# ============================================================

best_score = -1

best_frame = None
best_face = None
best_frame_number = None


print()
print("=" * 60)
print("FINDING MOST SUSPICIOUS FRAME")
print("=" * 60)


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
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(40, 40)
    )


    if len(faces) == 0:

        print(
            f"Frame {frame_number}: NO FACE"
        )

        continue


    # Select largest face
    x, y, w, h = max(
        faces,
        key=lambda box: box[2] * box[3]
    )


    face = frame[
        y:y+h,
        x:x+w
    ]


    if face.size == 0:
        continue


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


    # Prediction
    with torch.no_grad():

        output = model(
            input_tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )


    # Class 0 = deepfake
    deepfake_score = (
        probabilities[0, 0].item()
    )


    print(
        f"Frame {frame_number}: "
        f"Deepfake = "
        f"{deepfake_score * 100:.2f}%"
    )


    # Save highest-scoring frame
    if deepfake_score > best_score:

        best_score = deepfake_score

        best_frame = frame.copy()

        best_face = (
            x,
            y,
            w,
            h
        )

        best_frame_number = int(
            frame_number
        )


cap.release()


# ============================================================
# CHECK
# ============================================================

if best_frame is None:

    print()
    print("ERROR: No face detected.")

    exit()


print()
print("=" * 60)

print(
    "MOST SUSPICIOUS FRAME:",
    best_frame_number
)

print(
    f"HIGHEST DEEPFAKE SCORE: "
    f"{best_score * 100:.2f}%"
)

print("=" * 60)


# ============================================================
# EXTRACT BEST FACE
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


# ============================================================
# GRAD-CAM
# ============================================================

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


# Backpropagate deepfake score
deepfake_score.backward()


# ============================================================
# CREATE CAM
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

if cam.max() > 0:

    cam /= cam.max()


# Resize
cam = cv2.resize(
    cam,
    (face.shape[1], face.shape[0])
)


# ============================================================
# HEATMAP
# ============================================================

heatmap = np.uint8(
    255 * cam
)

heatmap = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)


heatmap_rgb = cv2.cvtColor(
    heatmap,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# ORIGINAL
# ============================================================

original = cv2.cvtColor(
    face,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# OVERLAY
# ============================================================

overlay = cv2.addWeighted(
    original,
    0.55,
    heatmap_rgb,
    0.45,
    0
)


# ============================================================
# SAVE FILES
# ============================================================

original_path = os.path.join(
    OUTPUT_DIR,
    "best_suspicious_face.jpg"
)

heatmap_path = os.path.join(
    OUTPUT_DIR,
    "best_gradcam_heatmap.jpg"
)

overlay_path = os.path.join(
    OUTPUT_DIR,
    "best_gradcam_overlay.jpg"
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
# FINAL OUTPUT
# ============================================================

print()
print("=" * 60)

print("GRAD-CAM COMPLETED!")

print("=" * 60)

print(
    "Selected video frame:",
    best_frame_number
)

print(
    f"Deepfake score: "
    f"{best_score * 100:.2f}%"
)

print()

print(
    "Original:",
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

print("=" * 60)