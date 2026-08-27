import os
import sys

import torch
import torch.nn.functional as F

from PIL import Image
from facenet_pytorch import MTCNN

from image_model import DeepfakeXception


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/image_model.pt"

IMAGE_SIZE = 224


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# ============================================================
# MTCNN
# ============================================================

mtcnn = MTCNN(
    image_size=IMAGE_SIZE,
    margin=20,
    keep_all=False,
    post_process=False,
    device=device
)


# ============================================================
# LOAD IMAGE MODEL
# ============================================================

print()
print("Loading image model...")


if not os.path.exists(MODEL_PATH):

    print()
    print(
        "ERROR: Image model weights not found:"
    )

    print(MODEL_PATH)

    sys.exit(1)


model = DeepfakeXception(
    num_classes=2
).to(device)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


# Handle common checkpoint formats

if (
    isinstance(checkpoint, dict)
    and "state_dict" in checkpoint
):

    checkpoint = checkpoint["state_dict"]


# Remove DataParallel prefix if present

clean_state = {}

for key, value in checkpoint.items():

    if key.startswith("module."):

        key = key[7:]

    clean_state[key] = value


model.load_state_dict(
    clean_state,
    strict=True
)

model.eval()


print(
    "Image model loaded successfully!"
)


# ============================================================
# IMAGE PREDICTION
# ============================================================

def predict_image(image_path):

    if not os.path.exists(image_path):

        raise FileNotFoundError(
            image_path
        )


    image = Image.open(
        image_path
    ).convert("RGB")


    # --------------------------------------------------------
    # FACE DETECTION
    # --------------------------------------------------------

    face = mtcnn(image)


    if face is None:

        print()
        print(
            "No face detected."
        )

        return {
            "prediction": "NO FACE",
            "confidence": 0.0,
            "deepfake_score": 0.0,
            "real_score": 0.0
        }


    # --------------------------------------------------------
    # MTCNN output
    # post_process=False gives [0,255]
    # Convert to [0,1]
    # --------------------------------------------------------

    if face.ndim == 3:

        face = face.float() / 255.0

        face = face.unsqueeze(0)


    face = face.to(device)


    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(face)

        probabilities = F.softmax(
            outputs,
            dim=1
        )[0]


    # IMPORTANT:
    # Our image_model.py uses:
    # index 0 = Deepfake
    # index 1 = Real

    deepfake_score = probabilities[0].item()

    real_score = probabilities[1].item()


    if deepfake_score >= real_score:

        prediction = "DEEPFAKE"

        confidence = deepfake_score

    else:

        prediction = "REAL"

        confidence = real_score


    return {
        "prediction": prediction,
        "confidence": confidence,
        "deepfake_score": deepfake_score,
        "real_score": real_score
    }


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print()
        print(
            "Usage:"
        )

        print(
            "python predict_image.py image.jpg"
        )

        sys.exit(0)


    image_path = sys.argv[1]


    print()
    print("=" * 60)
    print("IMAGE DEEPFAKE ANALYSIS")
    print("=" * 60)

    print(
        "Image:",
        image_path
    )


    result = predict_image(
        image_path
    )


    print()

    print(
        "Deepfake Score:",
        f"{result['deepfake_score'] * 100:.2f}%"
    )

    print(
        "Real Score:",
        f"{result['real_score'] * 100:.2f}%"
    )

    print()

    print(
        "FINAL IMAGE PREDICTION:",
        result["prediction"]
    )

    print(
        "CONFIDENCE:",
        f"{result['confidence'] * 100:.2f}%"
    )

    print("=" * 60)