import os
import sys
import subprocess
import tempfile

import cv2
import librosa
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision import models, transforms
from facenet_pytorch import MTCNN


# ============================================================
# SETTINGS
# ============================================================

IMAGE_MODEL_PATH = "models/image_resnet18.pth"
VIDEO_MODEL_PATH = "models/video_cnn_lstm_v2.pth"
AUDIO_MODEL_PATH = "models/audio_mfcc_model.pth"

IMAGE_SIZE = 224
SEQUENCE_LENGTH = 10

SAMPLE_RATE = 16000
AUDIO_DURATION = 4

N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 256

# IMPORTANT:
# Video is judged independently from audio and image.
# This threshold is only for the application's decision rule.
VIDEO_FAKE_THRESHOLD = 0.40

# Strong audio evidence can make the overall VIDEO assessment
# suspicious, but audio does NOT overwrite the video result.
AUDIO_STRONG_THRESHOLD = 0.85


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# IMAGE MODEL
# 0 = Deepfake
# 1 = Real
# ============================================================

class ImageModel(nn.Module):

    def __init__(self):
        super().__init__()

        backbone = models.resnet18(weights=None)
        feature_size = backbone.fc.in_features

        backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.avgpool = backbone.avgpool
        self.fc = backbone.fc

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        return self.fc(x)


# ============================================================
# LOAD IMAGE MODEL
# ============================================================

print()
print("Loading image model...")

if not os.path.exists(IMAGE_MODEL_PATH):
    print("ERROR: Image model not found:")
    print(IMAGE_MODEL_PATH)
    sys.exit(1)

image_model = ImageModel().to(device)

image_checkpoint = torch.load(
    IMAGE_MODEL_PATH,
    map_location=device
)

if (
    isinstance(image_checkpoint, dict)
    and "state_dict" in image_checkpoint
):
    image_checkpoint = image_checkpoint["state_dict"]

clean_checkpoint = {}

for key, value in image_checkpoint.items():

    if key.startswith("module."):
        key = key[7:]

    clean_checkpoint[key] = value

image_model.load_state_dict(
    clean_checkpoint,
    strict=True
)

image_model.eval()

print("Image model loaded successfully.")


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
# IMAGE PREDICTION
# ============================================================

def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    face = mtcnn(image)

    if face is None:

        return {
            "real": 0.5,
            "fake": 0.5,
            "prediction": "NO FACE"
        }

    face = face.float() / 255.0

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    face = normalize(face)
    face = face.unsqueeze(0).to(device)

    with torch.no_grad():

        output = image_model(face)

        probability = F.softmax(
            output,
            dim=1
        )[0]

    fake = probability[0].item()
    real = probability[1].item()

    prediction = (
        "DEEPFAKE"
        if fake >= real
        else "REAL"
    )

    return {
        "real": real,
        "fake": fake,
        "prediction": prediction
    }


# ============================================================
# VIDEO MODEL
# 0 = Deepfake
# 1 = Real
# ============================================================

class CNNLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        feature_size = backbone.fc.in_features

        backbone.fc = nn.Identity()

        self.cnn = backbone

        for parameter in self.cnn.parameters():
            parameter.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=feature_size,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.5)

        self.classifier = nn.Linear(
            128,
            2
        )

    def forward(self, x):

        (
            batch_size,
            sequence_length,
            c,
            h,
            w
        ) = x.shape

        x = x.view(
            batch_size * sequence_length,
            c,
            h,
            w
        )

        with torch.no_grad():
            features = self.cnn(x)

        features = features.view(
            batch_size,
            sequence_length,
            -1
        )

        lstm_output, _ = self.lstm(features)

        final_feature = lstm_output[:, -1, :]

        final_feature = self.dropout(
            final_feature
        )

        return self.classifier(final_feature)


# ============================================================
# LOAD VIDEO MODEL
# ============================================================

print()
print("Loading video CNN + LSTM V2 model...")

if not os.path.exists(VIDEO_MODEL_PATH):

    print("ERROR: Video model not found:")
    print(VIDEO_MODEL_PATH)
    sys.exit(1)

video_model = CNNLSTM().to(device)

video_checkpoint = torch.load(
    VIDEO_MODEL_PATH,
    map_location=device
)

if (
    isinstance(video_checkpoint, dict)
    and "state_dict" in video_checkpoint
):
    video_checkpoint = video_checkpoint["state_dict"]

clean_video_checkpoint = {}

for key, value in video_checkpoint.items():

    if key.startswith("module."):
        key = key[7:]

    clean_video_checkpoint[key] = value

video_model.load_state_dict(
    clean_video_checkpoint,
    strict=True
)

video_model.eval()

print("Video model loaded successfully.")


# ============================================================
# VIDEO TRANSFORM
# ============================================================

video_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# VIDEO PREDICTION
# ============================================================

def predict_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        return {
            "real": 0.5,
            "fake": 0.5,
            "prediction": "VIDEO ERROR"
        }

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        cap.release()

        return {
            "real": 0.5,
            "fake": 0.5,
            "prediction": "NO FRAMES"
        }

    indices = np.linspace(
        0,
        total_frames - 1,
        SEQUENCE_LENGTH,
        dtype=int
    )

    frames = []

    for index in indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(index)
        )

        success, frame = cap.read()

        if not success:
            continue

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(frame_rgb)

        image = video_transform(image)

        frames.append(image)

    cap.release()

    if len(frames) < SEQUENCE_LENGTH:

        return {
            "real": 0.5,
            "fake": 0.5,
            "prediction": "NOT ENOUGH FRAMES"
        }

    frames = torch.stack(
        frames[:SEQUENCE_LENGTH]
    )

    frames = frames.unsqueeze(0).to(device)

    with torch.no_grad():

        output = video_model(frames)

        probability = F.softmax(
            output,
            dim=1
        )[0]

    fake = probability[0].item()
    real = probability[1].item()

    # Raw model decision
    raw_prediction = (
        "DEEPFAKE"
        if fake >= real
        else "REAL"
    )

    # Exhibition/application decision.
    # A visual fake probability of 40% or above is treated
    # as suspicious/deepfake instead of calling it REAL.
    decision = (
        "DEEPFAKE"
        if fake >= VIDEO_FAKE_THRESHOLD
        else "REAL"
    )

    confidence = (
        fake
        if decision == "DEEPFAKE"
        else real
    )

    return {
        "real": real,
        "fake": fake,
        "prediction": decision,
        "raw_prediction": raw_prediction,
        "confidence": confidence
    }


# ============================================================
# AUDIO MODEL
# 0 = Real
# 1 = Deepfake
# ============================================================

class AudioMFCCCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1, 16,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                16, 32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.5),

            nn.Linear(
                128,
                2
            )
        )

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


# ============================================================
# LOAD AUDIO MODEL
# ============================================================

print()
print("Loading audio MFCC model...")

if not os.path.exists(AUDIO_MODEL_PATH):

    print("ERROR: Audio model not found:")
    print(AUDIO_MODEL_PATH)
    sys.exit(1)

audio_model = AudioMFCCCNN().to(device)

audio_checkpoint = torch.load(
    AUDIO_MODEL_PATH,
    map_location=device
)

if (
    isinstance(audio_checkpoint, dict)
    and "state_dict" in audio_checkpoint
):
    audio_checkpoint = audio_checkpoint["state_dict"]

clean_audio_checkpoint = {}

for key, value in audio_checkpoint.items():

    if key.startswith("module."):
        key = key[7:]

    clean_audio_checkpoint[key] = value

audio_model.load_state_dict(
    clean_audio_checkpoint,
    strict=True
)

audio_model.eval()

print("Audio model loaded successfully.")


# ============================================================
# AUDIO EXTRACTION
# ============================================================

def extract_audio(video_path):

    output_path = os.path.join(
        tempfile.gettempdir(),
        "deepfake_fusion_audio.wav"
    )

    try:

        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        command = [
            ffmpeg,
            "-y",
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            output_path
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if result.returncode == 0:
            return output_path

    except Exception:
        pass

    try:

        command = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            output_path
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if result.returncode == 0:
            return output_path

    except Exception:
        pass

    return None


# ============================================================
# AUDIO PREDICTION
# ============================================================

def predict_audio(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    target_length = (
        SAMPLE_RATE * AUDIO_DURATION
    )

    if len(audio) < target_length:

        audio = np.pad(
            audio,
            (
                0,
                target_length - len(audio)
            )
        )

    else:

        audio = audio[:target_length]

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    mfcc = (
        mfcc - mfcc.mean()
    ) / (
        mfcc.std() + 1e-8
    )

    mfcc = torch.tensor(
        mfcc,
        dtype=torch.float32
    )

    mfcc = mfcc.unsqueeze(0)
    mfcc = mfcc.unsqueeze(0)
    mfcc = mfcc.to(device)

    with torch.no_grad():

        output = audio_model(mfcc)

        probability = F.softmax(
            output,
            dim=1
        )[0]

    real = probability[0].item()
    fake = probability[1].item()

    prediction = (
        "DEEPFAKE"
        if fake >= real
        else "REAL"
    )

    confidence = max(real, fake)

    return {
        "real": real,
        "fake": fake,
        "prediction": prediction,
        "confidence": confidence
    }


# ============================================================
# FUSION
#
# IMPORTANT CHANGE:
# Image is NOT part of VIDEO + AUDIO fusion.
# Image must be analyzed separately in the UI.
#
# Video result remains a VIDEO result.
# Audio result remains an AUDIO result.
# Final video assessment uses video first, with audio
# presented as supporting evidence.
# ============================================================

def fuse_results(
    video_result,
    audio_result,
    audio_available=True
):

    print()
    print("-" * 60)
    print("VIDEO + AUDIO DECISION")
    print("-" * 60)

    video_prediction = video_result["prediction"]

    print(
        "Video decision :",
        video_prediction
    )

    if audio_available:
        audio_prediction = audio_result["prediction"]

        print(
            "Audio decision :",
            audio_prediction
        )
    else:
        audio_prediction = "NO AUDIO"
        print(
            "Audio decision : NO AUDIO"
        )

    video_fake = video_result["fake"]
    video_confidence = video_result.get(
        "confidence",
        max(video_result["fake"], video_result["real"])
    )

    if not audio_available:

        final_prediction = video_prediction
        final_confidence = video_confidence

        interpretation = (
            "Final assessment is based on the visual video model "
            "because no usable audio was available."
        )

        return {
            "prediction": final_prediction,
            "confidence": final_confidence,
            "video_prediction": video_prediction,
            "audio_prediction": audio_prediction,
            "agreement": "VIDEO ONLY",
            "interpretation": interpretation
        }

    audio_fake = audio_result["fake"]
    audio_confidence = audio_result["confidence"]

    # --------------------------------------------------------
    # Do NOT allow audio to change a clearly REAL video.
    # Do NOT allow image to affect this decision.
    #
    # If visual video evidence is >= threshold, the video
    # itself is DEEPFAKE.
    # --------------------------------------------------------

    if video_prediction == "DEEPFAKE":

        final_prediction = "DEEPFAKE"

        # Use the stronger of visual and audio evidence,
        # without pretending it is model accuracy.
        final_confidence = max(
            video_confidence,
            audio_confidence
        )

        interpretation = (
            "The visual video model detected suspicious visual "
            "evidence. Audio is shown separately as supporting "
            "evidence."
        )

    elif (
        video_prediction == "REAL"
        and
        audio_prediction == "DEEPFAKE"
        and
        audio_fake >= AUDIO_STRONG_THRESHOLD
    ):

        # Important: this is NOT labelled as a visual deepfake.
        # The video stream is still REAL according to its model.
        final_prediction = "SUSPICIOUS"

        final_confidence = audio_confidence

        interpretation = (
            "The visual video model classified the video as REAL, "
            "while the audio model found strong synthetic-audio "
            "evidence. The streams disagree."
        )

    else:

        final_prediction = "REAL"

        final_confidence = video_confidence

        interpretation = (
            "The visual video model classified the video as REAL. "
            "Audio is reported separately."
        )

    if (
        video_prediction == "DEEPFAKE"
        and
        audio_prediction == "DEEPFAKE"
    ):
        agreement = "VIDEO + AUDIO AGREE"

    elif (
        video_prediction == "REAL"
        and
        audio_prediction == "REAL"
    ):
        agreement = "VIDEO + AUDIO AGREE"

    else:
        agreement = "VIDEO + AUDIO DISAGREE"

    return {
        "prediction": final_prediction,
        "confidence": final_confidence,
        "video_prediction": video_prediction,
        "audio_prediction": audio_prediction,
        "agreement": agreement,
        "interpretation": interpretation,
        "video_fake": video_fake,
        "audio_fake": audio_fake
    }


# ============================================================
# COMPLETE ANALYSIS
#
# NOTE:
# Image analysis is intentionally NOT performed here.
# Image upload/analysis is a separate feature.
# ============================================================

def analyze_video(video_path):

    print()
    print("=" * 60)
    print("DEEPFAKE VIDEO + AUDIO ANALYSIS")
    print("=" * 60)

    print()
    print("Video:", video_path)

    # ========================================================
    # VIDEO
    # ========================================================

    print()
    print("[1/2] Running video analysis...")

    video_result = predict_video(video_path)

    print(
        "Video:",
        video_result["prediction"],
        f"Fake={video_result['fake'] * 100:.2f}%"
    )

    print(
        "Video confidence:",
        f"{video_result['confidence'] * 100:.2f}%"
    )

    # ========================================================
    # AUDIO
    # ========================================================

    print()
    print("[2/2] Running audio analysis...")

    audio_path = extract_audio(video_path)

    if audio_path is None:

        print("Audio could not be extracted.")

        audio_result = {
            "real": 0.5,
            "fake": 0.5,
            "prediction": "NO AUDIO",
            "confidence": 0.5
        }

        audio_available = False

    else:

        audio_result = predict_audio(audio_path)

        print(
            "Audio:",
            audio_result["prediction"],
            f"Fake={audio_result['fake'] * 100:.2f}%"
        )

        print(
            "Audio confidence:",
            f"{audio_result['confidence'] * 100:.2f}%"
        )

        audio_available = True

    # ========================================================
    # FINAL
    # ========================================================

    result = fuse_results(
        video_result,
        audio_result,
        audio_available
    )

    print()
    print("=" * 60)
    print("FINAL VIDEO ASSESSMENT")
    print("=" * 60)

    print()
    print(
        "VIDEO RESULT:",
        video_result["prediction"]
    )

    print(
        "VIDEO CONFIDENCE:",
        f"{video_result['confidence'] * 100:.2f}%"
    )

    print()

    if audio_available:

        print(
            "AUDIO RESULT:",
            audio_result["prediction"]
        )

        print(
            "AUDIO CONFIDENCE:",
            f"{audio_result['confidence'] * 100:.2f}%"
        )

    else:

        print("AUDIO RESULT: NO AUDIO")

    print()

    print(
        "AGREEMENT:",
        result["agreement"]
    )

    print()

    print(
        "FINAL PREDICTION:",
        result["prediction"]
    )

    print(
        "CONFIDENCE:",
        f"{result['confidence'] * 100:.2f}%"
    )

    print()

    print(
        "INTERPRETATION:",
        result["interpretation"]
    )

    print("=" * 60)

    return result


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print()
        print("Usage:")
        print(
            'python fusion.py "videos\\test_video.mp4"'
        )
        print()
        sys.exit(0)

    video_path = sys.argv[1]

    if not os.path.exists(video_path):

        print()
        print("ERROR: Video not found:")
        print(video_path)
        sys.exit(1)

    analyze_video(video_path)
