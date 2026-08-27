import os
import librosa
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = "audio_dataset"

SAMPLE_RATE = 16000
DURATION = 4

N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256

BATCH_SIZE = 16

MODEL_PATH = "models/audio_model.pth"


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# DATASET
# ============================================================

class AudioDataset(Dataset):

    def __init__(self, folder):

        self.files = []
        self.labels = []

        real_folder = os.path.join(
            folder,
            "real"
        )

        fake_folder = os.path.join(
            folder,
            "deepfake"
        )

        # Real = 0
        for file in os.listdir(real_folder):

            if file.lower().endswith(".wav"):

                self.files.append(
                    os.path.join(
                        real_folder,
                        file
                    )
                )

                self.labels.append(0)

        # Deepfake = 1
        for file in os.listdir(fake_folder):

            if file.lower().endswith(".wav"):

                self.files.append(
                    os.path.join(
                        fake_folder,
                        file
                    )
                )

                self.labels.append(1)


    def __len__(self):
        return len(self.files)


    def __getitem__(self, index):

        audio_path = self.files[index]

        label = self.labels[index]

        audio, sr = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            mono=True
        )

        target_length = (
            SAMPLE_RATE * DURATION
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

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS
        )

        mel = librosa.power_to_db(
            mel,
            ref=np.max
        )

        mel = (
            mel - mel.mean()
        ) / (
            mel.std() + 1e-8
        )

        mel = torch.tensor(
            mel,
            dtype=torch.float32
        ).unsqueeze(0)

        return mel, torch.tensor(
            label,
            dtype=torch.long
        )


# ============================================================
# CNN MODEL
# ============================================================

class AudioCNN(nn.Module):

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

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.4),

            nn.Linear(
                128,
                2
            )
        )


    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ============================================================
# LOAD TEST DATA
# ============================================================

test_dataset = AudioDataset(
    os.path.join(
        DATASET_DIR,
        "test"
    )
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(
    "Test audio files:",
    len(test_dataset)
)


# ============================================================
# LOAD MODEL
# ============================================================

model = AudioCNN().to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print("Audio model loaded successfully!")


# ============================================================
# EVALUATION
# ============================================================

all_predictions = []
all_labels = []

all_deepfake_scores = []


with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = outputs.argmax(
            dim=1
        )

        # Class 1 = deepfake
        deepfake_scores = probabilities[
            :, 1
        ]

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

        all_deepfake_scores.extend(
            deepfake_scores.cpu().numpy()
        )


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

cm = confusion_matrix(
    all_labels,
    all_predictions
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 60)

print("AUDIO MODEL TEST RESULTS")

print("=" * 60)

print(
    f"Accuracy : {accuracy * 100:.2f}%"
)

print(
    f"Precision: {precision * 100:.2f}%"
)

print(
    f"Recall   : {recall * 100:.2f}%"
)

print(
    f"F1 Score : {f1 * 100:.2f}%"
)

print()
print("Confusion Matrix:")

print(cm)

print()
print("Classification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=[
            "real",
            "deepfake"
        ],
        zero_division=0
    )
)

print("=" * 60)