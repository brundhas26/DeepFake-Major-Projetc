import os
import librosa
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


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
EPOCHS = 10
LEARNING_RATE = 0.001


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


        # Load audio
        audio, sr = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            mono=True
        )


        # Make exactly 4 seconds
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


        # Mel spectrogram
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS
        )


        # Convert to dB
        mel = librosa.power_to_db(
            mel,
            ref=np.max
        )


        # Normalize
        mel = (
            mel - mel.mean()
        ) / (
            mel.std() + 1e-8
        )


        # Tensor
        mel = torch.tensor(
            mel,
            dtype=torch.float32
        ).unsqueeze(0)


        return mel, torch.tensor(
            label,
            dtype=torch.long
        )


# ============================================================
# CREATE DATASETS
# ============================================================

train_dataset = AudioDataset(
    os.path.join(
        DATASET_DIR,
        "train"
    )
)

val_dataset = AudioDataset(
    os.path.join(
        DATASET_DIR,
        "val"
    )
)

test_dataset = AudioDataset(
    os.path.join(
        DATASET_DIR,
        "test"
    )
)


print()
print("Dataset sizes:")

print(
    "Training:",
    len(train_dataset)
)

print(
    "Validation:",
    len(val_dataset)
)

print(
    "Test:",
    len(test_dataset)
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# CNN MODEL
# ============================================================

class AudioCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1,
                16,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(16),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                64,
                128,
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


model = AudioCNN().to(device)

print()
print("Audio CNN ready!")
print(model)


# ============================================================
# LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

best_val_accuracy = 0

os.makedirs(
    "models",
    exist_ok=True
)

MODEL_PATH = (
    "models/audio_model.pth"
)


for epoch in range(EPOCHS):

    print()
    print("=" * 60)

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    train_predictions = []
    train_labels = []

    train_loss_total = 0


    for inputs, labels in train_loader:

        inputs = inputs.to(device)

        labels = labels.to(device)


        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()


        train_loss_total += (
            loss.item()
            * inputs.size(0)
        )


        predictions = (
            outputs.argmax(dim=1)
        )


        train_predictions.extend(
            predictions.cpu().numpy()
        )

        train_labels.extend(
            labels.cpu().numpy()
        )


    train_loss = (
        train_loss_total
        / len(train_dataset)
    )


    train_accuracy = accuracy_score(
        train_labels,
        train_predictions
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_predictions = []
    val_labels = []

    val_loss_total = 0


    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)

            labels = labels.to(device)


            outputs = model(inputs)

            loss = criterion(
                outputs,
                labels
            )


            val_loss_total += (
                loss.item()
                * inputs.size(0)
            )


            predictions = (
                outputs.argmax(dim=1)
            )


            val_predictions.extend(
                predictions.cpu().numpy()
            )

            val_labels.extend(
                labels.cpu().numpy()
            )


    val_loss = (
        val_loss_total
        / len(val_dataset)
    )


    val_accuracy = accuracy_score(
        val_labels,
        val_predictions
    )


    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Validation Loss: "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy * 100:.2f}%"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("✓ Best audio model saved!")


# ============================================================
# COMPLETED
# ============================================================

print()
print("=" * 60)

print("AUDIO TRAINING COMPLETED!")

print("=" * 60)

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    "Model saved to:",
    MODEL_PATH
)