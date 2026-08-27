import os
import re
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


DATA_DIR = "training_data"

MODEL_PATH = "models/video_cnn_lstm_v2.pth"

SEQUENCE_LENGTH = 10

IMAGE_SIZE = 224

BATCH_SIZE = 2


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


def get_frame_number(filename):

    match = re.search(
        r"_frame_(\d+)",
        filename
    )

    if match:
        return int(match.group(1))

    return -1


def get_source(filename):

    return re.split(
        r"_frame_",
        filename
    )[0]


def build_sequences(split):

    split_dir = os.path.join(
        DATA_DIR,
        split
    )

    sequences = []

    classes = {
        "deepfake": 0,
        "real": 1
    }

    for class_name, label in classes.items():

        class_dir = os.path.join(
            split_dir,
            class_name
        )

        files = [
            f
            for f in os.listdir(class_dir)
            if f.lower().endswith(".jpg")
        ]

        grouped = {}

        for filename in files:

            source = get_source(
                filename
            )

            grouped.setdefault(
                source,
                []
            ).append(filename)

        for source, source_files in grouped.items():

            source_files.sort(
                key=get_frame_number
            )

            for start in range(
                0,
                len(source_files)
                - SEQUENCE_LENGTH
                + 1,
                SEQUENCE_LENGTH
            ):

                sequence = source_files[
                    start:
                    start + SEQUENCE_LENGTH
                ]

                if len(sequence) == SEQUENCE_LENGTH:

                    sequences.append({
                        "files": [
                            os.path.join(
                                class_dir,
                                f
                            )
                            for f in sequence
                        ],

                        "label": label
                    })

    return sequences


class VideoSequenceDataset(
    Dataset
):

    def __init__(
        self,
        sequences
    ):

        self.sequences = sequences


    def __len__(self):

        return len(
            self.sequences
        )


    def __getitem__(
        self,
        index
    ):

        item = self.sequences[
            index
        ]

        frames = []

        for path in item["files"]:

            image = Image.open(
                path
            ).convert("RGB")

            image = transform(
                image
            )

            frames.append(
                image
            )

        frames = torch.stack(
            frames
        )

        label = torch.tensor(
            item["label"],
            dtype=torch.long
        )

        return frames, label


class CNNLSTM(nn.Module):

    def __init__(self):

        super().__init__()


        backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )


        feature_size = (
            backbone.fc.in_features
        )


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


        self.dropout = nn.Dropout(
            0.5
        )


        self.classifier = nn.Linear(
            128,
            2
        )


    def forward(self, x):

        batch_size, sequence_length, c, h, w = x.shape


        x = x.view(
            batch_size * sequence_length,
            c,
            h,
            w
        )


        with torch.no_grad():

            features = self.cnn(
                x
            )


        features = features.view(
            batch_size,
            sequence_length,
            -1
        )


        lstm_output, _ = self.lstm(
            features
        )


        final_feature = (
            lstm_output[:, -1, :]
        )


        final_feature = self.dropout(
            final_feature
        )


        output = self.classifier(
            final_feature
        )


        return output


print()

print(
    "Building test sequences..."
)


test_sequences = build_sequences(
    "test"
)


print(
    "Test sequences:",
    len(test_sequences)
)


test_dataset = VideoSequenceDataset(
    test_sequences
)


test_loader = DataLoader(
    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)


print()

print(
    "Loading CNN + LSTM V2 model..."
)


model = CNNLSTM().to(
    device
)


model.load_state_dict(

    torch.load(
        MODEL_PATH,
        map_location=device
    )
)


model.eval()


print(
    "Model loaded successfully."
)


all_predictions = []

all_labels = []


print()

print(
    "Evaluating test set..."
)


with torch.no_grad():

    for frames, labels in test_loader:

        frames = frames.to(
            device
        )


        outputs = model(
            frames
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        all_predictions.extend(
            predictions.cpu().numpy()
        )


        all_labels.extend(
            labels.numpy()
        )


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


print()

print(
    "=" * 60
)

print(
    "CNN + LSTM V2 TEST RESULTS"
)

print(
    "=" * 60
)


print(
    f"Accuracy : "
    f"{accuracy * 100:.2f}%"
)


print(
    f"Precision: "
    f"{precision * 100:.2f}%"
)


print(
    f"Recall   : "
    f"{recall * 100:.2f}%"
)


print(
    f"F1 Score : "
    f"{f1 * 100:.2f}%"
)


print()

print(
    "Confusion Matrix:"
)

print(cm)


print()

print(
    "Classification Report:"
)


print(
    classification_report(

        all_labels,

        all_predictions,

        target_names=[
            "deepfake",
            "real"
        ],

        zero_division=0
    )
)


print(
    "=" * 60
)