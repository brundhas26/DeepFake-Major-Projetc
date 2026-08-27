import os
import re
import copy
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms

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

DATA_DIR = "training_data"

MODEL_DIR = "models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "video_cnn_lstm_v4.pth"
)

SEQUENCE_LENGTH = 10

IMAGE_SIZE = 224

BATCH_SIZE = 2

EPOCHS = 15

LEARNING_RATE = 1e-5

WEIGHT_DECAY = 1e-3

PATIENCE = 4

HIDDEN_SIZE = 128


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using device:",
    device
)


# ============================================================
# TRANSFORM
# ============================================================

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


# ============================================================
# FRAME HELPERS
# ============================================================

def get_frame_number(
    filename
):

    match = re.search(
        r"_frame_(\d+)",
        filename
    )

    if match:

        return int(
            match.group(1)
        )

    return -1


def get_source(
    filename
):

    return re.split(
        r"_frame_",
        filename
    )[0]


# ============================================================
# BUILD SEQUENCES
# ============================================================

def build_sequences(
    split
):

    split_dir = os.path.join(
        DATA_DIR,
        split
    )

    sequences = []

    classes = {
        "deepfake": 0,
        "real": 1
    }

    print()
    print(
        f"Building {split} sequences..."
    )


    for class_name, label in classes.items():

        class_dir = os.path.join(
            split_dir,
            class_name
        )


        files = [

            f

            for f in os.listdir(
                class_dir
            )

            if f.lower().endswith(
                ".jpg"
            )
        ]


        grouped = {}


        for filename in files:

            source = get_source(
                filename
            )


            grouped.setdefault(
                source,
                []
            ).append(
                filename
            )


        for source, source_files in grouped.items():

            source_files.sort(
                key=get_frame_number
            )


            # ------------------------------------------------
            # NON-OVERLAPPING SEQUENCES
            #
            # This reduces memorization of almost-identical
            # sequences.
            # ------------------------------------------------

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


                if len(sequence) != SEQUENCE_LENGTH:

                    continue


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


# ============================================================
# DATASET
# ============================================================

class VideoSequenceDataset(
    Dataset
):

    def __init__(
        self,
        sequences
    ):

        self.sequences = sequences


    def __len__(
        self
    ):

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
            ).convert(
                "RGB"
            )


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


        return (
            frames,
            label
        )


# ============================================================
# BUILD DATA
# ============================================================

print()
print(
    "=" * 60
)

print(
    "VIDEO V4 DATASET"
)

print(
    "=" * 60
)


train_sequences = build_sequences(
    "train"
)

val_sequences = build_sequences(
    "val"
)


print()
print(
    "Training sequences:",
    len(train_sequences)
)

print(
    "Validation sequences:",
    len(val_sequences)
)


# ============================================================
# DISTRIBUTION
# ============================================================

def show_distribution(
    sequences,
    name
):

    deepfake = sum(
        item["label"] == 0
        for item in sequences
    )

    real = sum(
        item["label"] == 1
        for item in sequences
    )


    print()
    print(
        name
    )

    print(
        "Deepfake:",
        deepfake
    )

    print(
        "Real:",
        real
    )


show_distribution(
    train_sequences,
    "Training distribution:"
)


show_distribution(
    val_sequences,
    "Validation distribution:"
)


# ============================================================
# DATASETS
# ============================================================

train_dataset = VideoSequenceDataset(
    train_sequences
)

val_dataset = VideoSequenceDataset(
    val_sequences
)


# ============================================================
# BALANCED SAMPLER
# ============================================================

train_labels = [

    item["label"]

    for item in train_sequences
]


class_counts = np.bincount(
    train_labels,
    minlength=2
)


sample_weights = [

    1.0 /
    class_counts[label]

    for label in train_labels
]


sampler = WeightedRandomSampler(

    weights=torch.tensor(
        sample_weights,
        dtype=torch.double
    ),

    num_samples=len(
        train_sequences
    ),

    replacement=True
)


train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    sampler=sampler,

    num_workers=0
)


val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)


# ============================================================
# MODEL
# ============================================================

class CNNLSTM_V4(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()


        # ----------------------------------------------------
        # RESNET18
        # ----------------------------------------------------

        backbone = models.resnet18(

            weights=models.ResNet18_Weights.DEFAULT
        )


        feature_size = (
            backbone.fc.in_features
        )


        backbone.fc = nn.Identity()


        self.cnn = backbone


        # ----------------------------------------------------
        # FREEZE CNN
        # ----------------------------------------------------

        for parameter in self.cnn.parameters():

            parameter.requires_grad = False


        # ----------------------------------------------------
        # LSTM
        # ----------------------------------------------------

        self.lstm = nn.LSTM(

            input_size=feature_size,

            hidden_size=HIDDEN_SIZE,

            num_layers=1,

            batch_first=True,

            bidirectional=True
        )


        # ----------------------------------------------------
        # ATTENTION
        # ----------------------------------------------------

        self.attention = nn.Sequential(

            nn.Linear(
                HIDDEN_SIZE * 2,
                64
            ),

            nn.Tanh(),

            nn.Linear(
                64,
                1
            )
        )


        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                HIDDEN_SIZE * 2,
                64
            ),

            nn.ReLU(),

            nn.Dropout(
                0.5
            ),

            nn.Linear(
                64,
                2
            )
        )


    def forward(
        self,
        x
    ):

        batch_size, sequence_length, c, h, w = x.shape


        x = x.view(

            batch_size
            *
            sequence_length,

            c,
            h,
            w
        )


        # ----------------------------------------------------
        # CNN FEATURE EXTRACTION
        # ----------------------------------------------------

        with torch.no_grad():

            features = self.cnn(
                x
            )


        features = features.view(

            batch_size,

            sequence_length,

            -1
        )


        # ----------------------------------------------------
        # LSTM
        # ----------------------------------------------------

        lstm_output, _ = self.lstm(
            features
        )


        # ----------------------------------------------------
        # ATTENTION
        # ----------------------------------------------------

        attention_scores = self.attention(
            lstm_output
        )


        attention_weights = torch.softmax(

            attention_scores,

            dim=1
        )


        context = torch.sum(

            attention_weights
            *
            lstm_output,

            dim=1
        )


        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        output = self.classifier(
            context
        )


        return output


# ============================================================
# CREATE MODEL
# ============================================================

print()
print(
    "Creating CNN + BiLSTM + Attention V4..."
)


model = CNNLSTM_V4().to(
    device
)


print(
    "Video V4 ready."
)


trainable_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()

    if parameter.requires_grad
)


print(
    "Trainable parameters:",
    trainable_parameters
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

class_weights = torch.tensor(

    [
        1.0,
        class_counts[0]
        /
        class_counts[1]
    ],

    dtype=torch.float32

).to(device)


print()
print(
    "Class weights:"
)

print(
    "Deepfake:",
    class_weights[0].item()
)

print(
    "Real:",
    class_weights[1].item()
)


criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

trainable_parameters_list = [

    p

    for p in model.parameters()

    if p.requires_grad
]


optimizer = torch.optim.AdamW(

    trainable_parameters_list,

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=2
)


# ============================================================
# TRAINING
# ============================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


best_f1 = 0.0

best_state = None

no_improvement = 0


for epoch in range(
    EPOCHS
):

    print()
    print(
        "=" * 60
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    print(
        "=" * 60
    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()


    train_predictions = []

    train_labels_epoch = []

    train_loss_total = 0.0


    for frames, labels in train_loader:

        frames = frames.to(
            device
        )

        labels = labels.to(
            device
        )


        optimizer.zero_grad()


        outputs = model(
            frames
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            trainable_parameters_list,
            1.0
        )


        optimizer.step()


        train_loss_total += (

            loss.item()

            *
            labels.size(0)
        )


        predictions = outputs.argmax(
            dim=1
        )


        train_predictions.extend(

            predictions.cpu().numpy()
        )


        train_labels_epoch.extend(

            labels.cpu().numpy()
        )


    train_loss = (

        train_loss_total

        /

        len(train_dataset)
    )


    train_accuracy = accuracy_score(

        train_labels_epoch,

        train_predictions
    )


    train_f1 = f1_score(

        train_labels_epoch,

        train_predictions,

        average="macro",

        zero_division=0
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()


    val_predictions = []

    val_labels_epoch = []

    val_loss_total = 0.0


    with torch.no_grad():

        for frames, labels in val_loader:

            frames = frames.to(
                device
            )

            labels = labels.to(
                device
            )


            outputs = model(
                frames
            )


            loss = criterion(
                outputs,
                labels
            )


            val_loss_total += (

                loss.item()

                *
                labels.size(0)
            )


            predictions = outputs.argmax(
                dim=1
            )


            val_predictions.extend(

                predictions.cpu().numpy()
            )


            val_labels_epoch.extend(

                labels.cpu().numpy()
            )


    val_loss = (

        val_loss_total

        /

        len(val_dataset)
    )


    val_accuracy = accuracy_score(

        val_labels_epoch,

        val_predictions
    )


    val_precision = precision_score(

        val_labels_epoch,

        val_predictions,

        average="macro",

        zero_division=0
    )


    val_recall = recall_score(

        val_labels_epoch,

        val_predictions,

        average="macro",

        zero_division=0
    )


    val_f1 = f1_score(

        val_labels_epoch,

        val_predictions,

        average="macro",

        zero_division=0
    )


    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print()

    print(
        f"Train Loss: "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Train Macro F1: "
        f"{train_f1 * 100:.2f}%"
    )


    print()

    print(
        f"Validation Loss: "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy * 100:.2f}%"
    )

    print(
        f"Validation Precision: "
        f"{val_precision * 100:.2f}%"
    )

    print(
        f"Validation Recall: "
        f"{val_recall * 100:.2f}%"
    )

    print(
        f"Validation Macro F1: "
        f"{val_f1 * 100:.2f}%"
    )


    # --------------------------------------------------------
    # CLASS RECALL
    # --------------------------------------------------------

    report = classification_report(

        val_labels_epoch,

        val_predictions,

        target_names=[
            "deepfake",
            "real"
        ],

        output_dict=True,

        zero_division=0
    )


    print()

    print(
        f"Deepfake Recall: "
        f"{report['deepfake']['recall'] * 100:.2f}%"
    )

    print(
        f"Real Recall: "
        f"{report['real']['recall'] * 100:.2f}%"
    )


    # --------------------------------------------------------
    # LR SCHEDULER
    # --------------------------------------------------------

    scheduler.step(
        val_f1
    )


    # --------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------

    if val_f1 > best_f1:

        best_f1 = val_f1

        best_state = copy.deepcopy(
            model.state_dict()
        )


        torch.save(

            best_state,

            MODEL_PATH
        )


        no_improvement = 0


        print()

        print(
            "Best Video V4 model saved."
        )

        print(
            f"Best validation Macro F1: "
            f"{best_f1 * 100:.2f}%"
        )


    else:

        no_improvement += 1


        print()

        print(
            f"No improvement: "
            f"{no_improvement}/{PATIENCE}"
        )


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if no_improvement >= PATIENCE:

        print()

        print(
            "Early stopping."
        )

        break


# ============================================================
# FINAL VALIDATION
# ============================================================

if best_state is not None:

    model.load_state_dict(
        best_state
    )


model.eval()


all_predictions = []

all_labels = []


with torch.no_grad():

    for frames, labels in val_loader:

        frames = frames.to(
            device
        )


        outputs = model(
            frames
        )


        predictions = outputs.argmax(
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

    average="macro",

    zero_division=0
)


recall = recall_score(

    all_labels,

    all_predictions,

    average="macro",

    zero_division=0
)


f1 = f1_score(

    all_labels,

    all_predictions,

    average="macro",

    zero_division=0
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print(
    "=" * 60
)

print(
    "VIDEO V4 TRAINING COMPLETED"
)

print(
    "=" * 60
)

print(
    f"Best validation Macro F1: "
    f"{best_f1 * 100:.2f}%"
)

print(
    "Model saved to:",
    MODEL_PATH
)


print()
print(
    "=" * 60
)

print(
    "BEST VIDEO V4 VALIDATION RESULTS"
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

print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)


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