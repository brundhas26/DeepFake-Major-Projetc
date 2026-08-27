import os
import copy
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


# ============================================================
# SETTINGS
# ============================================================

DATA_DIR = "training_data"

MODEL_DIR = "models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "image_resnet18.pth"
)

IMAGE_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 12

LEARNING_RATE = 1e-4

PATIENCE = 4


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        5
    ),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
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


eval_transform = transforms.Compose([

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
# DATASET
# ============================================================

class ImageDataset(Dataset):

    def __init__(
        self,
        folder,
        transform
    ):

        self.files = []
        self.labels = []

        self.transform = transform

        # IMPORTANT:
        # 0 = REAL
        # 1 = DEEPFAKE

        classes = {
            "real": 0,
            "deepfake": 1
        }

        for class_name, label in classes.items():

            class_dir = os.path.join(
                folder,
                class_name
            )

            if not os.path.exists(
                class_dir
            ):

                raise FileNotFoundError(
                    f"Missing folder: {class_dir}"
                )

            for filename in os.listdir(
                class_dir
            ):

                if filename.lower().endswith(
                    (
                        ".jpg",
                        ".jpeg",
                        ".png"
                    )
                ):

                    self.files.append(
                        os.path.join(
                            class_dir,
                            filename
                        )
                    )

                    self.labels.append(
                        label
                    )


    def __len__(self):

        return len(
            self.files
        )


    def __getitem__(
        self,
        index
    ):

        image = Image.open(
            self.files[index]
        ).convert("RGB")

        image = self.transform(
            image
        )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label


# ============================================================
# LOAD DATA
# ============================================================

print()
print("Loading image datasets...")


train_dataset = ImageDataset(
    os.path.join(
        DATA_DIR,
        "train"
    ),
    train_transform
)


val_dataset = ImageDataset(
    os.path.join(
        DATA_DIR,
        "val"
    ),
    eval_transform
)


test_dataset = ImageDataset(
    os.path.join(
        DATA_DIR,
        "test"
    ),
    eval_transform
)


print()
print(
    "Training images:",
    len(train_dataset)
)

print(
    "Validation images:",
    len(val_dataset)
)

print(
    "Test images:",
    len(test_dataset)
)


# ============================================================
# SHOW CLASS COUNTS
# ============================================================

train_real = train_dataset.labels.count(0)
train_fake = train_dataset.labels.count(1)

val_real = val_dataset.labels.count(0)
val_fake = val_dataset.labels.count(1)

test_real = test_dataset.labels.count(0)
test_fake = test_dataset.labels.count(1)


print()
print("Class distribution:")

print(
    f"Training   -> Real: {train_real}, "
    f"Deepfake: {train_fake}"
)

print(
    f"Validation -> Real: {val_real}, "
    f"Deepfake: {val_fake}"
)

print(
    f"Test       -> Real: {test_real}, "
    f"Deepfake: {test_fake}"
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
# RESNET18
# ============================================================

print()
print("Loading pretrained ResNet18...")


weights = (
    models.ResNet18_Weights.DEFAULT
)


backbone = models.resnet18(
    weights=weights
)


feature_size = (
    backbone.fc.in_features
)


backbone.fc = nn.Sequential(

    nn.Dropout(0.3),

    nn.Linear(
        feature_size,
        128
    ),

    nn.ReLU(
        inplace=True
    ),

    nn.Dropout(0.3),

    nn.Linear(
        128,
        2
    )
)


model = backbone.to(
    device
)


print(
    "ResNet18 image model ready."
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

# Automatically calculate weights from training data.

class_counts = torch.tensor(
    [
        train_real,
        train_fake
    ],
    dtype=torch.float32
)


class_weights = (
    class_counts.sum()
    /
    (
        2.0 * class_counts
    )
)


class_weights = class_weights.to(
    device
)


print()
print(
    "Class weights:",
    class_weights.cpu().numpy()
)


criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ============================================================
# TRAINING VARIABLES
# ============================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


best_accuracy = 0.0

best_state = None

no_improvement = 0


# ============================================================
# TRAINING
# ============================================================

for epoch in range(
    EPOCHS
):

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

    train_loss_total = 0.0

    train_predictions = []

    train_labels = []


    for images, labels in train_loader:

        images = images.to(
            device
        )

        labels = labels.to(
            device
        )


        optimizer.zero_grad()


        outputs = model(
            images
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            2.0
        )


        optimizer.step()


        train_loss_total += (
            loss.item()
            *
            labels.size(0)
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        train_predictions.extend(
            predictions.cpu().numpy()
        )

        train_labels.extend(
            labels.cpu().numpy()
        )


    train_loss = (
        train_loss_total
        /
        len(train_dataset)
    )


    train_accuracy = accuracy_score(
        train_labels,
        train_predictions
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_loss_total = 0.0

    val_predictions = []

    val_labels = []


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(
                device
            )

            labels = labels.to(
                device
            )


            outputs = model(
                images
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


            predictions = torch.argmax(
                outputs,
                dim=1
            )


            val_predictions.extend(
                predictions.cpu().numpy()
            )

            val_labels.extend(
                labels.cpu().numpy()
            )


    val_loss = (
        val_loss_total
        /
        len(val_dataset)
    )


    val_accuracy = accuracy_score(
        val_labels,
        val_predictions
    )


    val_precision = precision_score(
        val_labels,
        val_predictions,
        zero_division=0
    )


    val_recall = recall_score(
        val_labels,
        val_predictions,
        zero_division=0
    )


    val_f1 = f1_score(
        val_labels,
        val_predictions,
        zero_division=0
    )


    print(
        f"Train Loss: "
        f"{train_loss:.4f}"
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

    print(
        f"Validation Precision: "
        f"{val_precision * 100:.2f}%"
    )

    print(
        f"Validation Recall: "
        f"{val_recall * 100:.2f}%"
    )

    print(
        f"Validation F1: "
        f"{val_f1 * 100:.2f}%"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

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
            "Best image model saved."
        )


    else:

        no_improvement += 1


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
# LOAD BEST MODEL
# ============================================================

if best_state is not None:

    model.load_state_dict(
        best_state
    )


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print()
print("=" * 60)

print(
    "EVALUATING IMAGE TEST SET"
)

print("=" * 60)


model.eval()

all_predictions = []

all_labels = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(
            device
        )

        outputs = model(
            images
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


test_accuracy = accuracy_score(
    all_labels,
    all_predictions
)


test_precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)


test_recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)


test_f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)


cm = confusion_matrix(
    all_labels,
    all_predictions
)


print()
print("=" * 60)

print(
    "IMAGE RESNET18 TEST RESULTS"
)

print("=" * 60)


print(
    f"Accuracy : "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Precision: "
    f"{test_precision * 100:.2f}%"
)

print(
    f"Recall   : "
    f"{test_recall * 100:.2f}%"
)

print(
    f"F1 Score : "
    f"{test_f1 * 100:.2f}%"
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
            "real",
            "deepfake"
        ],

        zero_division=0
    )
)


print()
print(
    "Best validation accuracy:",
    f"{best_accuracy * 100:.2f}%"
)

print(
    "Model saved to:",
    MODEL_PATH
)

print("=" * 60)