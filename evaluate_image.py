import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


DATA_DIR = "training_data/test"
MODEL_PATH = "models/image_model.pt"

IMAGE_SIZE = 224
BATCH_SIZE = 16


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# XCEPTION-STYLE IMAGE MODEL
# ============================================================

class SeparableConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False
        )

        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)

        return x


class XceptionBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=2):

        super().__init__()

        self.sep1 = SeparableConvBlock(
            in_channels,
            out_channels
        )

        self.sep2 = SeparableConvBlock(
            out_channels,
            out_channels
        )

        self.skip = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False
            ),

            nn.BatchNorm2d(
                out_channels
            )
        )

        self.pool = nn.MaxPool2d(
            kernel_size=3,
            stride=stride,
            padding=1
        )

    def forward(self, x):

        residual = self.skip(x)

        x = self.sep1(x)
        x = self.sep2(x)
        x = self.pool(x)

        return x + residual


class ImageModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.stem = nn.Sequential(

            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64)
        )

        self.block1 = XceptionBlock(
            64,
            128
        )

        self.block2 = XceptionBlock(
            128,
            256
        )

        self.block3 = XceptionBlock(
            256,
            512
        )

        self.last_conv = SeparableConvBlock(
            512,
            1024
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.classifier = nn.Sequential(

            nn.Dropout(0.5),

            nn.Linear(
                1024,
                256
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(0.5),

            nn.Linear(
                256,
                2
            )
        )

    def forward(self, x):

        x = self.stem(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.last_conv(x)

        x = self.pool(x)

        x = torch.flatten(
            x,
            1
        )

        return self.classifier(x)


# ============================================================
# DATASET
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor()
])


class ImageDataset(Dataset):

    def __init__(self, root):

        self.files = []
        self.labels = []

        real_dir = os.path.join(
            root,
            "real"
        )

        fake_dir = os.path.join(
            root,
            "deepfake"
        )


        for filename in os.listdir(real_dir):

            if filename.lower().endswith(".jpg"):

                self.files.append(
                    os.path.join(
                        real_dir,
                        filename
                    )
                )

                self.labels.append(0)


        for filename in os.listdir(fake_dir):

            if filename.lower().endswith(".jpg"):

                self.files.append(
                    os.path.join(
                        fake_dir,
                        filename
                    )
                )

                self.labels.append(1)


    def __len__(self):

        return len(self.files)


    def __getitem__(self, index):

        image = Image.open(
            self.files[index]
        ).convert("RGB")

        image = transform(image)

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label


dataset = ImageDataset(
    DATA_DIR
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


print()
print(
    "Test images:",
    len(dataset)
)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print(
    "Loading image model..."
)

model = ImageModel().to(
    device
)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


if (
    isinstance(checkpoint, dict)
    and "state_dict" in checkpoint
):

    checkpoint = checkpoint["state_dict"]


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
# EVALUATION
# ============================================================

all_predictions = []
all_labels = []


print()
print(
    "Evaluating image test set..."
)


with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        outputs = model(images)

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
print("=" * 60)
print("IMAGE MODEL TEST RESULTS")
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

print("=" * 60)