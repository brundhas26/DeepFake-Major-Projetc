import os
import re
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


# ============================================================
# SETTINGS
# ============================================================

DATA_DIR = "training_data"

OUTPUT_DIR = "video_features"

IMAGE_SIZE = 224

BATCH_SIZE = 32

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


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
# DATASET
# ============================================================

class FrameDataset(Dataset):

    def __init__(self, files):

        self.files = files

    def __len__(self):

        return len(self.files)

    def __getitem__(self, index):

        path = self.files[index]

        image = Image.open(
            path
        ).convert("RGB")

        image = transform(
            image
        )

        return image


# ============================================================
# GET ALL IMAGES
# ============================================================

def get_images(split):

    split_dir = os.path.join(
        DATA_DIR,
        split
    )

    files = []

    for class_name in [
        "deepfake",
        "real"
    ]:

        class_dir = os.path.join(
            split_dir,
            class_name
        )

        if not os.path.exists(
            class_dir
        ):

            print(
                "Missing folder:",
                class_dir
            )

            continue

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

                files.append(
                    os.path.join(
                        class_dir,
                        filename
                    )
                )

    return files


# ============================================================
# RESNET18 FEATURE EXTRACTOR
# ============================================================

print()
print(
    "Loading pretrained ResNet18..."
)

backbone = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

feature_size = backbone.fc.in_features

backbone.fc = nn.Identity()

backbone = backbone.to(
    device
)

backbone.eval()

for parameter in backbone.parameters():

    parameter.requires_grad = False


print(
    "Feature size:",
    feature_size
)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(
    split
):

    print()
    print("=" * 60)

    print(
        "Extracting:",
        split
    )

    print("=" * 60)


    files = get_images(
        split
    )


    print(
        "Images found:",
        len(files)
    )


    if len(files) == 0:

        print(
            "No images found."
        )

        return


    dataset = FrameDataset(
        files
    )


    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )


    features = []


    with torch.no_grad():

        for batch_index, images in enumerate(
            loader
        ):

            images = images.to(
                device
            )


            batch_features = backbone(
                images
            )


            features.append(
                batch_features.cpu()
            )


            processed = min(
                (batch_index + 1)
                * BATCH_SIZE,
                len(files)
            )


            print(
                f"\rProcessed "
                f"{processed}/"
                f"{len(files)}",
                end=""
            )


    print()


    features = torch.cat(
        features,
        dim=0
    )


    # Save features and paths together
    output_path = os.path.join(
        OUTPUT_DIR,
        f"{split}_features.pt"
    )


    torch.save(
        {
            "features": features,
            "files": files
        },
        output_path
    )


    print(
        "Features shape:",
        features.shape
    )

    print(
        "Saved:",
        output_path
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    print()
    print("=" * 60)

    print(
        "VIDEO FEATURE EXTRACTION"
    )

    print("=" * 60)


    extract_features(
        "train"
    )


    extract_features(
        "val"
    )


    extract_features(
        "test"
    )


    print()
    print("=" * 60)

    print(
        "FEATURE EXTRACTION COMPLETED"
    )

    print("=" * 60)

    print()
    print(
        "Saved inside:",
        OUTPUT_DIR
    )