"""
image_model.py
--------------
Image branch for the Deepfake Detection project.

This architecture matches the supplied image_model.pt checkpoint.
It is an Xception-style CNN using depthwise-separable convolutions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# DEPTHWISE-SEPARABLE CONVOLUTION
# ============================================================

class SeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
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

        self.bn = nn.BatchNorm2d(
            out_channels
        )

    def forward(self, x):

        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)

        return x


# ============================================================
# XCEPTION-STYLE BLOCK
# ============================================================

class XceptionBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):

        super().__init__()

        self.sep1 = SeparableConv(
            in_channels,
            out_channels
        )

        self.sep2 = SeparableConv(
            out_channels,
            out_channels
        )

        self.skip = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=2,
                bias=False
            ),

            nn.BatchNorm2d(
                out_channels
            )
        )


    def forward(self, x):

        residual = self.skip(x)

        x = self.sep1(x)
        x = F.relu(
            x,
            inplace=True
        )

        x = self.sep2(x)
        x = F.relu(
            x,
            inplace=True
        )

        x = F.max_pool2d(
            x,
            kernel_size=2,
            stride=2
        )

        return x + residual


# ============================================================
# IMAGE DEEPFAKE MODEL
# ============================================================

class DeepfakeXception(nn.Module):

    def __init__(
        self,
        num_classes=2
    ):

        super().__init__()


        # ----------------------------------------------------
        # STEM
        # ----------------------------------------------------

        self.stem = nn.Sequential(

            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                32
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                64
            ),

            nn.ReLU(
                inplace=True
            )
        )


        # ----------------------------------------------------
        # XCEPTION BLOCKS
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # FINAL CONVOLUTION
        # ----------------------------------------------------

        self.last_conv = SeparableConv(
            512,
            1024
        )


        # ----------------------------------------------------
        # GLOBAL AVERAGE POOLING
        # ----------------------------------------------------

        self.gap = nn.AdaptiveAvgPool2d(
            (1, 1)
        )


        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                1024,
                256
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                256,
                num_classes
            )
        )


    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    def forward_features(self, x):

        x = self.stem(x)

        x = self.block1(x)

        x = self.block2(x)

        x = self.block3(x)

        x = self.last_conv(x)

        x = self.gap(x)

        x = torch.flatten(
            x,
            1
        )

        return x


    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x):

        features = self.forward_features(
            x
        )

        return self.classifier(
            features
        )


    # ========================================================
    # PREDICT
    # ========================================================

    @torch.no_grad()
    def predict(self, x):

        self.eval()

        logits = self.forward(
            x
        )

        probabilities = F.softmax(
            logits,
            dim=1
        )

        confidence, prediction = (
            probabilities.max(
                dim=1
            )
        )

        # Checkpoint/class convention:
        # 0 = deepfake
        # 1 = real

        if prediction.item() == 0:

            label = "Deepfake"

        else:

            label = "Real"


        return (
            label,
            confidence.item(),
            probabilities.squeeze(0).tolist()
        )


# ============================================================
# SANITY TEST
# ============================================================

if __name__ == "__main__":

    MODEL_PATH = (
        "models/image_model.pt"
    )


    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        "Using device:",
        device
    )


    print(
        "Creating Xception-style image model..."
    )


    model = DeepfakeXception(
        num_classes=2
    ).to(device)


    print(
        "Loading:",
        MODEL_PATH
    )


    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )


    model.load_state_dict(
        checkpoint,
        strict=True
    )


    model.eval()


    print()
    print(
        "Image model loaded successfully!"
    )


    dummy = torch.rand(
        1,
        3,
        224,
        224
    ).to(device)


    output = model(
        dummy
    )


    print(
        "Output shape:",
        output.shape
    )


    label, confidence, probabilities = (
        model.predict(
            dummy
        )
    )


    print(
        "Test prediction:",
        label
    )

    print(
        "Confidence:",
        f"{confidence * 100:.2f}%"
    )

    print(
        "Probabilities:",
        probabilities
    )