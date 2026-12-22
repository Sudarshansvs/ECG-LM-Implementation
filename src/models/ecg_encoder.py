import torch
import torch.nn as nn


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=7,
            stride=stride,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=7,
            stride=1,
            padding=3,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)

        return out


class ECGResNet18(nn.Module):
    """
    Compact 1D ResNet-18-inspired encoder for 12-lead ECG signals.
    """

    def __init__(self, embedding_dim=256, num_classes=5):
        super().__init__()

        self.in_channels = 32

        self.stem = nn.Sequential(
            nn.Conv1d(
                12, 32,
                kernel_size=15,
                stride=2,
                padding=7,
                bias=False,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(32, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, blocks=2, stride=2)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.projection = nn.Linear(256, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def _make_layer(self, channels, blocks, stride):
        layers = [
            BasicBlock1D(
                self.in_channels,
                channels,
                stride=stride,
            )
        ]

        self.in_channels = channels

        for _ in range(1, blocks):
            layers.append(
                BasicBlock1D(
                    self.in_channels,
                    channels,
                    stride=1,
                )
            )

        return nn.Sequential(*layers)

    def forward_features(self, x):
        x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x).squeeze(-1)
        embedding = self.projection(x)

        return embedding

    def forward(self, x):
        embedding = self.forward_features(x)
        logits = self.classifier(embedding)

        return logits
