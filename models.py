import torch
import torch.nn as nn
import torch.nn.functional as F

POSITION_MAP = {
    7: (0, 0),
    5: (0, 1),
    4: (0, 2),
    6: (0, 3),
    8: (0, 4),
    11: (1, 0),
    9: (1, 1),
    1: (1, 2),
    10: (1, 3),
    12: (1, 4),
    15: (2, 0),
    13: (2, 1),
    2: (2, 2),
    14: (2, 3),
    16: (2, 4),
    3: (3, 2),
}


def build_topology(x_bands: torch.Tensor) -> torch.Tensor:
    batch_size, band_count, channel_count, time_points = x_bands.shape
    if band_count != 5 or channel_count != 16:
        raise ValueError("Expected input shape [batch, 5, 16, time]")
    grid = x_bands.new_zeros((batch_size, time_points, band_count, 4, 5))
    for channel_index, (row, column) in POSITION_MAP.items():
        grid[:, :, :, row, column] = x_bands[:, :, channel_index - 1, :].transpose(1, 2)
    return grid


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.layers = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape
        weights = self.pool(x).view(batch_size, channels)
        weights = self.layers(weights).view(batch_size, channels, 1, 1)
        return x * weights


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 512, dropout: float = 0.3):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention_output, _ = self.self_attention(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout1(attention_output))
        feedforward_output = self.linear2(self.dropout(F.gelu(self.linear1(x))))
        return self.norm2(x + self.dropout2(feedforward_output))


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_length: int):
        super().__init__()
        self.encoding = nn.Parameter(torch.zeros(1, max_length, d_model))
        nn.init.trunc_normal_(self.encoding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.encoding[:, : x.size(1), :]


class Generator(nn.Module):
    def __init__(
        self,
        iemg_channels: int = 12,
        d_model: int = 128,
        patch_length: int = 50,
        time_points: int = 500,
    ):
        super().__init__()
        if time_points % patch_length != 0:
            raise ValueError("time_points must be divisible by patch_length")
        self.patch_length = patch_length
        self.num_patches = time_points // patch_length
        self.spatial_cnn = nn.Sequential(
            nn.Conv2d(5, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
        )
        self.attention = SEBlock(64, reduction=8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.patch_embedding = nn.Linear(64 * patch_length, d_model)
        self.position_encoding = LearnablePositionalEncoding(d_model, self.num_patches)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(d_model, 8, 512, 0.3) for _ in range(3)]
        )
        self.output_head = nn.Sequential(
            nn.Linear(self.num_patches * d_model, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, iemg_channels),
            nn.Sigmoid(),
        )

    def forward(self, x_bands: torch.Tensor) -> torch.Tensor:
        batch_size, band_count, _, time_points = x_bands.shape
        expected_time = self.num_patches * self.patch_length
        if time_points != expected_time:
            raise ValueError(f"Expected {expected_time} time points")
        grid = build_topology(x_bands)
        features = self.spatial_cnn(grid.reshape(-1, band_count, 4, 5))
        features = self.attention(features)
        features = self.pool(features)
        patches = features.reshape(batch_size, self.num_patches, self.patch_length * 64)
        tokens = self.patch_embedding(patches)
        tokens = self.position_encoding(tokens)
        for block in self.transformer_blocks:
            tokens = block(tokens)
        return self.output_head(tokens.reshape(batch_size, -1))


class Discriminator(nn.Module):
    def __init__(self, iemg_channels: int = 12, time_points: int = 500):
        super().__init__()
        self.time_points = time_points
        self.spatial_path = nn.Sequential(
            nn.Conv2d(5, 16, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
        )
        self.temporal_path = nn.Sequential(
            nn.Conv1d(640, 128, 15, stride=4, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(128, 64, 15, stride=4, padding=7),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
        )
        temporal_length = self._output_length(self._output_length(time_points))
        self.iemg_encoder = nn.Sequential(
            nn.Linear(iemg_channels, 64),
            nn.LeakyReLU(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * temporal_length + 64, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _output_length(length: int) -> int:
        return (length + 2 * 7 - (15 - 1) - 1) // 4 + 1

    def forward(self, x_bands: torch.Tensor, iemg: torch.Tensor) -> torch.Tensor:
        batch_size, band_count, _, time_points = x_bands.shape
        if time_points != self.time_points:
            raise ValueError(f"Expected {self.time_points} time points")
        grid = build_topology(x_bands)
        spatial_features = self.spatial_path(grid.reshape(-1, band_count, 4, 5))
        temporal_input = spatial_features.reshape(batch_size, time_points, -1).transpose(1, 2)
        eeg_features = self.temporal_path(temporal_input)
        iemg_features = self.iemg_encoder(iemg)
        return self.classifier(torch.cat((eeg_features, iemg_features), dim=1))
