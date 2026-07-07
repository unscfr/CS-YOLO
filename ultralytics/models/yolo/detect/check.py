import torch
import torch.nn as nn
import torch.nn.functional as F


class MixedAttentionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MixedAttentionBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.channel_attention = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1)

        # 通道注意力
        ca = self.channel_attention(x2)
        x2 = x2 * ca

        # 空间注意力
        sa = self.spatial_attention(x2)
        x2 = x2 * sa

        return x2


class ResidualHybridAttentionGroup(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks=2):
        super(ResidualHybridAttentionGroup, self).__init__()
        self.blocks = nn.ModuleList([
            MixedAttentionBlock(in_channels, out_channels) for _ in range(num_blocks)
        ])
        self.conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        for block in self.blocks:
            x = block(x)
        x = self.conv(x)
        return x + residual


class LAM(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks=2):
        super(LAM, self).__init__()
        # 浅层特征提取
        self.shallow_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # 深层特征提取（使用RHAG）
        self.rhag = ResidualHybridAttentionGroup(out_channels, out_channels, num_blocks=num_blocks)

        # 图像重建（此处无需上采样，保持空间尺寸）
        self.reconstruction_conv = nn.Conv2d(out_channels, in_channels, kernel_size=3, padding=1)  # 输出通道数为输入通道数

    def forward(self, x):
        # 步骤1：浅层特征提取
        shallow_features = self.shallow_conv(x)

        # 步骤2：深层特征提取（使用RHAG）
        deep_features = self.rhag(shallow_features)

        # 步骤3：图像重建
        reconstructed_image = self.reconstruction_conv(deep_features)

        # 输出尺寸保持不变
        return reconstructed_image


# 定义输入张量
input_tensor = torch.randn(1, 128, 8, 8)

# 实例化LAM模块
lam = LAM(in_channels=128, out_channels=64)

# 前向传播
output = lam(input_tensor)
print("输出形状:", output.shape)  # 应该是 [1, 64, 8, 8]
