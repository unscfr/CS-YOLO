import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import MaxPool2d

from ultralytics.nn.modules.conv import autopad

from ultralytics.nn.modules import Conv

'''注意力机制代码'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

class SA(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SA, self).__init__()
        self.cv1 = Conv(in_channels, out_channels, 1, 1)
        self.spatial = SpatialAttention()
        self.maxpool = MaxPool2d(3, 1, 1)
        self.cv2 = Conv(out_channels*2, out_channels, 1, 1)


    def forward(self, x):
        #print(x.shape)
        x = self.cv1(x)
        #x1 = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x1 = self.maxpool(x)
        x = self.spatial(x)
        #print(x.shape,x1.shape)
        x = torch.cat((x, x1), 1)
        x = self.cv2(x)
        return x

class MA(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MA, self).__init__()
        self.cv1 = Conv(in_channels, out_channels, 1, 1)
        #self.cbam = CBAM(out_channels)
        self.spatial = SpatialAttention()
        self.maxpool = MaxPool2d(5, 1, 2)
        self.cv2 = Conv(out_channels*2, out_channels, 1, 1)


    def forward(self, x):
        #print(x.shape)
        x = self.cv1(x)
        #x1 = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x1 = self.maxpool(x)
        #x = self.cbam(x)
        x = self.spatial(x)
        #print(x.shape,x1.shape)
        x = torch.cat((x, x1), 1)
        x = self.cv2(x)
        return x

class LA(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(LA, self).__init__()
        self.cv1 = Conv(in_channels, out_channels, 1, 1)
        self.spatial = SpatialAttention()
        self.maxpool = MaxPool2d(7, 1, 3)
        self.cv2 = Conv(out_channels*2, out_channels, 1, 1)


    def forward(self, x):
        #print(x.shape)
        x = self.cv1(x)
        #x1 = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x1 = self.maxpool(x)
        x = self.spatial(x)
        #print(x.shape,x1.shape)
        x = torch.cat((x, x1), 1)
        x = self.cv2(x)
        return x

class ELA(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ELA, self).__init__()
        '''
        ELA-T 和 ELA-B 设计为轻量级，非常适合网络层数较少或轻量级网络的 CNN 架构
        ELA-B 和 ELA-S 在具有更深结构的网络上表现最佳
        ELA-L 特别适合大型网络。
        '''
        Kernel_size = 7 #{'T': 5, 'B': 7, 'S': 5, 'L': 7}[phi]
        groups = in_channels // 8 #{'T': in_channels, 'B': in_channels, 'S': in_channels // 8, 'L': in_channels // 8}[phi]
        num_groups = 16 #{'T': 32, 'B': 16, 'S': 16, 'L': 16}[phi]
        pad = Kernel_size // 2
        self.con1 = nn.Conv1d(in_channels, out_channels, kernel_size=Kernel_size, padding=pad, groups=groups, bias=False)
        self.GN = nn.GroupNorm(num_groups, in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input):
        b, c, h, w = input.size()
        x_h = torch.mean(input, dim=3, keepdim=True).view(b, c, h)
        x_w = torch.mean(input, dim=2, keepdim=True).view(b, c, w)
        x_h = self.con1(x_h)  # [b,c,h]
        x_w = self.con1(x_w)  # [b,c,w]
        x_h = self.sigmoid(self.GN(x_h)).view(b, c, h, 1)  # [b, c, h, 1]
        x_w = self.sigmoid(self.GN(x_w)).view(b, c, 1, w)  # [b, c, 1, w]
        x = x_h * x_w * input
        #print(x.shape)
        return x



class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CA(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CA, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out

class CB(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CB, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU(inplace=True)

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        y1 = self.pool_h(x)
        y2 = self.pool_w(x).permute(0, 1, 3, 2)

        y1 = self.conv1(y1)
        y1 = self.bn1(y1)
        y1 = self.act(y1)

        y2 = self.conv1(y2)
        y2 = self.bn1(y2)
        y2 = self.act(y2)

        y2 = y2.permute(0, 1, 3, 2)

        a_h = self.conv_h(y1).sigmoid()
        a_w = self.conv_w(y2).sigmoid()

        out = identity * a_w * a_h

        return out


class Residual(nn.Module):
    def __init__(self, fn):
        super(Residual, self).__init__()
        self.fn = fn
    def forward(self, x):
        return self.fn(x) + x
class SEAM(nn.Module):
    def __init__(self, c1, c2, n, reduction=16):
        super(SEAM, self).__init__()
        if c1 != c2:
            c2 = c1
            self.DCovN = nn.Sequential(
                nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, groups=c1),
                nn.GELU(),
                nn.BatchNorm2d(c2),
                *[nn.Sequential(
                Residual(nn.Sequential(
                nn.Conv2d(in_channels=c2, out_channels=c2, kernel_size=3, stride=1, padding=1, groups=c2),
                nn.GELU(),
                nn.BatchNorm2d(c2)
                )),
                nn.Conv2d(in_channels=c2, out_channels=c2, kernel_size=1, stride=1, padding=0, groups=1),
                nn.GELU(),
                nn.BatchNorm2d(c2)
                ) for i in range(n)]        )
            self.avg_pool = torch.nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Linear(c2, c2 // reduction, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(c2 // reduction, c2, bias=False),
                nn.Sigmoid()
            )
            self._initialize_weights()
            self.initialize_layer(self.avg_pool)
            self.initialize_layer(self.fc)

    def forward(self, x):
        b, c, _, _ = x.size()
        #print('seam:',x.shape)
        y = self.DCovN(x)
        #print('seam1:', y.shape)
        y = self.avg_pool(y).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        y = torch.exp(y)
        return x * y.expand_as(x)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=1)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    def initialize_layer(self, layer):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            torch.nn.init.normal_(layer.weight, mean=0., std=0.001)
            if layer.bias is not None:
                torch.nn.init.constant_(layer.bias, 0)
    def DcovN(c1, c2, depth, kernel_size=3, patch_size=3):
        dcovn = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=patch_size, stride=patch_size),
            nn.SiLU(),
            nn.BatchNorm2d(c2),
            *[nn.Sequential(
                Residual(nn.Sequential(
                    nn.Conv2d(in_channels=c2, out_channels=c2, kernel_size=kernel_size, stride=1, padding=1, groups=c2),
                    nn.SiLU(),
                    nn.BatchNorm2d(c2)
                )),
                nn.Conv2d(in_channels=c2, out_channels=c2, kernel_size=1, stride=1, padding=0, groups=1),
                nn.SiLU(),
                nn.BatchNorm2d(c2)
            ) for i in range(depth)]
        )
        return dcovn


class MSCAAttention(nn.Module):
    # SegNext NeurIPS 2022
    # https://github.com/Visual-Attention-Network/SegNeXt/tree/main
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv0_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv0_2 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)

        self.conv1_1 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv1_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)

        self.conv2_1 = nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim)
        self.conv2_2 = nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim)
        self.conv3 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)

        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)

        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)

        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)
        attn = attn + attn_0 + attn_1 + attn_2

        attn = self.conv3(attn)

        return attn * u


class MixedAttentionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(MixedAttentionBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        x1 = F.relu(self.bn1(self.conv1(x)))
        x2 = F.relu(self.bn2(self.conv2(x1)))
        # 通道注意力
        ca = self.channel_attention(x2)
        x2 = x2 * ca
        # 空间注意力
        sa = self.spatial_attention(torch.mean(x2, dim=1, keepdim=True))  # 空间注意力输入为特征均值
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


class LSKblock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3)
        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv = nn.Conv2d(dim // 2, dim, 1)

    def forward(self, x):
        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)

        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)

        attn = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)
        sig = self.conv_squeeze(agg).sigmoid()
        attn = attn1 * sig[:, 0, :, :].unsqueeze(1) + attn2 * sig[:, 1, :, :].unsqueeze(1)
        attn = self.conv(attn)
        return x * attn


class ECA(nn.Module):
    def __init__(self, channels, k_size=3):
        super(ECA, self).__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = torch.mean(x, dim=(2, 3), keepdim=True)  # 全局平均池化
        y = y.squeeze(-1).transpose(-1, -2)  # 转换为 (B, C, 1)
        y = self.sigmoid(self.conv(y)).transpose(-1, -2).unsqueeze(-1)
        return x * y.expand_as(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation模块，使用1x1卷积替代全连接层"""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False)

    def forward(self, x):
        # 获取输入的 batch_size 和通道数
        batch_size, channels, _, _ = x.size()
        # 全局平均池化，得到每个通道的全局特征
        squeeze = F.adaptive_avg_pool2d(x, 1)
        # 1x1卷积层，相当于全连接层
        excitation = F.relu(self.conv1(squeeze))
        excitation = torch.sigmoid(self.conv2(excitation))
        # 将输出与原输入相乘，完成通道加权
        return x * excitation



class Conv_withoutBN(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.conv(x))

class SCAM(nn.Module):
    def __init__(self, in_channels, reduction=1):
        super(SCAM, self).__init__()
        self.in_channels = in_channels
        self.inter_channels = in_channels

        self.k = Conv(in_channels, 1, 1, 1)
        self.v = Conv(in_channels, self.inter_channels, 1, 1)
        self.m = Conv_withoutBN(self.inter_channels, in_channels, 1, 1)
        self.m2 = Conv(2, 1, 1, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # GAP
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # GMP

    def forward(self, x):
        n, c, h, w = x.size(0), x.size(1), x.size(2), x.size(3)
        # avg max: [N, C, 1, 1]
        avg = self.avg_pool(x).softmax(1).view(n, 1, 1, c)
        max = self.max_pool(x).softmax(1).view(n, 1, 1, c)
        # k: [N, 1, HW, 1]
        k = self.k(x).view(n, 1, -1, 1).softmax(2)
        # v: [N, 1, C, HW]
        v = self.v(x).view(n, 1, c, -1)
        # y: [N, C, 1, 1]
        y = torch.matmul(v, k).view(n, c, 1, 1)
        # y2:[N, 1, H, W]
        y_avg = torch.matmul(avg, v).view(n, 1, h, w)
        y_max = torch.matmul(max, v).view(n, 1, h, w)
        # y_cat:[N, 2, H, W]
        y_cat = torch.cat((y_avg, y_max), 1)
        y = self.m(y) * self.m2(y_cat).sigmoid()
        return x + y


class ChannelAttention(nn.Module):
    # Channel-attention module https://github.com/open-mmlab/mmdetection/tree/v3.0.0rc1/configs/rtmdet
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.act(self.fc(self.pool(x)))


class SpatialAttention(nn.Module):
    # Spatial-attention module
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        return x * self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))


class CBAM(nn.Module):
    # Convolutional Block Attention Module
    def __init__(self, c1, kernel_size=7):  # ch_in, kernels
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.spatial_attention(self.channel_attention(x))