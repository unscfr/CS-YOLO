import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.ma.core import identity

from ultralytics.nn.modules import Conv, CBAM
from ultralytics.nn.modules.MyAttention import ECA
from ultralytics.nn.modules.MyConv import DepthwiseSeparableConv
from ultralytics.nn.modules.MyPSA import LSKA

'''池化代码'''


class DBFE(nn.Module):
    def __init__(self, in_channels, out_channels):
        """
        Dual-Branch Feature Extractor (DBFE) 模块
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        """
        super(DBFE, self).__init__()
        self.conv1 = Conv(in_channels, out_channels, 3, 1)
        self.conv2 = Conv(out_channels, out_channels, 1, 1)
        self.DiConv4 = nn.Conv2d(out_channels, out_channels, 3, 1, dilation=4, padding=4, bias=False)
        self.DiConv8 = nn.Conv2d(out_channels, out_channels, 3, 1, dilation=8, padding=8, bias=False)
        self.atten = ECA(out_channels)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.cbam = CBAM(out_channels)


    def forward(self, x):
        """
        前向传播
        :param x: 输入特征图 (B, C, H, W)
        :return: 提取的特征 (B, out_channels, H, W)
        """
        x = self.conv1(x)
        x1, x2 = x
        x1 = self.conv2(x1)
        x1 = self.atten(self.bn1(x1))
        x1 = self.cbam(x1)
        x1 = self.conv1(x1)
        x1 = self.atten(self.bn1(x1))
        x1 = self.cbam(x1)

        x2 = self.atten(x2)
        x2 = self.conv2(x2)
        x2 = self.atten(x2)
        x2 = self.diConv4(x2)
        x2 = self.atten(x2)
        x2 = self.diConv8(x2)
        x2 = self.atten(x2)

        x = x1 + x2
        return x

class Conv_SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.conv_after_pool = Conv(c_, c_, 3, 1)  # 新增的卷积层

    def forward(self, x):
        y = [self.cv1(x)]
        for _ in range(3):
            y.append(self.conv_after_pool(self.m(y[-1])))  # 每次池化后加入卷积
        return self.cv2(torch.cat(y, 1))


class SimConv(nn.Module):
    '''Normal Conv with ReLU activation'''
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups=1, bias=False):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

class SimSPPF(nn.Module):
    '''Simplified SPPF with ReLU activation'''
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        c_ = in_channels // 2  # hidden channels
        self.cv1 = SimConv(in_channels, c_, 1, 1)
        self.cv2 = SimConv(c_ * 4, out_channels, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x):
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y1 = self.m(x)
            y2 = self.m(y1)
            return self.cv2(torch.cat([x, y1, y2, self.m(y2)], 1))


class StripPooling(nn.Module):
    """
    Reference:(20, 12), nn.BatchNorm2d, {'mode': 'bilinear', 'align_corners': True}
    """

    def __init__(self, in_channels, pool_size=(20, 12), norm_layer=nn.BatchNorm2d,
                 up_kwargs={'mode': 'bilinear', 'align_corners': True}):
        super(StripPooling, self).__init__()
        self.pool1 = nn.AdaptiveAvgPool2d(pool_size[0])
        self.pool2 = nn.AdaptiveAvgPool2d(pool_size[1])
        self.pool3 = nn.AdaptiveAvgPool2d((1, None))
        self.pool4 = nn.AdaptiveAvgPool2d((None, 1))

        inter_channels = int(in_channels / 4)
        self.conv1_1 = nn.Sequential(nn.Conv2d(in_channels, inter_channels, 1, bias=False),
                                     norm_layer(inter_channels),
                                     nn.ReLU(True))
        self.conv1_2 = nn.Sequential(nn.Conv2d(in_channels, inter_channels, 1, bias=False),
                                     norm_layer(inter_channels),
                                     nn.ReLU(True))
        self.conv2_0 = nn.Sequential(nn.Conv2d(inter_channels, inter_channels, 3, 1, 1, bias=False),
                                     norm_layer(inter_channels))
        self.conv2_1 = nn.Sequential(nn.Conv2d(inter_channels, inter_channels, 3, 1, 1, bias=False),
                                     norm_layer(inter_channels))
        self.conv2_2 = nn.Sequential(nn.Conv2d(inter_channels, inter_channels, 3, 1, 1, bias=False),
                                     norm_layer(inter_channels))
        self.conv2_3 = nn.Sequential(nn.Conv2d(inter_channels, inter_channels, (1, 3), 1, (0, 1), bias=False),
                                     norm_layer(inter_channels))
        self.conv2_4 = nn.Sequential(nn.Conv2d(inter_channels, inter_channels, (3, 1), 1, (1, 0), bias=False),
                                     norm_layer(inter_channels))
        self.conv2_5 = nn.Sequential(nn.Conv2d(inter_channels, inter_channels, 3, 1, 1, bias=False),
                                     norm_layer(inter_channels),
                                     nn.ReLU(True))
        self.conv2_6 = nn.Sequential(nn.Conv2d(inter_channels, inter_channels, 3, 1, 1, bias=False),
                                     norm_layer(inter_channels),
                                     nn.ReLU(True))
        self.conv3 = nn.Sequential(nn.Conv2d(inter_channels * 2, in_channels, 1, bias=False),
                                   norm_layer(in_channels))
        # bilinear interpolate options
        self._up_kwargs = up_kwargs

    def forward(self, x):
        _, _, h, w = x.size()
        x1 = self.conv1_1(x)
        x2 = self.conv1_2(x)
        x2_1 = self.conv2_0(x1)
        x2_2 = F.interpolate(self.conv2_1(self.pool1(x1)), (h, w), **self._up_kwargs)
        x2_3 = F.interpolate(self.conv2_2(self.pool2(x1)), (h, w), **self._up_kwargs)
        x2_4 = F.interpolate(self.conv2_3(self.pool3(x2)), (h, w), **self._up_kwargs)
        x2_5 = F.interpolate(self.conv2_4(self.pool4(x2)), (h, w), **self._up_kwargs)
        x1 = self.conv2_5(F.relu_(x2_1 + x2_2 + x2_3))
        x2 = self.conv2_6(F.relu_(x2_5 + x2_4))
        out = self.conv3(torch.cat([x1, x2], dim=1))
        return F.relu_(x + out)


class SPPF_LSKA(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):  # equivalent to SPP(k=(5, 9, 13))
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.lska = LSKA(c_ * 4, k_size=11)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(self.lska(torch.cat((x, y1, y2, self.m(y2)), 1)))


'''上采样模块'''


class UPP1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UPP1, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        self.conv = nn.Conv2d(in_channels=in_channels // 4, out_channels=in_channels, kernel_size=1)
        self.pixel = nn.PixelShuffle(2)
        self.trconv = nn.ConvTranspose2d(in_channels=in_channels // 4, out_channels=out_channels // 4, kernel_size=3, stride=2, padding=1, output_padding=1)


    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)
        x1 = F.interpolate(x1, scale_factor=2, mode='nearest')
        x2 = self.conv(x2)
        x2 = self.pixel(x2)
        #print(x3.size())
        x3 = self.trconv(x3)
        x4 = F.interpolate(x4, scale_factor=2, mode='bilinear', align_corners=True)
        #print(x1.shape, x2.shape, x3.shape, x4.shape)
        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.conv1(x)
        return x

class UPP2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UPP2, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
        self.conv = nn.Conv2d(in_channels=in_channels // 4, out_channels=in_channels, kernel_size=3, padding=1)
        self.pixel = nn.PixelShuffle(2)
        self.trconv = nn.ConvTranspose2d(in_channels=in_channels // 4, out_channels=out_channels // 4, kernel_size=3, stride=2, padding=1, output_padding=1)


    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)
        x1 = F.interpolate(x1, scale_factor=2, mode='nearest')
        x2 = self.conv(x2)
        x2 = self.pixel(x2)
        #print(x3.size())
        x3 = self.trconv(x3)
        x4 = F.interpolate(x4, scale_factor=2, mode='bilinear', align_corners=True)
        #print(x1.shape, x2.shape, x3.shape, x4.shape)
        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.conv1(x)
        return x


class UP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UP, self).__init__()

        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1)
        #self.conv1 = nn.Conv2d(in_channels // 2, in_channels * 2, kernel_size=1, stride=1)
        #self.conv1 = DepthwiseSeparableConv(in_channels // 2, in_channels * 2)
        self.conv2 = nn.Conv2d(in_channels // 4, out_channels, kernel_size=1)
        self.pixel = nn.PixelShuffle(2)
        self.trconv = nn.ConvTranspose2d(in_channels, in_channels // 4, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        x = self.conv(x)
        identity = x
        identity = self.trconv(identity)
        #x = self.conv1(x)
        #print(x.shape)
        x = self.pixel(x)
        #print(x.shape, identity.shape)
        x = x + identity
        x = self.conv2(x)
        return x



class CARAFEPro(nn.Module):
    def __init__(self, c, k_enc=3, k_up=5, c_mid=64, scale=2):
        """ CARAFE模块的实现，详情参考论文：https://arxiv.org/abs/1905.02188
        Args:
            c: 输入和输出的通道数。
            c_mid: 压缩后的中间通道数。
            scale: 上采样的倍数。
            k_up: 重组核（reassembly kernel）的大小。
            k_enc: 编码器卷积核的大小。
        """
        super(CARAFEPro, self).__init__()
        self.scale = scale  # 上采样倍数

        # 通道压缩
        self.comp = Conv(c, c_mid)  # 将通道数从c压缩到c_mid
        # 动态权重生成器
        self.enc = Conv(c_mid, (scale * k_up) ** 2, k=k_up, act=True)  # 生成动态权重
        # 上采样处理
        self.pix_shf = nn.PixelShuffle(scale)  # PixelShuffle还原空间维度

        # Nearest插值上采样，用于展开特征图
        self.upsmp = nn.Upsample(scale_factor=scale, mode='bilinear', align_corners=True)
        # 用于提取局部区域的Unfold操作
        self.unfold = nn.Unfold(kernel_size=k_up, dilation=scale,
                                padding=k_up // 2 * scale)
        #self.conv = Conv(c, c, 1, 1)

    def forward(self, X):
        """
        前向传播实现CARAFE的上采样过程。
        Args:
            X: 输入特征图，形状为 (batch_size, channels, height, width)。
        Returns:
            上采样后的特征图，形状为 (batch_size, channels, height * scale, width * scale)。
        """
        b, c, h, w = X.size()  # 输入的基本信息
        h_, w_ = h * self.scale, w * self.scale  # 上采样后的尺寸

        # 动态权重生成
        W = self.comp(X)  # 压缩通道数，形状为 (b, c_mid, h, w)

        W = self.enc(W)  # 编码动态权重，形状为 (b, scale^2 * k_up^2, h, w)
        W = self.pix_shf(W)  # 恢复到高分辨率，形状为 (b, k_up^2, h_, w_)
        W = torch.softmax(W, dim=1)  # 归一化生成动态权重，形状为 (b, k_up^2, h_, w_)

        # Nearest邻近插值
        X = self.upsmp(X)  # 特征图上采样，形状为 (b, c, h_, w_)
        identity = X
        # 提取局部区域的Unfold操作
        X = self.unfold(X)  # 展开局部区域，形状为 (b, c * k_up^2, h_, w_)
        X = X.view(b, c, -1, h_, w_)  # 重塑为 (b, k_up^2, c, h_, w_)

        # 动态权重加权计算
        X = torch.einsum('bkhw,bckhw->bchw', [W, X])  # 加权重组，输出形状为 (b, c, h_, w_)
        #print(X.shape)

        #X = self.conv(X)
        #print(X.size(), identity.size())
        #X = X + identity
        return X

class CARAFE(nn.Module):
    def __init__(self, c, k_enc=3, k_up=5, c_mid=64, scale=2):
        """ CARAFE模块的实现，详情参考论文：https://arxiv.org/abs/1905.02188
        Args:
            c: 输入和输出的通道数。
            c_mid: 压缩后的中间通道数。
            scale: 上采样的倍数。
            k_up: 重组核（reassembly kernel）的大小。
            k_enc: 编码器卷积核的大小。
        """
        super(CARAFE, self).__init__()
        self.scale = scale  # 上采样倍数

        # 通道压缩
        self.comp = Conv(c, c_mid)  # 将通道数从c压缩到c_mid
        # 动态权重生成器
        self.enc = Conv(c_mid, (scale * k_up) ** 2, k=k_enc, act=False)  # 生成动态权重
        # 上采样处理
        self.pix_shf = nn.PixelShuffle(scale)  # PixelShuffle还原空间维度

        # Nearest插值上采样，用于展开特征图
        self.upsmp = nn.Upsample(scale_factor=scale, mode='nearest')
        # 用于提取局部区域的Unfold操作
        self.unfold = nn.Unfold(kernel_size=k_up, dilation=scale,
                                padding=k_up // 2 * scale)
        #self.atten = ECA(c)

    def forward(self, X):
        """
        前向传播实现CARAFE的上采样过程。
        Args:
            X: 输入特征图，形状为 (batch_size, channels, height, width)。
        Returns:
            上采样后的特征图，形状为 (batch_size, channels, height * scale, width * scale)。
        """
        b, c, h, w = X.size()  # 输入的基本信息
        h_, w_ = h * self.scale, w * self.scale  # 上采样后的尺寸

        # 动态权重生成
        W = self.comp(X)  # 压缩通道数，形状为 (b, c_mid, h, w)
        #W = self.atten(W)
        W = self.enc(W)  # 编码动态权重，形状为 (b, scale^2 * k_up^2, h, w)
        W = self.pix_shf(W)  # 恢复到高分辨率，形状为 (b, k_up^2, h_, w_)
        W = torch.softmax(W, dim=1)  # 归一化生成动态权重，形状为 (b, k_up^2, h_, w_)

        # Nearest邻近插值
        X = self.upsmp(X)  # 特征图上采样，形状为 (b, c, h_, w_)
        # 提取局部区域的Unfold操作
        X = self.unfold(X)  # 展开局部区域，形状为 (b, c * k_up^2, h_, w_)
        X = X.view(b, c, -1, h_, w_)  # 重塑为 (b, k_up^2, c, h_, w_)

        # 动态权重加权计算
        X = torch.einsum('bkhw,bckhw->bchw', [W, X])  # 加权重组，输出形状为 (b, c, h_, w_)
        return X




class DWUpsample(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2, kernel_size=3):
        """
        深度可分离卷积上采样模块
        Args:
            in_channels (int): 输入通道数
            out_channels (int): 输出通道数
            scale_factor (int): 上采样的倍数，默认2倍
            kernel_size (int): 深度可分离卷积的核大小，默认3
        """
        super(DWUpsample, self).__init__()

        # 深度卷积部分
        self.depthwise_conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=in_channels,  # 深度卷积的核心参数
            bias=False
        )

        # 点卷积部分
        self.pointwise_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )

        # 标准化和激活函数
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.scale_factor = scale_factor

    def forward(self, x):
        # 最近邻插值上采样
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='nearest')
        #可改为双线性插值
        #x = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=True)
        # 深度卷积
        x = self.depthwise_conv(x)
        # 点卷积
        x = self.pointwise_conv(x)
        # 批归一化和激活
        x = self.bn(x)
        x = self.relu(x)
        return x


class DilatedDownsample(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2, dilation=2):
        """
        使用空洞卷积结合步长实现下采样。
        Args:
            in_channels (int): 输入通道数
            out_channels (int): 输出通道数
            kernel_size (int): 卷积核大小
            stride (int): 步长
            dilation (int): 空洞率
        """
        super(DilatedDownsample, self).__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=dilation,  # 空洞卷积时，padding = dilation
            dilation=dilation,  # 使用空洞率
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


'''下采样方法'''


class MDC(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MDC, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 两遍卷积
        self.cv1 = Conv(in_channels, in_channels//2, 1, 1)
        self.cv2 = Conv(in_channels//2, in_channels//2, 3, 2, 1)
        self.cv3 = Conv(in_channels, out_channels, 1, 1)
        self.maxpool = nn.MaxPool2d(2, 2)
        self.dwcv1 = DepthwiseSeparableConv(in_channels//4, in_channels//4)

        self.bn1 = nn.BatchNorm2d(in_channels//2)
        self.bn2 = nn.BatchNorm2d(in_channels//2)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.silu = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.silu(self.bn1(self.cv1(x)))
        x2 = x
        channels = x.size(1)
        x1, x3 = torch.split(x, [channels // 2, channels // 2], dim=1)
        x1 = self.maxpool(x1)
        x2 = self.silu(self.bn2(self.cv2(x2)))
        x3 = self.dwcv1(x3)
      #  print(x1.size(), x2.size(), x3.size())
        x = torch.cat((x1, x2, x3), dim=1)
        x = self.silu(self.bn3(self.cv3(x)))

        return x
