import warnings
from os.path import split
import torch
import torch.nn as nn
import torch.nn.functional as F
from anyio import sleep
from pytorch_wavelets import DWTForward, DWTInverse
from mmcv.cnn import build_activation_layer
from mmengine.model import BaseModule
from numpy.matlib import identity
from torchvision.ops import MultiScaleRoIAlign, RoIAlign

from ultralytics.nn.modules.MyAttention import ECA
from ultralytics.nn.modules.MyHead import SEBlock
from ultralytics.nn.modules.block import PSABlock, C3, C2f

from ultralytics.nn.modules.conv import autopad, GhostConv
from ultralytics.nn.modules import Conv, Bottleneck, C2PSA, Concat
from ultralytics.nn.modules.MyConv import DepthwiseSeparableConv, WTConv2d

'''模块代码'''

import torch
import torch.nn as nn


class ConcatPro1(nn.Module):
    """Concatenate a list of tensors along a specified dimension."""

    def __init__(self, dimension=1):
        """Initialize with the dimension for concatenation."""
        super().__init__()
        self.d = dimension
        self.conv = nn.Conv2d(256, 128, 1)
        #self.conv1 = nn.Conv2d(384, 384, 1)

    def forward(self, x):
        """Forward pass for the ConcatPro module."""
        #for i, tensor in enumerate(x):
            #print(f'Tensor {i} shape:{tensor.shape}')
        if len(x) < 2:
            raise ValueError("Input list must contain at least two tensors.")
        x[0] = self.conv(x[0])
        # 计算第一个和第二个张量的差
        print(x[0].shape,x[1].shape)
        diff = x[1] - x[0]
        #print(f'Difference:{diff}')
        # 将差值与原始的三个张量拼接
        result = torch.cat([x[0], x[1], diff], dim=self.d)
        #result = self.conv1(result)
        print('concatpro1:',result.shape)
        return result

class ConcatPro2(nn.Module):
    """Concatenate a list of tensors along a specified dimension."""

    def __init__(self, dimension=1):
        """Initialize with the dimension for concatenation."""
        super().__init__()
        self.d = dimension
        #self.conv = nn.Conv2d(128, 256, 1)
        self.conv1 = nn.Conv2d(384, 256, 1)

    def forward(self, x):
        """Forward pass for the ConcatPro module."""
        #for i, tensor in enumerate(x):
            #print(f'Tensor {i} shape:{tensor.shape}')
        if len(x) < 2:
            raise ValueError("Input list must contain at least two tensors.")
        #x[1] = self.conv(x[1])
        # 计算第一个和第二个张量的差
        print(x[0].shape,x[1].shape)
        diff = x[1] - x[0]
        #print(f'Difference:{diff}')
        # 将差值与原始的三个张量拼接
        result = torch.cat([x[0], x[1], diff], dim=self.d)
        result = self.conv1(result)
        print(result.shape)
        return result


class C7(nn.Module):
    def __init__(self, c1, c2, n=1, e=0.5, g=1, shortcut=True):
        super(C7, self).__init__()
        # 将输入通道分为四部分
        assert c1 % 4 == 0, "输入通道数必须能被4整除"
        split_channels = c1 // 4
        #print(c1)
        #print("分割后的每部分通道数:", split_channels)  # 打印 split_channels 的值
        # 第一部分：不做任何操作
        self.part1_identity = nn.Identity()
        # 第二部分：注意力机制
        self.part2_attention = ECA(split_channels)
        # 第三部分：使用1x3和3x1卷积
        self.part3_conv1 = nn.Conv2d(split_channels, split_channels, kernel_size=(1, 3), stride=1, padding=(0, 1))
        self.part3_conv2 = nn.Conv2d(split_channels, split_channels, kernel_size=(3, 1), stride=1, padding=(1, 0))
        # 第四部分：普通卷积
        self.part4_conv = Conv(split_channels, split_channels)
        # 拼接操作
        self.concat = Concat()
    def forward(self, x):
        # 将输入张量 x 按通道分成四部分
        #print('c7:',x.shape)
        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)
        # 第一部分：不做任何操作
        x1 = self.part1_identity(x1)
        # 第二部分：应用注意力机制
        x2 = self.part2_attention(x2)
        # 第三部分：使用1x3和3x1卷积
        #print('yes')
        x3 = self.part3_conv1(x3)
        x3 = self.part3_conv2(x3)
        # 第四部分：普通卷积
        x4 = self.part4_conv(x4)
        # 将四部分拼接回来
        out = self.concat((x1, x2, x3, x4))
        return out

class C6(nn.Module):
    def __init__(self, c1, c2, n=1, e=0.5, g=1, shortcut=True):
        super().__init__()
        self.cv1 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, bias=False)
        self.cv2 = nn.Conv2d(c2, c1, kernel_size=3, stride=1, padding=1, bias=False)
        self.cv3 = nn.Conv2d(192, c2, kernel_size=3, stride=1, padding=1, bias=False)
        self.atten = ECA(c2)
        self.cat = Concat()

    def forward(self, x):
        identity = x
        x = self.cv1(x)
        x = self.atten(x)
        x1 = self.cv2(identity)
        x1 = self.atten(x1)
        x1 = self.cv2(x1)
        x = self.cat((x, x1))
        x = self.cat((x, identity))
        x = self.cv3(x)
        return x

class CBS(nn.Module):
    """卷积 + BatchNorm + SiLU 激活模块"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = Conv(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class C5(nn.Module):
    def __init__(self, c1, c2, n=1, e=0.5, g=1, shortcut=True):
        super().__init__()
        self.cv1 = Conv(c1, c2//2)
        self.cv2 = Conv(c1+c2//2, c2)
        self.cv3 = Conv(c2//2, c2)
        self.cbs1 = CBS(c1, c2//2, kernel_size=3, stride=1, padding=1)
        self.cbs2 = CBS(c1+c2//2, c2//2, kernel_size=3, stride=1, padding=1)
        self.attention = ECA(c2)
        self.cat = Concat()

    def forward(self, x):
        # 残差连接
        x0 = self.cv1(x)
        identity = x0
        x1 = self.cbs1(x0)
        x2 = self.cat((x0, x1))
        x2 = self.attention(x2)
        x1 = self.attention(x1)
        x3 = self.cat((x2, x1))
        x3 = self.cbs2(x3)
        x4 = self.cat((x3, x2))
        x = self.cv2(x4)
        identity = self.cv3(identity)
        return x + identity  # 残差连接




class C4CWT(nn.Module):
    """CSP Bottleneck with 2 convolutions and attention mechanism."""
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        # 设置输入输出通道数，计算中间通道数
        in_channels = c1
        out_channels = c2
        mid_channels = out_channels // 2  # 中间通道数可以是输出通道的一半
        # 第一部分：瓶颈层
        self.bottleneck1 = Bottleneck_WT(in_channels // 2, mid_channels)
        self.bottleneck2 = Bottleneck_WT(mid_channels, mid_channels)
        # 第二部分：卷积层，直接从输入生成中间通道
        self.conv1 = nn.Conv2d(in_channels // 2, mid_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        # 第三部分：最终拼接后的卷积
        self.conv2 = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 激活函数和注意力机制
        self.act = nn.SiLU(inplace=True)
        self.atten = ECA(mid_channels * 2)
        # 添加残差连接的开关（如果需要）

    def forward(self, x):
        # 将输入分为两部分
        x1, x2 = torch.chunk(x, 2, dim=1)  # 按通道分割
        # 第一部分经过两次瓶颈卷积
        x1 = self.bottleneck1(x1)
        x1 = self.atten(x1)  # 应用注意力机制
        x1 = self.bottleneck2(x1)
        # 第二部分经过一次卷积
        x2 = self.bn1(self.conv1(x2))
        x2 = self.act(x2)  # BatchNorm
        # 拼接两部分并再做一次卷积
        x = torch.cat((x1, x2), dim=1)  # 通道拼接
        x = self.atten(x)  # 再次应用注意力机制
        x = self.bn2(self.conv2(x))
        x = self.act(x)  # BatchNorm
        return x

class C4_3abba(nn.Module):
    """CSP Bottleneck with 2 convolutions and attention mechanism."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()

        # 根据传入的c1和c2参数设置in_channels和mid_channels
        in_channels = c1  # 假设输入通道数为c1
        out_channels = c2  # 假设输出通道数为c2
        mid_channels = out_channels // 2  # 假设中间通道是输出通道的一半
        # 第一部分：输入进入两次瓶颈层
        self.bottleneck1 = Bottleneck(in_channels // 2, mid_channels)
        self.bottleneck2 = Bottleneck(mid_channels, mid_channels)
        # 第二部分：另一部分输入直接进入一次卷积
        self.conv1 = nn.Conv2d(in_channels // 2, mid_channels, kernel_size=3, stride=1, padding=1)
        # BatchNorm层
        self.bn1 = nn.BatchNorm2d(mid_channels)
        # 最终拼接后的卷积
        self.conv2 = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=3, stride=1, padding=1)
        # BatchNorm层
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 激活函数和注意力机制
        self.act = nn.SiLU(inplace=True)
        self.atten = ECA(mid_channels * 2)

    def forward(self, x):
        # 将输入分为两部分
        x1, x2 = torch.chunk(x, 2, dim=1)  # 按通道分割
        # 第一部分经过两次瓶颈卷积
        x1 = self.atten(x1)  # 应用注意力机制
        x1 = self.bottleneck1(x1)
        x1 = self.bottleneck2(x1)
        # 第二部分经过一次卷积
        x2 = self.bn1(self.conv1(x2))
        x2 = self.act(x2)  # BatchNorm
        x2 = self.atten(x2)
        # 拼接两部分并再做一次卷积
        x = torch.cat((x1, x2), dim=1)  # 通道拼接
        x = self.atten(x)  # 再次应用注意力机制
        x = self.bn2(self.conv2(x))
        x = self.act(x)  # BatchNorm

        return x

class C4C_3ECA(nn.Module):
    """CSP Bottleneck with 2 convolutions and attention mechanism."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()

        # 根据传入的c1和c2参数设置in_channels和mid_channels
        in_channels = c1  # 假设输入通道数为c1
        out_channels = c2  # 假设输出通道数为c2
        mid_channels = out_channels // 2  # 假设中间通道是输出通道的一半
        # 第一部分：输入进入两次瓶颈层
        self.bottleneck1 = Bottleneck(in_channels // 2, mid_channels)
        self.bottleneck2 = Bottleneck(mid_channels, mid_channels)
        # 第二部分：另一部分输入直接进入一次卷积
        self.conv1 = nn.Conv2d(in_channels // 2, mid_channels, kernel_size=3, stride=1, padding=1)
        # BatchNorm层
        self.bn1 = nn.BatchNorm2d(mid_channels)
        # 最终拼接后的卷积
        self.conv2 = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=3, stride=1, padding=1)
        # BatchNorm层
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 激活函数和注意力机制
        self.act = nn.SiLU(inplace=True)
        self.atten = ECA(mid_channels * 2)

    def forward(self, x):
        # 将输入分为两部分
        x1, x2 = torch.chunk(x, 2, dim=1)  # 按通道分割
        # 第一部分经过两次瓶颈卷积
        x1 = self.bottleneck1(x1)
        x1 = self.atten(x1)  # 应用注意力机制
        x1 = self.bottleneck2(x1)
        # 第二部分经过一次卷积
        x2 = self.bn1(self.conv1(x2))
        x2 = self.act(x2)  # BatchNorm
        x2 = self.atten(x2)
        # 拼接两部分并再做一次卷积
        x = torch.cat((x1, x2), dim=1)  # 通道拼接
        x = self.atten(x)  # 再次应用注意力机制
        x = self.bn2(self.conv2(x))
        x = self.act(x)  # BatchNorm

        return x

class C4C(nn.Module):
    """CSP Bottleneck with 2 convolutions and attention mechanism."""
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        # 设置输入输出通道数，计算中间通道数
        in_channels = c1
        out_channels = c2
        mid_channels = out_channels // 2  # 中间通道数可以是输出通道的一半
        # 第一部分：瓶颈层
        self.bottleneck1 = Bottleneck(in_channels // 2, mid_channels)
        self.bottleneck2 = Bottleneck(mid_channels, mid_channels)
        # 第二部分：卷积层，直接从输入生成中间通道
        self.conv1 = nn.Conv2d(in_channels // 2, mid_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        # 第三部分：最终拼接后的卷积
        self.conv2 = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 激活函数和注意力机制
        self.act = nn.SiLU(inplace=True)
        self.atten = ECA(mid_channels * 2)
        # 添加残差连接的开关（如果需要）


    def forward(self, x):
        # 将输入分为两部分
        x1, x2 = torch.chunk(x, 2, dim=1)  # 按通道分割
        # 第一部分经过两次瓶颈卷积
        x1 = self.bottleneck1(x1)
        x1 = self.atten(x1)  # 应用注意力机制
        x1 = self.bottleneck2(x1)
        # 第二部分经过一次卷积
        x2 = self.bn1(self.conv1(x2))
        x2 = self.act(x2)  # BatchNorm
        # 拼接两部分并再做一次卷积
        x = torch.cat((x1, x2), dim=1)  # 通道拼接
        x = self.atten(x)  # 再次应用注意力机制
        x = self.bn2(self.conv2(x))
        x = self.act(x)  # BatchNorm
        return x

# 修改后的 C4 模块
class C4C_DW(nn.Module):
    """CSP Bottleneck with 2 convolutions and attention mechanism."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super(C4C_DW, self).__init__()

        # 根据传入的c1和c2参数设置in_channels和mid_channels
        in_channels = c1  # 假设输入通道数为c1
        out_channels = c2  # 假设输出通道数为c2
        mid_channels = out_channels // 2  # 假设中间通道是输出通道的四分之一（减少参数量）

        # 第一部分：输入进入两次瓶颈层
        self.bottleneck1 = Bottleneck_DW(in_channels // 2, mid_channels)
        self.bottleneck2 = Bottleneck_DW(mid_channels, mid_channels)

        # 第二部分：另一部分输入直接进入一次卷积
        self.conv1 = nn.Conv2d(in_channels // 2, mid_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)

        # 最终拼接后的卷积
        self.conv2 = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 激活函数和注意力机制
        self.act = nn.SiLU(inplace=True)
        self.atten = ECA(mid_channels * 2)

    def forward(self, x):
        # 将输入分为两部分
        x1, x2 = torch.chunk(x, 2, dim=1)  # 按通道分割
        # 第一部分经过两次瓶颈卷积
        x1 = self.bottleneck1(x1)
        x1 = self.atten(x1)  # 应用注意力机制
        x1 = self.bottleneck2(x1)
        # 第二部分经过一次卷积
        x2 = self.bn1(self.conv1(x2))
        x2 = self.act(x2)  # BatchNorm
        # 拼接两部分并再做一次卷积
        x = torch.cat((x1, x2), dim=1)  # 通道拼接
        x = self.atten(x)  # 再次应用注意力机制
        x = self.bn2(self.conv2(x))
        x = self.act(x)  # BatchNorm

        return x

class C4(nn.Module):
    """CSP Bottleneck with 2 convolutions and attention mechanism."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()

        # 根据传入的c1和c2参数设置in_channels和mid_channels
        in_channels = c1  # 假设输入通道数为c1
        out_channels = c2  # 假设输出通道数为c2
        mid_channels = out_channels // 2  # 假设中间通道是输出通道的一半
        # 第一部分：输入进入两次瓶颈层
        self.bottleneck1 = Bottleneck(in_channels // 2, mid_channels)
        self.bottleneck2 = Bottleneck(mid_channels, mid_channels)
        # 第二部分：另一部分输入直接进入一次卷积
        self.conv1 = nn.Conv2d(in_channels // 2, mid_channels, kernel_size=3, stride=1, padding=1)
        # BatchNorm层
        self.bn1 = nn.BatchNorm2d(mid_channels)
        # 最终拼接后的卷积
        self.conv2 = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=3, stride=1, padding=1)
        # BatchNorm层
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 激活函数和注意力机制
        self.act = nn.SiLU(inplace=True)
        self.atten = ECA(mid_channels * 2)


    def forward(self, x):
        # 将输入分为两部分
        x1, x2 = torch.chunk(x, 2, dim=1)  # 按通道分割
        # 第一部分经过两次瓶颈卷积
        x1 = self.bottleneck1(x1)
        x1 = self.atten(x1)  # 应用注意力机制
        x1 = self.bottleneck2(x1)
        # 第二部分经过一次卷积
        x2 = self.act(self.conv1(x2))
        x2 = self.bn1(x2)  # BatchNorm
        # 拼接两部分并再做一次卷积
        x = torch.cat((x1, x2), dim=1)  # 通道拼接
        x = self.atten(x)  # 再次应用注意力机制
        x = self.act(self.conv2(x))
        x = self.bn2(x)  # BatchNorm

        return x

class C4f(nn.Module):
    """CSP Bottleneck with 2 convolutions and attention mechanism."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()

        # 根据传入的c1和c2参数设置in_channels和mid_channels
        in_channels = c1  # 假设输入通道数为c1
        out_channels = c2  # 假设输出通道数为c2
        mid_channels = out_channels // 4  # 假设中间通道是输出通道的一半
        # 第一部分：输入进入两次瓶颈层
        self.bottleneck1 = Bottleneck(in_channels // 2, mid_channels)
        self.bottleneck2 = Bottleneck(mid_channels, mid_channels)
        # 第二部分：另一部分输入直接进入一次卷积
        self.conv1 = nn.Conv2d(in_channels // 2, mid_channels, kernel_size=1, stride=1, padding=0)
        # BatchNorm层
        self.bn1 = nn.BatchNorm2d(mid_channels)
        # 最终拼接后的卷积
        self.conv2 = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=1, stride=1, padding=0)
        # BatchNorm层
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 激活函数和注意力机制
        self.act = nn.SiLU(inplace=True)
        self.atten = ECA(mid_channels * 2)

    def forward(self, x):
        # 将输入分为两部分
        x1, x2 = torch.chunk(x, 2, dim=1)  # 按通道分割
        # 第一部分经过两次瓶颈卷积
        x1 = self.bottleneck1(x1)
        x1 = self.atten(x1)  # 应用注意力机制
        x1 = self.bottleneck2(x1)
        # 第二部分经过一次卷积
        x2 = self.act(self.conv1(x2))
        x2 = self.bn1(x2)  # BatchNorm
        # 拼接两部分并再做一次卷积
        x = torch.cat((x1, x2), dim=1)  # 通道拼接
        x = self.atten(x)  # 再次应用注意力机制
        x = self.act(self.conv2(x))
        x = self.bn2(x)  # BatchNorm

        return x


class C3k_WT(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck_WT(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


# 在c3k=True时，使用Bottleneck_WT特征融合，为false的时候我们使用普通的Bottleneck提取特征
class C3k2_WT(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k_WT(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )

class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))






'''Bottleneck代码'''


class Bottleneck_WT(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = WTConv2d(c_, c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

# 1x1 卷积瓶颈层
class Bottleneck_DW(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Bottleneck_DW, self).__init__()
        mid_channels = in_channels // 2  # 假设中间通道数为输入通道数的一半
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = DepthwiseSeparableConv(mid_channels, out_channels, kernel_size=3, stride=1, padding=1)
        #self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        #self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = self.bn2(self.conv2(x))
        #x = self.bn3(self.conv3(x))
        return x

class BottleneckPro(nn.Module):
    """改进的瓶颈层"""

    def __init__(self, c1, c2, shortcut=True, e=0.5):
        super(BottleneckPro, self).__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = DepthwiseSeparableConv(c1, c_)
        self.se = SEBlock(c_)
        self.cv2 = DepthwiseSeparableConv(c_, c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        identity = x  # 保留输入用于快捷连接
        x = self.cv1(x)  # 第一个卷积层
        x = self.se(x)  # Squeeze-and-Excitation模块
        x = self.cv2(x)  # 第二个卷积层
        if self.add:  # 如果使用快捷连接
            x += identity
        #print('prox:',x.shape)
        return x





