import torch
import torch.nn as nn

# 假设Conv和Bottleneck类已经定义好
class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2)

    def forward(self, x):
        return self.conv(x)

class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, shortcut=True, groups=1, k=((1, 1), (3, 3)), e=1.0):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=k[0], padding=k[0][0] // 2)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=k[1], padding=k[1][0] // 2)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = shortcut

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.shortcut:
            out = out + x
        return out

class C3(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1, 1)  # 1x1卷积
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

# 计算参数量
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    return total_params

# 计算FLOPs
def count_flops(model, input_tensor):
    total_flops = 0
    def conv_flops(layer, input_tensor):
        batch_size, in_channels, in_height, in_width = input_tensor.shape
        out_channels = layer.conv.out_channels
        kernel_size = layer.conv.kernel_size[0]
        stride = layer.conv.stride[0]
        out_height = (in_height - kernel_size) // stride + 1
        out_width = (in_width - kernel_size) // stride + 1
        flops = batch_size * out_height * out_width * in_channels * kernel_size * kernel_size * out_channels
        return flops

    def bottleneck_flops(layer, input_tensor):
        out = layer.conv1(input_tensor)
        flops1 = conv_flops(layer, input_tensor)
        out = layer.conv2(out)
        flops2 = conv_flops(layer, out)
        return flops1 + flops2

    # 计算每一层的FLOPs
    for layer in model.children():
        if isinstance(layer, Conv):
            total_flops += conv_flops(layer, input_tensor)
        elif isinstance(layer, Bottleneck):
            total_flops += bottleneck_flops(layer, input_tensor)

    return total_flops

# 假设输入尺寸为(1, 3, 64, 64)的RGB图像
input_tensor = torch.randn(1, 3, 64, 64)
model = C3(3, 64)

# 计算参数量
params = count_parameters(model)
print(f"Total parameters: {params}")

# 计算FLOPs
flops = count_flops(model, input_tensor)
print(f"Total FLOPs: {flops}")
