import copy
import math

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from torch.functional import F
from torch.nn.init import constant_, xavier_uniform_
#from mmcv.cnn import ConvModule

from ultralytics.utils.tal import TORCH_1_10, dist2bbox, dist2rbox, make_anchors
from .MyAttention import ECA

from .block import DFL, BNContrastiveHead, ContrastiveHead, Proto
from .conv import Conv, DWConv
from .MyConv import DynamicConv
from .transformer import MLP, DeformableTransformerDecoder, DeformableTransformerDecoderLayer

__all__ = "MyDetect",

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        """
        初始化SEBlock
        :param channels: 输入特征图的通道数
        :param reduction: 通道压缩的倍数，默认值为16
        """
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 压缩通道
            nn.ReLU(inplace=True),  # 激活函数
            nn.Linear(channels // reduction, channels, bias=False),  # 恢复通道
            nn.Sigmoid()  # 输出权重范围在[0,1]
        )

    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，形状为 [batch_size, channels, height, width]
        :return: 加权后的张量
        """
        b, c, _, _ = x.size()  # 获取批量大小和通道数
        y = self.avg_pool(x).view(b, c)  # 全局平均池化后展平
        y = self.fc(y).view(b, c, 1, 1)  # 通过全连接层并调整形状
        return x * y.expand_as(x)  # 对原始输入按权重加权后返回

class ResidualSequential(nn.Module):
    def __init__(self, in_channels, out_channels, use_attention=False):
        super(ResidualSequential, self).__init__()
        self.conv1 = Conv(in_channels, out_channels, 3)
        self.conv2 = Conv(out_channels, out_channels, 3)
        #self.attention = ECA(out_channels) if use_attention else nn.Identity()
        self.attention = SEBlock(out_channels) if use_attention else nn.Identity()
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        shortcut = self.shortcut(x)  # 残差分支
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attention(x)
        #x = self.conv3(x)
        return x + shortcut  # 残差连接


class DWResidualSequential(nn.Module):
    def __init__(self, in_channels, out_channels, use_attention=True):
        super(DWResidualSequential, self).__init__()
        # 深度可分离卷积 -> 标准卷积 -> SEBlock -> 卷积
        self.dwconv1 = DWConv(in_channels, in_channels, 3)  # Depthwise convolution
        self.conv1 = Conv(in_channels, out_channels, 1)  # Pointwise convolution (1x1 Conv)
        self.dwconv2 = DWConv(out_channels, out_channels, 3)  # Depthwise convolution
        self.conv2 = Conv(out_channels, out_channels, 1)  # Pointwise convolution
        self.eca = ECA(out_channels) if use_attention else nn.Identity()  # SEBlock (optional)
        #self.seblock = SEBlock(out_channels) if use_attention else nn.Identity()  # SEBlock (optional)
        self.final_conv = nn.Conv2d(out_channels, out_channels, 1)  # Final convolution to adjust output channels
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )
    def forward(self, x):
        shortcut = self.shortcut(x)  # 残差分支
        # 第一组卷积
        x = self.dwconv1(x)
        x = self.conv1(x)
        # 第二组卷积
        x = self.dwconv2(x)
        x = self.conv2(x)
        # 添加SEBlock（如果启用）
        x = self.eca(x)
        # 最终卷积
        #x = self.final_conv(x)
        # 残差连接
        x = x + shortcut  # 残差连接
        return x

class DWResidualSequentialPro(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DWResidualSequentialPro, self).__init__()
        # 深度可分离卷积 -> 标准卷积 -> SEBlock -> 卷积
        self.conv = Conv(in_channels, out_channels, 3)
        self.dwconv1 = DWConv(in_channels, in_channels, 3)  # Depthwise convolution
        self.conv1 = Conv(in_channels, out_channels, 1)  # Pointwise convolution (1x1 Conv)
        self.dwconv2 = DWConv(out_channels, out_channels, 3)  # Depthwise convolution
        self.conv2 = Conv(out_channels, out_channels, 1)  # Pointwise convolution
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.eca = ECA(out_channels)# SEBlock (optional)
        #self.seblock = SEBlock(out_channels) if use_attention else nn.Identity()  # SEBlock (optional)
        self.final_conv = nn.Conv2d(out_channels, out_channels, 1)  # Final convolution to adjust output channels
    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=1)  # 按通道分割
        shortcut = self.shortcut(x2)  # 残差分支
        shortcut = self.conv(shortcut)
        shortcut = self.bn1(shortcut)
        shortcut = self.act(shortcut)
        shortcut = self.eca(shortcut)
        # 第一组卷积
        x1 = self.dwconv1(x1)
        x1 = self.conv1(x1)
        x1 = self.eca(x1)
        # 第二组卷积
        x1 = self.dwconv2(x1)
        x1 = self.conv2(x1)
        # 添加SEBlock（如果启用）
        #x1 = self.eca(x1)
        # 最终卷积
        #x = self.final_conv(x)
        # 残差连接
        #x = x1 + shortcut  # 残差连接
        x = torch.cat((x1, shortcut), dim=1)
        x = self.eca(x)
        return x


class MyDetect(nn.Module):
    """YOLO Detect head for detection models."""

    dynamic = False  # force grid reconstruction
    export = False  # export mode
    end2end = False  # end2end
    max_det = 300  # max_det
    shape = None
    anchors = torch.empty(0)  # init
    strides = torch.empty(0)  # init
    legacy = False  # backward compatibility for v3/v5/v8/v9 models

    def __init__(self, nc=80, ch=()):
        """Initializes the YOLO detection layer with specified number of classes and channels."""
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels (ch[0] // 16 to scale 4/8/12/16/20 for n/s/m/l/x)
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        self.stride = torch.zeros(self.nl)  # strides computed during build
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))  # channels
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                DWResidualSequentialPro(x, c2),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            ) for x in ch
        )
        self.cv3 = (
            nn.ModuleList(
                nn.Sequential(
                    ResidualSequential(x, c3),
                    # Conv(x, c3, 3),
                    # Conv(c3, c3, 3),
                    # SEBlock(c3),# 替换为 ECAModule(c2)
                    nn.Conv2d(c3, self.nc, 1)

                ) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    DWResidualSequentialPro(x, c3),
                    # nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    # nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    # SEBlock(c3),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        )
        '''self.cv2 = nn.ModuleList(
            nn.Sequential(
                DWResidualSequential(x, c2),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
                #Conv(x, c2, 3),
                #Conv(c2, c2, 3),
                #SEBlock(c2),# 替换为 ECAModule(c2)
                #nn.Conv2d(c2, 4 * self.reg_max, 1),

            ) for x in ch
        )
        self.cv3 = (
            nn.ModuleList(
                nn.Sequential(
                    ResidualSequential(x, c3),
                    #Conv(x, c3, 3),
                    #Conv(c3, c3, 3),
                    #SEBlock(c3),# 替换为 ECAModule(c2)
                    nn.Conv2d(c3, self.nc, 1)

                ) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    DWResidualSequential(x, c3),
                    #nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    #nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    #SEBlock(c3),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        )'''
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        if self.end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        if self.end2end:
            return self.forward_end2end(x)

        for i in range(self.nl):
            #x[i] =
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:  # Training path
            return x
        y = self._inference(x)
        return y if self.export else (y, x)

    def forward_end2end(self, x):
        """
        Performs forward pass of the v10Detect module.

        Args:
            x (tensor): Input tensor.

        Returns:
            (dict, tensor): If not in training mode, returns a dictionary containing the outputs of both one2many and one2one detections.
                           If in training mode, returns a dictionary containing the outputs of one2many and one2one detections separately.
        """
        x_detach = [xi.detach() for xi in x]
        one2one = [
            torch.cat((self.one2one_cv2[i](x_detach[i]), self.one2one_cv3[i](x_detach[i])), 1) for i in range(self.nl)
        ]
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:  # Training path
            return {"one2many": x, "one2one": one2one}

        y = self._inference(one2one)
        y = self.postprocess(y.permute(0, 2, 1), self.max_det, self.nc)
        return y if self.export else (y, {"one2many": x, "one2one": one2one})

    def _inference(self, x):
        """Decode predicted bounding boxes and class probabilities based on multiple-level feature maps."""
        # Inference path
        shape = x[0].shape  # BCHW
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        if self.export and self.format in {"saved_model", "pb", "tflite", "edgetpu", "tfjs"}:  # avoid TF FlexSplitV ops
            box = x_cat[:, : self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4:]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)

        if self.export and self.format in {"tflite", "edgetpu"}:
            # Precompute normalization factor to increase numerical stability
            # See https://github.com/ultralytics/ultralytics/issues/7371
            grid_h = shape[2]
            grid_w = shape[3]
            grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            dbox = self.decode_bboxes(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2])
        else:
            dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides

        return torch.cat((dbox, cls.sigmoid()), 1)

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.cv2, m.cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)
        if self.end2end:
            for a, b, s in zip(m.one2one_cv2, m.one2one_cv3, m.stride):  # from
                a[-1].bias.data[:] = 1.0  # box
                b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)

    def decode_bboxes(self, bboxes, anchors):
        """Decode bounding boxes."""
        return dist2bbox(bboxes, anchors, xywh=not self.end2end, dim=1)

    @staticmethod
    def postprocess(preds: torch.Tensor, max_det: int, nc: int = 80):
        """
        Post-processes YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc) with last dimension
                format [x, y, w, h, class_probs].
            max_det (int): Maximum detections per image.
            nc (int, optional): Number of classes. Default: 80.

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6) and last
                dimension format [x, y, w, h, max_class_prob, class_index].
        """
        batch_size, anchors, _ = preds.shape  # i.e. shape(16,8400,84)
        boxes, scores = preds.split([4, nc], dim=-1)
        index = scores.amax(dim=-1).topk(min(max_det, anchors))[1].unsqueeze(-1)
        boxes = boxes.gather(dim=1, index=index.repeat(1, 1, 4))
        scores = scores.gather(dim=1, index=index.repeat(1, 1, nc))
        scores, index = scores.flatten(1).topk(min(max_det, anchors))
        i = torch.arange(batch_size)[..., None]  # batch indices
        return torch.cat([boxes[i, index // nc], scores[..., None], (index % nc)[..., None].float()], dim=-1)


class DCK(nn.Module):
    def __init__(self, channels,
                 num_layers=1,
                 kernel_size=7,
                 group_channels=16,
                 reduction_ratio=4):
        super(DCK, self).__init__()
        self.kernel_size = kernel_size
        self.channels = channels
        self.num_layers = num_layers
        self.group_channels = group_channels
        self.reduction_ratio = reduction_ratio
        self.groups = self.channels // self.group_channels

        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()

        for _ in range(num_layers):
            self.convs1.append(ConvModule(
                in_channels=channels,
                out_channels=channels // reduction_ratio,
                kernel_size=1,
                conv_cfg=None,
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type='ReLU')
                ))
            self.convs2.append(nn.Conv2d(
                in_channels=channels // reduction_ratio,
                out_channels=self.groups * self.kernel_size * self.kernel_size,
                kernel_size=1,
                stride=1,
                bias=False))

        self.padding = (kernel_size - 1) // 2

    def forward(self, feature_map, guide_map):
        b, c, h, w = feature_map.size()
        gc = self.group_channels
        g = self.groups
        n = self.kernel_size * self.kernel_size
        for i in range(self.num_layers):
            # 生成动态卷积核
            dynamic_filters = self.convs2[i](self.convs1[i](guide_map))
            # dynamic_filters 形状: (b, g * n, h, w)
            dynamic_filters = dynamic_filters.view(b, g, n, h, w)
            dynamic_filters = dynamic_filters.permute(0, 3, 4, 1, 2)  # 形状: (b, h, w, g, n)

            # 提取输入特征图的拼块
            input_patches = F.unfold(feature_map, kernel_size=self.kernel_size, padding=self.padding)  # (b, c * n, h * w)
            input_patches = input_patches.view(b, c, n, h, w)  # (b, c, n, h, w)
            input_patches = input_patches.view(b, g, gc, n, h, w)  # (b, g, gc, n, h, w)
            input_patches = input_patches.permute(0, 4, 5, 1, 3, 2)  # 形状: (b, h, w, g, n, gc)

            # 计算输出
            out = torch.einsum('bhwgnc,bhwgn->bhwgc', input_patches, dynamic_filters)
            out = out.permute(0, 3, 4, 1, 2).contiguous()  # 形状: (b, g, gc, h, w)
            out = out.view(b, c, h, w)

            # 残差连接
            feature_map = out + feature_map
        return feature_map