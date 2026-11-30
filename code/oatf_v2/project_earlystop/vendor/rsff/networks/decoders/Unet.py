import torch
import torch.nn as nn
import torch.nn.functional as F

def norm_layer(num_channels, use_gn=True):
    """生成 BatchNorm 或 GroupNorm 层"""
    if not use_gn:
        return nn.BatchNorm2d(num_channels)
    else:
        # 自适应分组数
        if num_channels >= 1024:
            num_groups = 64
        elif num_channels >= 256:
            num_groups = 32
        elif num_channels >= 64:
            num_groups = 16
        elif num_channels >= 32:
            num_groups = 8
        elif num_channels >= 16:
            num_groups = 4
        else:
            num_groups = 1  # 非常小的通道数时不分组，等同于 LayerNorm
        return nn.GroupNorm(num_groups, num_channels)


class Upsample(nn.Module):
    def __init__(self, mode, channels=None):
        super(Upsample, self).__init__()
        self.interp = nn.functional.interpolate

        if mode == 'bilinear':
            self.align_corners = False
        else:
            self.align_corners = None

        if 'learned-3x3' in mode:
            # mimic a bilinear interpolation by nearest neigbor upscaling and
            # a following 3x3 conv. Only works as supposed when the
            # feature maps are upscaled by a factor 2.

            if mode == 'learned-3x3':
                self.pad = nn.ReplicationPad2d((1, 1, 1, 1))
                self.conv = nn.Conv2d(channels, channels, groups=channels,
                                      kernel_size=3, padding=0)
            elif mode == 'learned-3x3-zeropad':
                self.pad = nn.Identity()
                self.conv = nn.Conv2d(channels, channels, groups=channels,
                                      kernel_size=3, padding=1)

            # kernel that mimics bilinear interpolation
            w = torch.tensor([[[
                [0.0625, 0.1250, 0.0625],
                [0.1250, 0.2500, 0.1250],
                [0.0625, 0.1250, 0.0625]
            ]]])

            self.conv.weight = torch.nn.Parameter(torch.cat([w] * channels))

            # set bias to zero
            with torch.no_grad():
                self.conv.bias.zero_()

            self.mode = 'nearest'
        else:
            # define pad and conv just to make the forward function simpler
            self.pad = nn.Identity()
            self.conv = nn.Identity()
            self.mode = mode

    def forward(self, x):
        size = (int(x.shape[2]*2), int(x.shape[3]*2))
        x = self.interp(x, size, mode=self.mode,
                        align_corners=self.align_corners)
        x = self.pad(x)
        x = self.conv(x)
        return x


class Decoder(nn.Module):          ###最优精度模型 权重名字
    def __init__(self, in_channels, use_gn=True, mode='learned-3x3-zeropad',stages=4):       #####['nearest', 'bilinear', 'learned-3x3','learned-3x3-zeropad'],
        """
        初始化解码器
        Args:
            in_channels: 编码器输出的通道数列表 [enc1, enc2, enc3, enc4]
            use_gn: 是否使用 GroupNorm，默认使用 GN
        """
        super(Decoder, self).__init__()

        self.use_gn = use_gn

        # 解码器的每一层都会包括一个上采样层 + 拼接 + 3x3卷积层
        self.upconv1 = self._conv_block(in_channels[3], in_channels[2], in_channels[2])
        self.upconv2 = self._conv_block(in_channels[2], in_channels[1], in_channels[1])
        self.upconv3 = self._conv_block(in_channels[1], in_channels[0], in_channels[0])
        self.upsample1 = Upsample(mode, in_channels[3])
        self.upsample2 = Upsample(mode, in_channels[2])
        self.upsample3 = Upsample(mode, in_channels[1])

    def _conv_block(self, in_channels, skip_channels, out_channels):
        """构建卷积模块：上采样 + 拼接 + 3x3卷积"""
        block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, in_channels, kernel_size=3, padding=1),
            norm_layer(in_channels, use_gn=self.use_gn),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            norm_layer(out_channels, use_gn=self.use_gn),
            nn.ReLU(inplace=True)
        )
        return block

    def forward(self, x):
        """
        前向传播
        Args:
            enc1, enc2, enc3, enc4: 编码器输出的特征图（尺寸逐渐减小）
        Returns:
            out4, out3, out2, out1: 对应阶段的输出
        """
        enc1, enc2, enc3, enc4 = x
        out4 = enc4
        # 第一层上采样
        # x = F.interpolate(enc4, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.upsample1(enc4)
        x = torch.cat([x, enc3], dim=1)  # 与 enc3 拼接
        x = self.upconv1(x)  # Up + conv
        out3 = x
        # x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.upsample2(x)
        x = torch.cat([x, enc2], dim=1)  # 与 enc3 拼接
        x = self.upconv2(x)  # Up + conv
        out2 = x
        # x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.upsample3(x)
        x = torch.cat([x, enc1], dim=1)
        x = self.upconv3(x)   # Up + conv
        out1 = x

        return out4, out3, out2, out1


class Decoder2(nn.Module):
    def __init__(self, in_channels, use_gn=True, mode='learned-3x3-zeropad', stages=4):
        """
        支持任意 stages 的解码器
        Args:
            in_channels: 编码器输出的通道数列表，长度必须等于 stages
                         例如 stages=4 时: [c1, c2, c3, c4]（从浅到深）
            stages: 编码器/解码器阶段数（2,3,4,5...均可）
        """
        super(Decoder2, self).__init__()

        if len(in_channels) != stages:
            raise ValueError(f"in_channels length ({len(in_channels)}) must equal stages ({stages})")

        self.stages = stages
        self.use_gn = use_gn

        # 创建 stages-1 个上采样模块和卷积模块
        self.upsamples = nn.ModuleList()
        self.upconvs = nn.ModuleList()

        # 从最深层开始，逐层向上
        for i in range(stages - 1):
            in_ch = in_channels[stages - 1 - i]  # 当前层的通道数
            skip_ch = in_channels[stages - 2 - i]  # skip connection 的通道数
            out_ch = in_channels[stages - 2 - i]  # 输出通道数（通常和 skip 一致）

            self.upsamples.append(Upsample(mode, in_ch))
            self.upconvs.append(self._conv_block(in_ch, skip_ch, out_ch))

    def _conv_block(self, in_channels, skip_channels, out_channels):
        """卷积块：Concat 后两次 3x3 卷积"""
        block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, in_channels, kernel_size=3, padding=1),
            norm_layer(in_channels, use_gn=self.use_gn),  # 假设你已经定义了 norm_layer
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            norm_layer(out_channels, use_gn=self.use_gn),
            nn.ReLU(inplace=True)
        )
        return block

    def forward(self, x):
        """
        x: list of encoder features [enc1, enc2, ..., enc_stages]
           其中 enc1 是最浅层（分辨率最高），enc_stages 是最深层
        """
        if len(x) != self.stages:
            raise ValueError(f"Input features length must be equal to stages ({self.stages})")

        # 从最深层开始
        out = x[-1]  # 当前最深特征
        outputs = [out]  # 保存每个阶段的输出（从深到浅）

        # 逐层上采样 + skip connection
        for i in range(self.stages - 1):
            # 上采样
            out = self.upsamples[i](out)

            # 与对应 encoder 的 skip 特征拼接
            skip = x[self.stages - 2 - i]
            out = torch.cat([out, skip], dim=1)

            # 卷积融合
            out = self.upconvs[i](out)

            outputs.append(out)

        # 返回从深到浅的特征：out_stages, out_{stages-1}, ..., out1
        return tuple(outputs)  # 或者直接 return outputs[::-1]


if __name__ == '__main__':
    # # 假设 enc1, enc2, enc3, enc4 是从编码器获取的四个输出（形状逐渐减小）
    # enc1 = torch.randn(1, 64, 64, 64)  # 示例：B=1, C=64, H=W=64
    # enc2 = torch.randn(1, 128, 32, 32)  # 示例：B=1, C=128, H=W=32
    # enc3 = torch.randn(1, 256, 16, 16)  # 示例：B=1, C=256, H=W=16
    # enc4 = torch.randn(1, 512, 8, 8)  # 示例：B=1, C=512, H=W=8
    #
    # # 初始化解码器
    # decoder = Decoder(in_channels=[64, 128, 256, 512], use_gn=True, mode='learned-3x3-zeropad')
    # x = (enc1, enc2, enc3, enc4)
    #
    # # 前向传播
    # out4, out3, out2, out1 = decoder(x)
    #
    # # 输出形状
    # print(out4.shape, out3.shape, out2.shape, out1.shape)

    # 假设 enc1, enc2, enc3 是从编码器获取的四个输出（形状逐渐减小）
    enc1 = torch.randn(1, 64, 64, 64)  # 示例：B=1, C=64, H=W=64
    enc2 = torch.randn(1, 128, 32, 32)  # 示例：B=1, C=128, H=W=32
    enc3 = torch.randn(1, 256, 16, 16)  # 示例：B=1, C=256, H=W=16

    # 初始化解码器
    decoder = Decoder2(in_channels=[64, 128, 256], use_gn=True, mode='learned-3x3-zeropad',stages=3)
    x = (enc1, enc2, enc3)

    # 前向传播
    out3, out2, out1 = decoder(x)

    # 输出形状
    print(out3.shape, out2.shape, out1.shape)