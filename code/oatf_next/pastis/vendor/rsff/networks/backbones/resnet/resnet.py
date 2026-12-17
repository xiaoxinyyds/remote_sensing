import torch
import torch.nn as nn

# ============ 3x3 + 1x1 卷积模块 ============
def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)


# ============ 构建 GN 或 BN ============
def norm_layer(num_channels, use_gn=True):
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


# ============ 基础残差块（Bottleneck）============
class Bottleneck(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, drop_path_rate=0.0, use_gn=True):
        super().__init__()

        width = out_channels
        self.conv1 = conv3x3(in_channels, width, stride)
        self.bn1 = norm_layer(width, use_gn)

        self.conv2 = conv3x3(width, width)
        self.bn2 = norm_layer(width, use_gn)

        self.relu = nn.ReLU(inplace=True)
        if drop_path_rate > 0:
            from timm.layers import DropPath
            self.drop_path = DropPath(drop_path_rate)
        else:
            self.drop_path = nn.Identity()

        # shortcut 分支
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.downsample = nn.Sequential(
                conv1x1(in_channels, out_channels * self.expansion, stride),
                norm_layer(out_channels * self.expansion, use_gn)
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = identity + self.drop_path(out)
        out = self.relu(out)
        return out


# ============ 一个 Stage（多个 block 堆叠）============
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks, stride=2,
                 drop_path_rate=[0.1, 0.1, 0.1], use_gn=True):           ###drop_path_rate列表形式，长度等于block数
        super().__init__()

        layers = []
        drop_rates = drop_path_rate

        # 第一个 block 可能下采样
        layers.append(
            Bottleneck(in_channels, out_channels, stride=stride,
                       drop_path_rate=drop_rates[0], use_gn=use_gn)
        )

        # 其余 block 不改变分辨率
        for i in range(1, num_blocks):
            layers.append(
                Bottleneck(out_channels * Bottleneck.expansion, out_channels,
                           stride=1, drop_path_rate=drop_rates[i], use_gn=use_gn)
            )

        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x)


if __name__ == '__main__':
    # model = Reslittle(in_channels=64, out_channels=128, stride=2)                 ###stride=2 才做下采样 HW减半

    # 不下采样：输出仍然 H, W
    # model = ResBlock(in_channels=64, out_channels=128, num_blocks=3, stride=1)
    # 下采样：输出 H/2, W/2
    model = ResBlock(in_channels=64, out_channels=128, num_blocks=3, stride=2,drop_path_rate=[0.01, 0.02, 0.1],use_gn=True)

    input = torch.randn(1, 64, 32, 32)
    output = model(input)
    print(output.shape)
