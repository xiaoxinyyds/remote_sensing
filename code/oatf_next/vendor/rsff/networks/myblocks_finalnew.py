import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
import math
from functools import partial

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


###-----------------------------------------------卷积注意调和模块CARM-----------------------------------------------
# -------------------- 通道注意力 --------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=1):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        # self.relu = nn.LeakyReLU(inplace=True)
        self.fc2   = nn.Conv2d(channels // reduction, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):                     ##共享权重
        # 全局平均池化和最大池化 (B, C, H, W) -> (B, C, 1, 1)
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

# -------------------- 时间注意力 --------------------
class TemporalAttention(nn.Module):
    def __init__(self, time_step, reduction=1):                ###   看时间长度多少
        super(TemporalAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(time_step, time_step // reduction, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        # self.relu = nn.LeakyReLU(inplace=True)
        self.fc2   = nn.Conv2d(time_step // reduction, time_step, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):                           ##共享权重
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


# ####-------------------------------1*1 Conv 空间注意力-------------------------------
# class SpatialAttention(nn.Module):
#     def __init__(self, channels, reduction=1,size=None):
#         super(SpatialAttention, self).__init__()
#         self.dim = channels
#         self.mlp = nn.Sequential(
#             nn.Conv2d(self.dim * 2, self.dim // reduction, kernel_size=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(self.dim // reduction, 2, kernel_size=1),
#             nn.Sigmoid())
#
#     def forward(self, x):
#         x1, x2 = torch.chunk(x, 2, dim=-1)
#         x = torch.cat((x1, x2), dim=1)  # B 2C H W
#         out = self.mlp(x)  # B*T 2 H W
#         return out


## -------------------- 空间注意力 (avg + max + std) --------------------  #注意B,3,H,2W 要变形为 B,6,H,W
class SpatialAttention(nn.Module):
    def __init__(self,channels, size=None):
        super(SpatialAttention, self).__init__()
        H, W = size, size                  ###若H W不同则需要单独设置，本研究H=W
        # 宽方向卷积（跨越整个宽度）
        self.conv_w = nn.Conv2d(6, 2, kernel_size=(1, W), stride=1, padding=0)
        # 高方向卷积（跨越整个高度）
        self.conv_h = nn.Conv2d(6, 2, kernel_size=(H, 1), stride=1, padding=0)
        # 最终融合
        self.conv_fuse = nn.Conv2d(4, 2, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # (B, C, H, 2W) -> (B, 1, H, 2W)
        avg_out = torch.mean(x, dim=1, keepdim=True)          # [B,1,H,2W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)        # [B,1,H,2W]
        std_out = torch.std(x, dim=1, keepdim=True, unbiased=False)  # [B,1,H,2W]
        # 拼接 [B, 3, H, 2W]
        out = torch.cat([avg_out, max_out, std_out], dim=1)
        out1, out2 = torch.chunk(out, 2, dim=-1)     # 各 (B, 3, H, W)  # 用 chunk 沿最后一维拆分两路
        out = torch.cat([out1, out2], dim=1)   ## [B, 6, H, W]

        # 宽方向融合
        x_w = torch.cat((out, out[:, :, :, :-1]), dim=3)  # (B,6,H,2W-1)
        x_w = self.conv_w(x_w)  # (B,2,H,W)

        # 高方向融合
        x_h = torch.cat((out, out[:, :, :-1, :]), dim=2)  # (B,6,2H-1,W)
        x_h = self.conv_h(x_h)  # (B,2,H,W)

        # 融合两方向
        x_fuse = torch.cat([x_w, x_h], dim=1)  # (B,4,H,W)
        out = self.conv_fuse(x_fuse)  # (B,2,H,W)

        return self.sigmoid(out)


# ## --------------------7*7卷积 空间注意力 (avg + max + std) -----------------------------
# class SpatialAttention(nn.Module):
#     def __init__(self, channels, kernel_size=7, size=None):
#         super(SpatialAttention, self).__init__()
#         # 输入通道数改为3 (avg, max, std)
#         # self.conv1 = nn.Conv2d(3, 3, kernel_size=1, bias=False)
#         # self.relu = nn.ReLU(inplace=True)
#         self.conv = nn.Conv2d(3*2, 2, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)  ## *2 因为有两个输入
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         # (B, C, H, 2W) -> (B, 1, H, 2W)
#         avg_out = torch.mean(x, dim=1, keepdim=True)          # [B,1,H,2W]
#         max_out, _ = torch.max(x, dim=1, keepdim=True)        # [B,1,H,2W]
#         std_out = torch.std(x, dim=1, keepdim=True, unbiased=False)  # [B,1,H,2W]
#         # 拼接 [B, 3, H, 2W]
#         out = torch.cat([avg_out, max_out, std_out], dim=1)
#         # out = self.conv1(out)
#         # out = self.relu(out)
#         out1, out2 = torch.chunk(out, 2, dim=-1)     # 各 (B, 3, H, W)  # 用 chunk 沿最后一维拆分两路
#         out = torch.cat([out1, out2], dim=1)     ## [B,6,H,W]
#         out = self.conv(out)
#         return self.sigmoid(out)


# -------------------- 通道调和权重 --------------------
class ChannelWeight(nn.Module):
    def __init__(self, channels, reduction=1):
        super(ChannelWeight, self).__init__()
        # 输入拼接后是 2C，所以通道注意力的输入是 2C
        self.ca = ChannelAttention(channels=2 * channels, reduction=reduction)

    def forward(self, x1, x2):
        # 输入: x1, x2 [B*T, C, H, W]
        x_cat = torch.cat([x1, x2], dim=1)  # [B*T, 2C, H, W]
        ca_out = self.ca(x_cat)  # [B*T, 2C, 1, 1]
        w1, w2 = torch.chunk(ca_out, 2, dim=1)  # [B*T, C, 1, 1], [B*T, C, 1, 1]
        out = torch.stack([w1, w2], dim=0)        # 拼接成 [2, B*T, C, 1, 1]
        return out

# -------------------- 时间调和权重 --------------------
class TemporalWeight(nn.Module):
    def __init__(self, time_step, reduction=1):
        super(TemporalWeight, self).__init__()
        self.time_step = time_step
        self.ta = TemporalAttention(time_step= 2 * time_step, reduction=reduction)

    def forward(self, x1, x2):
        # 输入: x1, x2 [B*T, C, H, W]
        B_T, C, H, W = x1.shape
        B = B_T // self.time_step
        T = self.time_step
        x1 = x1.view(B, T, C, H, W).permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
        x2 = x2.view(B, T, C, H, W).permute(0, 2, 1, 3, 4)
        x1 = x1.reshape(B*C, T, H, W)              # (B*C, T, H, W)输入SA
        x2 = x2.reshape(B*C, T, H, W)                  ##前期reshape
        x_cat = torch.cat([x1, x2], dim=1)  # [B*C, 2T, H, W]
        out = self.ta(x_cat)
        w1, w2 = torch.chunk(out, 2, dim=1)  # 2个[B*C, T, 1, 1]
        out = torch.stack([w1, w2], dim=0)  # [2, B*C, C, 1, 1]
        return out

# -------------------- 空间调和权重 --------------------
class SpatialWeight(nn.Module):
    def __init__(self,channels, size):
        super(SpatialWeight, self).__init__()
        self.spatial_att = SpatialAttention(channels=channels, size=size)

    def forward(self, x1, x2):
        B_T, C, H, W = x1.shape
        x_cat = torch.cat([x1, x2], dim=-1)  # (B*T, C, H, 2W)  # 在空间维度 W 拼接
        att_map = self.spatial_att(x_cat)  # (B*T, 2, H, W)    空间注意力
        w1, w2 = torch.chunk(att_map, 2, dim=1)     # 各 (B*T, 1, H, W)
        out = torch.stack([w1, w2], dim=0)           # (2, B*T, 1, H, W)
        return out


# -------------------- 3D注意调和模块 --------------------
class AttentionCorrection3D_finnew1(nn.Module):             ####不同排列组合 消融实验    注意 这里只加原始残差，内部不再加内部自己残差  且只计算权重 如cbam
    def __init__(self, dim, time_step,size,variant="C+T/S", eps=1e-8, non = False):            ####non 用于消融实验
        super(AttentionCorrection3D_finnew1, self).__init__()
        self.non = non
        self.eps = eps
        self.time_step = time_step
        self.variant = variant
        if not non:
            self.weights = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)     #3个可学习参数
            self.gama = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=True)
            # # 每个通道都有自己的融合权重，3表示channel/time/space
            # self.weights = nn.Parameter(torch.ones(3, dim, 1, 1), requires_grad=True)  # [3, C, 1, 1]
            self.time_weights = TemporalWeight(time_step=time_step, reduction=1)     # TemporalWeight模块 该模块内部变形
            self.spatial_weights = SpatialWeight(channels=dim, size=size)     # SpatialAttention模块，输入B*T C H W
            self.channel_weights = ChannelWeight(channels=dim, reduction=1)  # 通道权重模块
            self.apply(self._init_weights)

    @classmethod
    def _init_weights(cls, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    # ===== 基础算子封装 =====             ###只算权重  不用残差
    def _channel_correction(self, x1, x2, w):
        channel_w = self.channel_weights(x1, x2)  # (2, B*T, C, 1, 1)
        corr1 = w * channel_w[1] * x2
        corr2 = w * channel_w[0] * x1
        return corr1, corr2

    def _time_correction(self, x1, x2, w, B, T, C, H, W):  # 输入是(B*T, C, H, W)
        x1_t = x1.view(B, T, C, H, W).permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W)
        x2_t = x2.view(B, T, C, H, W).permute(0, 2, 1, 3, 4).reshape(B * C, T, H, W)
        time_w = self.time_weights(x1, x2)  # (2, B*C, T, 1, 1)
        corr1 = w * (time_w[1] * x2_t).view(B, C, T, H, W).permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        corr2 = w * (time_w[0] * x1_t).view(B, C, T, H, W).permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        return corr1, corr2
        # # 完全跳过计算，返回零张量，保持维度兼容
        # zero = torch.zeros_like(x1)
        # return zero, zero

    def _spatial_correction(self, x1, x2, w, B):
        spatial_w = self.spatial_weights(x1, x2)  # (2, B, 1, H, W)
        corr1 = w * spatial_w[1] * x2
        corr2 = w * spatial_w[0] * x1
        return corr1, corr2

    # ===== forward主入口 =====
    def forward(self, x1, x2):
        # 当non=True时，直接返回输入x1和x2，跳过所有处理
        if self.non:
            return x1, x2

        if x1.dim() == 5:  # (B,T,C,H,W) → (B*T,C,H,W)
            B, T, C, H, W = x1.shape
            x1 = x1.reshape(B*T, C, H, W)
            x2 = x2.reshape(B*T, C, H, W)
        else:
            B_T, C, H, W = x1.shape
            T = self.time_step
            B = B_T // T

        # 保存原始输入
        x_orig1, x_orig2 = x1, x2

        # softmax归一化 → 权重总和=1
        fuse_weights =  3 * F.softmax(self.weights, dim=0)
        gama = F.sigmoid(self.gama)
        wc, wt, ws = fuse_weights[0], fuse_weights[1], fuse_weights[2]

        # =================== 各种排列 ===================
        if self.variant == "C/T/S":
            c1, c2 = self._channel_correction(x1, x2, wc)
            t1, t2 = self._time_correction(c1, c2, wt, B, T, C, H, W)
            s1, s2 = self._spatial_correction(t1, t2, ws, B)
            out1, out2 = s1, s2

        elif self.variant == "C/S/T":
            c1, c2 = self._channel_correction(x1, x2, wc)
            s1, s2 = self._spatial_correction(c1, c2, ws, B)
            t1, t2 = self._time_correction(s1, s2, wt, B, T, C, H, W)
            out1, out2 = t1, t2

        elif self.variant == "T/C/S":
            t1, t2 = self._time_correction(x1, x2, wt, B, T, C, H, W)
            c1, c2 = self._channel_correction(t1, t2, wc)
            s1, s2 = self._spatial_correction(c1, c2, ws, B)
            out1, out2 = s1, s2

        elif self.variant == "T/S/C":
            t1, t2 = self._time_correction(x1, x2, wt, B, T, C, H, W)
            s1, s2 = self._spatial_correction(t1, t2, ws, B)
            c1, c2 = self._channel_correction(s1, s2, wc)
            out1, out2 = c1, c2

        elif self.variant == "S/C/T":
            s1, s2 = self._spatial_correction(x1, x2, ws, B)
            c1, c2 = self._channel_correction(s1, s2, wc)
            t1, t2 = self._time_correction(c1, c2, wt, B, T, C, H, W)
            out1, out2 = t1, t2

        elif self.variant == "S/T/C":
            s1, s2 = self._spatial_correction(x1, x2, ws, B)
            t1, t2 = self._time_correction(s1, s2, wt, B, T, C, H, W)
            c1, c2 = self._channel_correction(t1, t2, wc)
            out1, out2 =  c1, c2

        # =================== 并行 + 后续 ===================
        elif self.variant == "C+T/S":
            c1, c2 = self._channel_correction(x1, x2, wc)
            t1, t2 = self._time_correction(x1, x2, wt, B, T, C, H, W)
            # x1_fuse, x2_fuse = x_orig1 + c1 + t1, x_orig1 + c2 + t2                      #####改动了 加原始
            x1_fuse, x2_fuse = c1 + t1, c2 + t2
            s1, s2 = self._spatial_correction(x1_fuse, x2_fuse, ws, B)
            out1, out2 = s1, s2

        elif self.variant == "C+S/T":
            c1, c2 = self._channel_correction(x1, x2, wc)
            s1, s2 = self._spatial_correction(x1, x2, ws, B)
            x1_fuse, x2_fuse = c1 + s1, c2 + s2
            t1, t2 = self._time_correction(x1_fuse, x2_fuse, wt, B, T, C, H, W)
            out1, out2 = t1, t2

        elif self.variant == "S+T/C":
            s1, s2 = self._spatial_correction(x1, x2, ws, B)
            t1, t2 = self._time_correction(x1, x2, wt, B, T, C, H, W)
            x1_fuse, x2_fuse = s1 + t1, s2 + t2
            c1, c2 = self._channel_correction(x1_fuse, x2_fuse, wc)
            out1, out2 = c1, c2

        elif self.variant == "C/S+T":
            c1, c2 = self._channel_correction(x1, x2, wc)
            s1, s2 = self._spatial_correction(c1, c2, ws, B)
            t1, t2 = self._time_correction(c1, c2, wt, B, T, C, H, W)
            out1, out2 = t1 + s1, t2 + s2

        elif self.variant == "T/S+C":
            t1, t2 = self._time_correction(x1, x2, wt, B, T, C, H, W)
            s1, s2 = self._spatial_correction(t1, t2, ws, B)
            c1, c2 = self._channel_correction(t1, t2, wc)
            out1, out2 = c1 + s1, c2 + s2

        elif self.variant == "S/T+C":
            s1, s2 = self._spatial_correction(x1, x2, ws, B)
            t1, t2 = self._time_correction(s1, s2, wt, B, T, C, H, W)
            c1, c2 = self._channel_correction(s1, s2, wc)
            out1, out2 = c1 + t1, c2 + t2

        elif self.variant == "T+S+C":
            c1, c2 = self._channel_correction(x1, x2, wc)
            t1, t2 = self._time_correction(x1, x2, wt, B, T, C, H, W)
            s1, s2 = self._spatial_correction(x1, x2, ws, B)
            x1_fuse, x2_fuse = c1 + t1 + s1, c2 + t2 + s2
            out1, out2 = x1_fuse, x2_fuse

        else:
            raise ValueError(f"Unknown variant {self.variant}")

        out1, out2 = x_orig1 + gama * out1, x_orig2 + gama * out2                            #####是否需要残差连接
        return out1, out2
    def get_weights(self):
        return 3 * F.softmax(self.weights, dim=0), F.sigmoid(self.gama)


###————————————————————————————————————————————特征融合模块：稀疏交叉融合模块SCFM——————————————————————————————————————————————————
class TCrossAttention3(nn.Module):                    ####CrossChannelReductionAttention
    def __init__(self, dim, num_heads, bias=False, d_ratio=16, proj_drop=0., topk=3/4, l2_norm=False, share_weights=False, LN=True, use_gn=False, gate=False):
        super(TCrossAttention3, self).__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        self.d_ratio = d_ratio
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.scale = 1.0                                                 ####通道缩减为1
        self.l2_norm = l2_norm
        self.topk = topk
        self.share_weights = share_weights
        self.LN = LN
        # Top-k加权融合参数
        if isinstance(self.topk, list):
            if self.share_weights:
                self.weights = nn.Parameter(torch.ones(len(self.topk)))
            else:
                self.weights_img = nn.Parameter(torch.ones(len(self.topk)))
                self.weights_sar = nn.Parameter(torch.ones(len(self.topk)))

        # self.con1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=bias, groups= dim)       ####首先通过深度卷积
        # self.con2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=bias, groups= dim)
        # if LN:
        #     self.LN1 = nn.LayerNorm(dim)  ###LN
        #     self.LN2 = nn.LayerNorm(dim)
        # else:
        #     self.LN1 = norm_layer(dim, use_gn)
        #     self.LN2 = norm_layer(dim, use_gn)

        ##残差拼接
        self.cat1 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.cat2 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

        # q, k, v
        self.q1 = nn.Conv2d(dim, num_heads, kernel_size=1, bias=bias)
        self.k1 = nn.Conv2d(dim, num_heads, kernel_size=1, bias=bias)
        self.v1 = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.q2 = nn.Conv2d(dim, num_heads, kernel_size=1, bias=bias)
        self.k2 = nn.Conv2d(dim, num_heads, kernel_size=1, bias=bias)
        self.v2 = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)


        if d_ratio > 1:
            ## 下采样与归一化     kernel_size=d_ratio+1, stride=d_ratio,padding=d_ratio//2,
            self.pool1 = nn.Conv2d(dim, dim, kernel_size=d_ratio, stride=d_ratio,
                                   padding=0, groups=dim)
            self.pool2 = nn.Conv2d(dim, dim, kernel_size=d_ratio, stride=d_ratio,
                                   padding=0, groups=dim)
            # self.sr1 = nn.Conv2d(dim, dim, kernel_size=1, stride=1)
            # self.sr2 = nn.Conv2d(dim, dim, kernel_size=1, stride=1)

            if LN:
                self.LN01 = nn.LayerNorm(dim)                                  ############LN
                self.LN02 = nn.LayerNorm(dim)
            else:
                self.LN01 = norm_layer(dim, use_gn)
                self.LN02 = norm_layer(dim, use_gn)


        self.proj1 = nn.Conv2d(dim*2, dim, kernel_size=1)
        self.proj2 = nn.Conv2d(dim*2, dim, kernel_size=1)
        self.proj_drop = nn.Dropout(proj_drop)
        if LN:
            self.LN3 = nn.LayerNorm(dim)                                       #######LN
            self.LN4 = nn.LayerNorm(dim)
        else:
            self.LN3 = norm_layer(dim, use_gn)
            self.LN4 = norm_layer(dim, use_gn)

        if gate:
            self.gate_score1 = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)                                 ##########
            self.gate_score2 = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.gate = gate

    def _split_heads(self, x):
        B, C, H, W = x.shape
        x = x.view(B, self.num_heads, -1, H * W)
        return x.permute(0, 1, 3, 2)  # (B, heads, HW, head_dim)

    def _normalize_qk(self, q, k):
        if self.l2_norm:
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
        return q, k

    def _attend(self, q, k, v, H, W, weights=None):
        """
        q,k,v: (B, num_heads, HW, head_dim)
        """
        ###  v:  B num_heads HW/R² C//num_heads    k: B num_heads HW/R² 1           q: B num_heads HW 1
        # 原始注意力分数
        # Ghana S1 can drive unscaled QK^T past 65504. Promote before the
        # product, keeping top-k and softmax in fp32. V projection still uses AMP.
        with torch.autocast(device_type=q.device.type, enabled=False):
            attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        B, head, N, _ = attn.shape
        # 判断 topk 是否为 list
        if isinstance(self.topk, list):                      ###多个topk
            # 初始化可学习权重
            fuse_weights = F.softmax(weights, dim=0)  # 每个分支的融合权重
            attn_outputs = []
            for i, tk in enumerate(self.topk):
                # ========= Top-K 掩码 =========
                if isinstance(tk, float):  # 比例型
                    k_num = max(1, int(attn.size(-1) * tk))
                else:  # 数值型
                    k_num = min(tk, attn.size(-1))
                # 生成TopK掩码
                _, topk_idx = torch.topk(attn, k_num, dim=-1, largest=True)
                mask = torch.zeros_like(attn, device=attn.device)
                mask.scatter_(-1, topk_idx, 1.)
                attn_masked = torch.where(mask > 0, attn, torch.full_like(attn, float('-inf')))

                ### softmax
                attn_prob = F.softmax(attn_masked, dim=-1)
            #######——————————————————————————————先乘V再加权，这样占显存低一些——————————————————————————————————————
                out = torch.matmul(attn_prob, v)  # (B, head, HW, head_dim)
                attn_outputs.append(out * fuse_weights[i])
            # 汇总多个注意力分支
            out = sum(attn_outputs)
        else:                                      ####一个topk
        # ======== Top-K 掩码 ========
            if isinstance(self.topk, float):
                k_num = max(1, int(attn.size(-1) * self.topk))
            else:
                k_num = min(self.topk, attn.size(-1))

            # topk 索引
            _, topk_idx = torch.topk(attn, k_num, dim=-1, largest=True)
            mask = torch.zeros_like(attn, device=attn.device)
            mask.scatter_(-1, topk_idx, 1.)
            attn = torch.where( mask > 0, attn, torch.full_like(attn, float('-inf')))    # 非TopK的直接设为 -inf

            # softmax 后只保留TopK位置的权重（其余为0）
            attn = F.softmax(attn, dim=-1)
            out = torch.matmul(attn, v)  # (B, head, HW, head_dim)

        out = out.transpose(-1, -2).reshape(out.shape[0], -1, H, W)
        return out

    def forward(self, x1, x2):
        """
        Cross Attention:
        x1 attends to x2, and x2 attends to x1
        Args:
            x1, x2: (B, C, H, W)
        Returns:
            out1, out2: (B, C, H, W)
        """
        B, C, H, W = x1.shape
        # x10 = x1                             ###用于残差连接
        # x20 = x2
        # x1 = x1+self.con1(x1)                                     ###初始深度卷积
        # x2 = x2+self.con2(x2)
        y1_, y2_ = x1, x2                   ######用于残差连接
        # if self.LN:
        #     x1 = self.LN1((x1).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)                       #### LN
        #     x2 = self.LN2((x2).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        # else:
        #     x1 = self.LN1(x1)
        #     x2 = self.LN2(x2)

        if self.gate:                                                                           #############
            gate1=self.gate_score1(x1)
            gate2=self.gate_score2(x2)

        # q from x1, k/v from x2 (cross)
        q1 = self.q1(x1)
        q1 = self._split_heads(q1)
        if self.d_ratio > 1:
            x2_ = self.pool2(x2)
            # x2_ = self.sr2(x2_)                        #####1*1卷积
            if self.LN:
                x2_ = self.LN02((x2_).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            else:
                x2_ = self.LN02(x2_)
        else:
            x2_ = x2
        k2 = self.k2(x2_)
        v2 = self.v2(x2_)
        Hk, Wk = k2.shape[2], k2.shape[3]
        k2 = self._split_heads(k2)
        v2 = self._split_heads(v2)
        q1, k2 = self._normalize_qk(q1, k2)
        if isinstance(self.topk, list):
            if self.share_weights:
                weights = self.weights
            else:
                weights = self.weights_img
        else:
            weights = None
        out1 = self._attend(q1, k2, v2, H, W, weights=weights)

        # q from x2, k/v from x1 (reverse)
        q2 = self.q2(x2)
        q2 = self._split_heads(q2)
        if self.d_ratio > 1:
            x1_ = self.pool1(x1)
            # x1_ = self.sr1(x1_)  #####1*1卷积
            if self.LN:
                x1_ = self.LN01((x1_).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            else:
                x1_ = self.LN01(x1_)
        else:
            x1_ = x1
        k1 = self.k1(x1_)
        v1 = self.v1(x1_)
        Hk, Wk = k1.shape[2], k1.shape[3]
        k1 = self._split_heads(k1)
        v1 = self._split_heads(v1)
        q2, k1 = self._normalize_qk(q2, k1)
        if isinstance(self.topk, list):
            if self.share_weights:
                weights = self.weights
            else:
                weights = self.weights_sar
        else:
            weights = None
        out2 = self._attend(q2, k1, v1, H, W, weights=weights)

        if self.gate:                                                                          ##########
            out1 = out1 * torch.sigmoid(gate1)
            out2 = out2 * torch.sigmoid(gate2)

        # y1 = y1_+out1         ### cross attention与原始相加
        # y2 = y2_+out2
        out1 = torch.cat((out1,self.cat1(y1_)),dim=1)
        out2 = torch.cat((out2,self.cat2(y2_)),dim=1)

        if self.LN:
            out1 = self.LN3((y1_+self.proj_drop(self.proj1(out1))).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)        ####残差连接
            out2 = self.LN4((y2_+self.proj_drop(self.proj2(out2))).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        else:
            out1 = self.LN3(y1_ + self.proj_drop(self.proj1(out1)))          ####残差连接
            out2 = self.LN4(y2_ + self.proj_drop(self.proj2(out2)))
        return out1, out2


class Merging_S(nn.Module):                                         ######融合模块的 后处理block  这个计算量小一些
    def __init__(self, in_channels, out_channels, reduction=1, use_gn=True):
        super(Merging_S, self).__init__()
        hidden_channels = out_channels // reduction

        # 主分支
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=True)
        self.conv3x3 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=True, groups=hidden_channels)
        # self.relu = nn.GELU()
        self.relu = nn.ReLU(inplace=True)
        self.conv1x1 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=True)

        # 残差分支
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        # 输出归一化
        self.norm_out = norm_layer(out_channels, use_gn=use_gn)

    def forward(self, x):
        identity = self.residual(x)
        x = self.conv1(x)
        out = self.conv3x3(x)
        out = self.relu(out)
        out = self.conv1x1(out)
        out += identity
        out = self.norm_out(out)

        return out


####特征融合模块
class CrossFeatureFusion(nn.Module):
    def __init__(self, dim, num_heads, use_gn=True, d_ratio=1 ,reduction=1, non=False,topk=3/4):   ##reduction=2            ##### non = '+'   'cat'  对应不同特征融合方式   None为原始代码
        super().__init__()
        self.non =  non
        if not non:  # 只有当non=Flase时才初始化cross和merge
            self.cross = TCrossAttention3(dim, num_heads=num_heads, d_ratio=d_ratio, topk=topk, l2_norm=False, use_gn=use_gn, LN=False, gate=False)    #######TCrossAttention3
            self.merge = Merging_S(in_channels=dim * 2, out_channels=dim, reduction=reduction, use_gn=use_gn)               ###后续融合
            self.apply(self._init_weights)
        elif non == 'cat':  # 当non='cat'时，初始化1x1卷积
            self.conv1x1 = nn.Conv2d(in_channels=dim * 2, out_channels=dim, kernel_size=1, bias=False)
            self.bn = norm_layer(dim, use_gn=use_gn)                         # 添加BatchNorm以稳定训练

    @classmethod
    def _init_weights(cls, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x1, x2):
        if self.non == '+':  # 直接相加
            return x1 + x2
        elif self.non == 'cat':  # 拼接后通过1x1卷积缩小通道数
            fuse = torch.cat((x1, x2), dim=1)  # 通道维度拼接
            fuse = self.conv1x1(fuse)
            fuse = self.bn(fuse)
            return fuse
        else:  # 原有逻辑
            x1, x2 = self.cross(x1, x2)
            fuse = torch.cat((x1, x2), dim=1)  # 通道维度拼接
            fuse = self.merge(fuse)
            return fuse


if __name__ == '__main__':
    from fvcore.nn import FlopCountAnalysis, flop_count_table, parameter_count
    from torchinfo import summary
    from thop import clever_format, profile

    import numpy as np
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = Net(num_classes=6).to(device)  # Replace num_classes as needed
    # model = FirstModule(in_channels=18, dim=64,out_dim=64, time_step=3).to(device)
    # model = ChannelAttention(channels=18).to(device)
    # model = TemporalAttention(time_step=3).to(device)
    # model = SpatialAttention().to(device)
    # model = ChannelWeight(channels=18).to(device)
    # model = TemporalWeight(time_step=3).to(device)
    # model = SpatialWeight().to(device)
    # model = AttentionCorrection2D(dim=64, size =128, variant="C/S", non = False, time_step=None).to(device)
    # model = AttentionCorrection2D_new(dim=64, size = 128, variant="C/S", non = False, time_step=None).to(device)
    # model = AttentionCorrection3D(dim=64,time_step=3).to(device)
    # model = AttentionCorrection3D_fin(dim=64, time_step=3,size=128, variant="T+S+C").to(device)
    # model = AttentionCorrection3D_finnew1(dim=64, time_step=3, size=128,variant="C+T/S").to(device)
    # model = AttentionCorrection3D_finnew1(dim=64, time_step=3, variant="C+T/S",non= True).to(device)
    # model = TCrossAttention(dim=64, num_heads=2, d_ratio=8, topk=[1 / 2, 3 / 4],l2_norm=True, share_weights=False, LN=True).to(device)
    # model = TCrossAttention0(dim=64, num_heads=2, d_ratio=8, topk=[1 / 2, 3 / 4], share_weights=False, LN = True).to(device)
    # model = TCrossAttention2(dim=64, num_heads=2, d_ratio=8, topk=[1 / 2, 3 / 4], share_weights=False, LN=False,l2_norm=False, gate=False).to(device)
    model = TCrossAttention3(dim=64, num_heads=2, d_ratio=8, topk=[1 / 2, 3 / 4], share_weights=False, LN=False,l2_norm=False, gate=False).to(device)
    # model = CrossFeatureFusion(dim=64, num_heads=2, d_ratio=8, use_gn=True, topk=[3/4, 1/2],).to(device)
    # model = CrossFeatureFusion(dim=64, num_heads=1, d_ratio=8, non='+').to(device)
    # model = CrossFeatureFusion(dim=64, num_heads=1, d_ratio=8, non='cat').to(device)
    # img = torch.rand(1, 4, 256, 256).to(device)
    print(model)

    # img = torch.rand(6, 64, 128, 128).to(device)
    # dsm = torch.rand(6, 64, 128, 128).to(device)
    img = torch.rand(2, 3, 64, 128, 128).to(device)
    sar = torch.rand(2, 3, 64, 128, 128).to(device)
    # img = torch.rand(9, 64, 128, 128).to(device)          ####特征融合输入
    # sar = torch.rand(9, 64, 128, 128).to(device)
    img = torch.rand(1, 64, 64, 64).to(device)          ####特征融合输入
    sar = torch.rand(1, 64, 64, 64).to(device)
    # img = torch.rand(2, 3, 6, 128, 128).to(device)
    # img = torch.rand(2, 18, 128, 128).to(device)


    # #Forward pass
    # output = model(img)
    # print(f"Output shape: {output.shape}")

    # output = model(img, sar)                                   ##特征融合输出
    # print(img.size())
    # print(output.size())


    output = model(img, sar)                   ####双输出
    a, b = output
    print(f"Output shape: {a.shape}")
    print(f"Output shape: {b.shape}")

    flops = FlopCountAnalysis(model, (img, sar))
    params = parameter_count(model)
    print(flop_count_table(flops))             #####表格
    total_flops = flops.total()  # 返回总浮点运算数（int）
    print(f"Total FLOPs: {total_flops / 1e6:.4f} M")
    # print(f"Total FLOPs: {total_flops / 1e9:.8f} G")

    summary(model, [img.shape, sar.shape])       ####尺寸
    flops, params = profile(model, (img, sar), verbose=False)

    flops = flops * 2
    flops, params = clever_format([flops, params], "%.4f")
    print('Total GFLOPS: %s' % flops)
    print('Total params: %s' % params)


    #### 计算推理速度 (batch size=1, 100 次取平均值)                       双输入
    # 清除所有 forward hook
    for module in model.modules():
        if hasattr(module, '_forward_hooks'):
            module._forward_hooks.clear()
    model.eval()
    # img = torch.randn(1, 18, 128, 128).to(device)
    # sar = torch.randn(1, 6, 128, 128).to(device)                   #### batch_size=1 推理
    # img = torch.randn(1, 18, 128, 128).to(device)
    # sar = torch.randn(1, 6, 128, 128).to(device)                   #### batch_size=1 推理
    with torch.no_grad():
        # 预热 GPU
        for _ in range(50):
            model(img, sar)                                  ########
        torch.cuda.synchronize()

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        inference_times = []

        # 运行 100 次取平均值
        for _ in range(100):
            start_event.record()
            model(img, sar)                                           ########
            end_event.record()
            torch.cuda.synchronize()
            inference_times.append(start_event.elapsed_time(end_event))

        avg_inference_time = np.mean(inference_times)
        print(f"\n推理速度 (batch size=1):")
        print(f"平均推理时间: {avg_inference_time:.2f} ms/样本")



    # w1,w2 = model.get_weights()
    # w1 = w1.detach().cpu().numpy()
    # w2 = w2.detach().cpu().numpy()
    # print(w1)
    # print(w2)
    # w3,w4 = model.cross.get_weights()
    # w3=w3.detach().cpu().numpy()
    # w4=w4.detach().cpu().numpy()
    # print(w3)
    # print(w4)

    # # 训练前清空
    # open("fuse_weights_log.txt", "w").close()
    #
    # # 训练循环里用 "a"
    # with open("fuse_weights_log.txt", "a") as f:
    #     for i, fcm in enumerate(model.fcms):
    #         fw = fcm.get_fuse_weights().detach().cpu().numpy()
    #         f.write(f"Epoch {epoch}, FCM[{i}] fuse_weights = {fw}\n")
    #         print(f"Backbone FCM[{i}] fuse_weights = {fw}")
