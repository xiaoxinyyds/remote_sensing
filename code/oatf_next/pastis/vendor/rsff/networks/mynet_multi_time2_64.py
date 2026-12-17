import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import torch.nn.init as init

from .backbones import build_backbone
from .convlstmblock import Temporal_Aggregator, LTAE2d
from .myblocks_finalnew import CrossFeatureFusion as SCFM
from .myblocks_finalnew import AttentionCorrection3D_finnew1 as CARM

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

class Stem(nn.Module):
    def __init__(self, in_channels, dim, out_dim, stride=2, time_step=1,act_func = nn.ReLU(inplace=True),use_gn=True):  ###nn.ReLU(inplace=True)   nn.GELU()
        super().__init__()
        self.time_step = time_step
        self.dim = dim
        self.act_func = act_func
        self.stride = stride
        self.conv3d = True                                                                                                       ##########是否需要3dconv
        # --------- Branch 1: 可选 3D卷积 ----------
        if time_step != 1 and self.conv3d is True:
            self.branch1_3d = nn.Conv3d(in_channels//time_step, dim, 3,stride=(1, stride, stride), padding=1)
            self.branch1_gn = norm_layer(dim, use_gn)
            self.branch1_act = act_func

        # 三个尺度的卷积核：3x3, 5x5, 7x7（padding 保持尺寸）
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels//time_step, dim, kernel_size=3, stride=stride, padding=1),
            norm_layer(dim, use_gn),
            self.act_func
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels//time_step, dim, kernel_size=5, stride=stride, padding=2),
            norm_layer(dim, use_gn),
            self.act_func
        )
        self.branch7 = nn.Sequential(
            nn.Conv2d(in_channels//time_step, dim, kernel_size=7, stride=stride, padding=3),
            norm_layer(dim, use_gn),
            self.act_func
        )

        ###融合卷积
        if time_step != 1 and self.conv3d is True:
            self.final_conv = nn.Sequential(
                nn.Conv2d(dim * 4, out_dim, 1),
                norm_layer(out_dim, use_gn),
                # self.act_func                                             ##不加激活函数
            )
        else:
            self.final_conv = nn.Sequential(
                nn.Conv2d(dim * 3, out_dim, 1),                   ##少一个3D分支
                norm_layer(out_dim, use_gn),
                # self.act_func
            )
    def forward(self, x):
        T = self.time_step
        B, TC, H, W = x.shape
        C = TC // T
        outputs = []
        # -------- Branch 1 ----------
        if self.time_step != 1 and self.conv3d is True:
            x1 = x.view(B, T, C, H, W).permute(0, 2, 1, 3, 4)   # B,C,T,H,W
            x1 = self.branch1_3d(x1)
            x1 = x1.permute(0, 2, 1, 3, 4).reshape(B*T, self.dim, H//self.stride, H//self.stride)     #B T C H W → B*T C H W
            x1 = self.branch1_gn(x1)
            x1 = self.branch1_act(x1)
            outputs.append(x1)
        ####后续正常卷积
        x = x.view(B, T, C, H, W).reshape(B*T, C, H, W)             ### B T C H W → B*T C H W
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)
        outputs.extend([b3, b5, b7])
        out = torch.cat(outputs, dim=1)
        out = self.final_conv(out)
        return out

class MultiScaleDilatedConv(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels=64, dilations=(1, 2, 4, 6),use_gn=True):
        super(MultiScaleDilatedConv, self).__init__()
        self.branches = nn.ModuleList()

        for d in dilations:
            branch = nn.Sequential(
                # depthwise conv
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1,
                          padding=d, dilation=d, groups=in_channels, bias=False),
                norm_layer(in_channels, use_gn),
                nn.ReLU(inplace=True),
                # pointwise conv
                nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            )
            self.branches.append(branch)

        self.final_conv = nn.Sequential(
            nn.Conv2d(mid_channels * len(dilations), out_channels, kernel_size=1, bias=False),
            norm_layer(out_channels, use_gn),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        outs = [branch(x) for branch in self.branches]
        out = torch.cat(outs, dim=1)  # 通道拼接
        out = self.final_conv(out)
        return out

# -----------------------
# 可分离卷积
# -----------------------
class SepConv(nn.Module):
    def __init__(self, c1, c2, use_gn=True):
        super().__init__()
        self.depth = nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False)
        self.point = nn.Conv2d(c1, c2, 1, bias=False)

        self.norm = norm_layer(c2, use_gn)

    def forward(self, x):
        x = self.depth(x)
        x = self.point(x)
        x = self.norm(x)
        return x
# -----------------------
# Upsample + (分支1 + 分支2) → 通道减半
# -----------------------
class UpBlock(nn.Module):
    def __init__(self, c, out_c, use_gn=True):
        super().__init__()

        # 分支1（主分支）：GN→sepconv→GN→ReLU→sepconv(通道减半)→GN
        self.branch1 = nn.Sequential(
            norm_layer(c, use_gn),
            SepConv(c, c, use_gn),
            nn.ReLU(True),
            SepConv(c, out_c, use_gn)   # ★ 减半
        )

        # 分支2：残差 1×1（通道减半后才能相加）
        self.branch2 = nn.Conv2d(c, out_c, 1, bias=False)

    def forward(self, x):
        x_up = F.interpolate(x, scale_factor=2, mode='bilinear')

        b1 = self.branch1(x_up)
        b2 = self.branch2(x_up)
        return b1 + b2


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

#——————————————————————————————————————————————————————————————————————————————————————————————————————————————

# ------------------------------ # 整体网络框架----------------------------------------------------------------------
class Mynet(nn.Module):                          ###stages代表有几层backbone               ####dim一定要调整等于第一阶段的输出通道
    def __init__(self, img_dim=18, sar_dim=6, dim=64, decode_dim=512, decoders="FPN+", input_size=128, aux_head=False, use_gn=True,num_layers=1,topk=3/4,
                 time_step=3, stages=4, backbones="resnet",mode=None,num_class=2,variant="C+T/S",non1=False,non2=False,upmode='learned-3x3-zeropad'):
        super().__init__()                                                               ###############['nearest', 'bilinear', 'learned-3x3','learned-3x3-zeropad']
        self.input_size = input_size
        self.stages = stages
        self.decoders = decoders

        # 初始化 Backbone/CARM/SCFM 列表
        self.backbones1 = nn.ModuleList()
        self.backbones2 = nn.ModuleList()
        self.carms = nn.ModuleList()
        self.scfms = nn.ModuleList()
        self.time_step = time_step
        ##stem  #nn.ReLU(inplace=True)
        self.multi_conv1 = Stem(in_channels=img_dim, dim=round((dim)//2/8)*8, out_dim=dim, stride=1, time_step=time_step,
                                act_func = nn.ReLU(inplace=True),use_gn=use_gn)               ###保证能除8 round((dim//2)/8)*8
        self.multi_conv2 = Stem(in_channels=sar_dim, dim=round((dim)//2/8)*8, out_dim=dim, stride=1, time_step=time_step,
                                act_func = nn.ReLU(inplace=True),use_gn=use_gn)
        # Stem 对应的 CARM/SCFM
        self.carms.append(CARM(dim=dim, time_step=time_step,size=input_size,variant=variant,non=non1))

        if isinstance(backbones, str):
            backbones = [backbones] * stages     # 重复 stages 次，形成列表
        for i in range(stages):
            BackboneClass = build_backbone(backbones[i])
            if backbones[0] == "resnet":                          ####几个stages就有几个block   res18[2,2,2,2]  res34[3,4,6,3]
                if mode == "0":
                    num_block = [1, 1, 1, 1]
                    drop_path_rate = 0.00
                    layers = [64, 64, 64, 128]
                if mode == "18":
                    num_block = [2, 2, 2, 2]
                    drop_path_rate = 0.02
                    layers = [64, 128, 256, 512]
                if mode == "34":
                    num_block = [3, 4, 6, 3]
                    drop_path_rate = 0.05
                    layers = [64, 128, 256, 512]
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(num_block))]
                self.backbones1.append(BackboneClass(in_channels=dim if i == 0 else layers[i-1], out_channels=layers[i], num_blocks=num_block[i],
                                                     stride=1 if i == 0 else 2,drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],use_gn=use_gn))
                self.backbones2.append(BackboneClass(in_channels=dim if i == 0 else layers[i-1], out_channels=layers[i], num_blocks=num_block[i],
                                                     stride=1 if i == 0 else 2,drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],use_gn=use_gn))

            if backbones[0] == "resnet_4":           ####expares=4 50[3,4,6,3] [3,4,23,3] [3,8,36,3]
                if mode == "50":
                    num_block = [3,4,6,3]
                    drop_path_rate = 0.1
                if mode == "101":
                    num_block = [3,4,23,3]
                    drop_path_rate = 0.2
                if mode == "152":
                    num_block = [3,8,36,3]
                    drop_path_rate = 0.3
                layers0 = [64, 128, 256, 512]         ###实际输出通道数是4*layers0
                layers = [layers0[i] * 4 for i in range(len(layers0))]
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(num_block))]
                self.backbones1.append(BackboneClass(in_channels=dim if i == 0 else layers[i-1], out_channels=layers0[i], num_blocks=num_block[i],
                                                     stride=1 if i == 0 else 2,drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],use_gn=use_gn))
                self.backbones2.append(BackboneClass(in_channels=dim if i == 0 else layers[i-1], out_channels=layers0[i], num_blocks=num_block[i],
                                                     stride=1 if i == 0 else 2,drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],use_gn=use_gn))

            if backbones[0] == "fasternet":      ###dim一定要调整等于第一阶段的输出通道
                ####t0：[40, , , ] block[1,2,8,2] ;     t1:[64, , , ] block[1,2,8,2] ;
                ####t2：[96, , , ] block[1,2,8,2] ;     S:[128, , , ] block[1,2,13,2] drop_path_rate 0.15;
                ####M：[144, , , ] block[3,4,18,3] drop_path_rate 0.2;     L:[192, , , ] block[3,4,18,3] drop_path_rate 0.3 ;
                if mode == "t1":
                    layers = [64, 128, 256, 512]
                    num_block = [1,2,8,2]
                    drop_path_rate = 0.0
                if mode == "t2":
                    layers = [96, 192, 384, 768]
                    num_block = [1,2,8,2]
                    drop_path_rate = 0.0
                if mode == "s":
                    layers = [128, 256, 512, 1024]
                    num_block = [1,2,13,2]
                    drop_path_rate = 0.15
                if mode == "m":
                    layers = [128, 256, 512, 1024]
                    num_block = [3,4,18,3]
                    drop_path_rate = 0.2
                if mode == "l":
                    layers = [192, 384, 768, 1536]
                    num_block = [3,4,18,3]
                    drop_path_rate = 0.3
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(num_block))]
                self.backbones1.append(BackboneClass(in_channels=dim if i == 0 else layers[i-1], out_channels=layers[i], num_blocks=num_block[i],
                                                     drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],use_gn=use_gn))
                self.backbones2.append(BackboneClass(in_channels=dim if i == 0 else layers[i-1], out_channels=layers[i], num_blocks=num_block[i],
                                                     drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],use_gn=use_gn))

            if backbones[0] == "biformer":           ###dim一定要调整等于第一阶段的输出通道
                ####t：[64, , , ] block[2,2,8,2] ;     s:[64, , , ] block[4, 4, 18, 4];
                ####b：[96, , , ] block[4, 4, 18, 4];
                if mode == "t":
                    layers = [64, 128, 256, 512]
                    num_block = [2, 2, 8, 2]
                if mode == "s":
                    layers = [64, 128, 256, 512]
                    num_block = [4, 4, 18, 4]
                if mode == "b":
                    layers = [96, 192, 384, 768]
                    num_block = [4, 4, 18, 4]
                topks = [1,4,16,-2]
                kv_downsample_k=[4,2,1,1]
                self.backbones1.append(BackboneClass(in_channels=dim if i == 0 else layers[i-1], out_channels=layers[i], num_blocks=num_block[i],use_gn=use_gn,
                                                     head_dim=32, topk=topks[i], kv_downsample_kernel=kv_downsample_k[i],kv_downsample_ratio=kv_downsample_k[i],
                                                     kv_downsample_mode='identity',side_dwconv=5,before_attn_dwconv=3,pre_norm=True,auto_pad=False))
                self.backbones2.append(BackboneClass(in_channels=dim if i == 0 else layers[i-1], out_channels=layers[i], num_blocks=num_block[i],use_gn=use_gn,
                                                     head_dim=32, topk=topks[i], kv_downsample_kernel=kv_downsample_k[i],kv_downsample_ratio=kv_downsample_k[i],
                                                     kv_downsample_mode='identity',side_dwconv=5,before_attn_dwconv=3,pre_norm=True,auto_pad=False))
            if backbones[0] == "PVTv2":              ###dim一定要调整等于第一阶段的输出通道
                ###除了b2_li的 linear=True，其他版本都是linear=False
                ####b0：[32, , 160 , ] block[2,2,2,2];     b1:[64, , 320 , ] block[2,2,2,2];   b2:[64, , 320, ] block[3,4,6,3];
                ####b2_li:[64, , 320, ] block[3,4,6,3] linear=True;   b3:[64, , 320, ] block[3,4,18,3];
                ####b4:[64, , 320, ] block[3,8,27,3];     b5:[64, , 320, ] block[3,6,40,3]  mlp_ratio=[4, 4, 4, 4];
                linear = False
                if mode == "b0":
                    layers = [32, 64, 160, 256]
                    num_block = [2, 2, 2, 2]
                    mlp_ratio = [8, 8, 4, 4]
                if mode == "b1":
                    layers = [64, 128, 320, 512]
                    num_block = [2, 2, 2, 2]
                    mlp_ratio = [8, 8, 4, 4]
                if mode == "b2":
                    layers = [64, 128, 320, 512]
                    num_block = [3, 4, 6, 3]
                    mlp_ratio = [8, 8, 4, 4]
                if mode == "b2_li":
                    layers = [64, 128, 320, 512]
                    num_block = [3, 4, 6, 3]
                    mlp_ratio = [8, 8, 4, 4]
                    linear = True
                if mode == "b3":
                    layers = [64, 128, 320, 512]
                    num_block = [3, 4, 18, 3]
                    mlp_ratio = [8, 8, 4, 4]
                if mode == "b4":
                    layers = [64, 128, 320, 512]
                    num_block = [3, 8, 27, 3]
                    mlp_ratio = [8, 8, 4, 4]
                if mode == "b5":
                    layers = [64, 128, 320, 512]
                    num_block = [3, 6, 40, 3]
                    mlp_ratio = [4, 4, 4, 4]
                bone_nheads = [xdim//32 for xdim in layers]      #### head 1 2 4 8   sr_ratio 8 4 2 1 1  mlp_ratio 8 8 4 4
                drop_path_rate = 0.1
                bone_sr_ratio = [8, 4, 2, 1]
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(num_block))]
                self.backbones1.append(BackboneClass(img_size=input_size//(2**i),patch_size=3,stride=1 if i == 0 else 2,
                                                     in_chans=dim if i == 0 else layers[i-1],embed_dim=layers[i],
                                                     num_blocks=num_block[i],num_heads=bone_nheads[i],drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],
                                                     sr_ratio=bone_sr_ratio[i],mlp_ratio=mlp_ratio[i],linear=linear))

                self.backbones2.append(BackboneClass(img_size=input_size//(2**i),patch_size=3,stride=1 if i == 0 else 2,
                                                     in_chans=dim if i == 0 else layers[i-1],embed_dim=layers[i],
                                                     num_blocks=num_block[i],num_heads=bone_nheads[i],drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],
                                                     sr_ratio=bone_sr_ratio[i],mlp_ratio=mlp_ratio[i],linear=linear))
            if backbones[0] == "swintrans":           ###dim一定要调整等于第一阶段的输出通道
                ####t：[96, , , ] block[2,2,6,2]   window_size 7;     s:[96, , , ] block[2,2,18,2]  window_size 7;
                ####b：[128, , , ] block[2,2,18,2]  window_size 12;     l:[192, , , ] block[2,2,18,2]  window_size 12;
                if mode == "t":
                    layers = [96, 192, 384, 768]
                    num_block = [2, 2, 6, 2]
                if mode == "s":
                    layers = [96, 192, 384, 768]
                    num_block = [2, 2, 18, 2]
                if mode == "b":
                    layers = [128, 256, 512, 1024]
                    num_block = [2, 2, 18, 2]
                if mode == "l":
                    layers = [192, 384, 768, 1536]
                    num_block = [2, 2, 18, 2]
                bone_nheads = [xdim//32 for xdim in layers]
                drop_path_rate = 0.1
                if input_size == 128:
                    bone_window_size = [8, 8, 8, 4]  #####
                if input_size > 128:
                    bone_window_size = [8, 8, 8, 8]
                if input_size < 128:
                    bone_window_size = [8, 8, 4, 2]
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(num_block))]
                self.backbones1.append(BackboneClass(img_size=input_size//(2**i), patch_size=4, in_chans=dim if i == 0 else layers[i-1],
                                                     embed_dim=dim//2 if i == 0 else layers[i-1],num_blocks=num_block[i],
                                                     num_heads=bone_nheads[i], window_size=bone_window_size[i], stride=1 if i == 0 else 2,
                                                     drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])]))
                self.backbones2.append(BackboneClass(img_size=input_size//(2**i), patch_size=4, in_chans=dim if i == 0 else layers[i-1],
                                                     embed_dim=dim//2 if i == 0 else layers[i-1],num_blocks=num_block[i],
                                                     num_heads=bone_nheads[i], window_size=bone_window_size[i], stride=1 if i == 0 else 2,
                                                     drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])]))

            if backbones[0] == "SMT":                ###dim一定要调整等于第一阶段的输出通道
                ####固定：ca_num_heads=[4, 4, 4, -1], sa_num_heads=[-1, -1, 8, 16], ca_attentions = [1, 1, 1, 0]
                ####t：[64, , , ] block[2, 2, 8, 1]  mlp_ratios=[4, 4, 4, 2];     s:[64, , , ] block[3, 4, 18, 2]  mlp_ratios=[4, 4, 4, 2];
                ####b：[64, , , ] block[4, 6, 28, 2]  mlp_ratios=[8, 6, 4, 2];     l:[96, , , ] block[4, 6, 28, 4]  mlp_ratios=[8, 6, 4, 2];
                if mode == "t":
                    layers = [64, 128, 256, 512]
                    num_block = [2, 2, 8, 1]
                    mlp_ratios = [4, 4, 4, 2]
                if mode == "s":
                    layers = [64, 128, 256, 512]
                    num_block = [3, 4, 18, 2]
                    mlp_ratios = [4, 4, 4, 2]
                if mode == "b":
                    layers = [64, 128, 256, 512]
                    num_block = [4, 6, 28, 2]
                    mlp_ratios = [8, 6, 4, 2]
                if mode == "l":
                    layers = [96, 192, 384, 768]
                    num_block = [4, 6, 28, 4]
                    mlp_ratios = [8, 6, 4, 2]
                ca_num_heads = [4, 4, 4, -1]
                sa_num_heads = [-1, -1, 8, 16]
                ca_attentions = [1, 1, 1, 0]
                self.backbones1.append(BackboneClass(stage_index=i, in_dim=dim if i == 0 else layers[i-1], out_dim=layers[i], num_blocks=num_block[i],
                                 stride=1 if i == 0 else 2, ca_attentions=ca_attentions[i], ca_num_heads=ca_num_heads[i], sa_num_heads=sa_num_heads[i],
                                 mlp_ratio=mlp_ratios[i], qkv_bias=True,use_gn=use_gn))
                self.backbones2.append(BackboneClass(stage_index=i, in_dim=dim if i == 0 else layers[i-1], out_dim=layers[i], num_blocks=num_block[i],
                                 stride=1 if i == 0 else 2, ca_attentions=ca_attentions[i], ca_num_heads=ca_num_heads[i], sa_num_heads=sa_num_heads[i],
                                 mlp_ratio=mlp_ratios[i], qkv_bias=True,use_gn=use_gn))

            if backbones[0] == "MSCAN":                       ###dim一定要调整等于第一阶段的输出通道
                ###t：[32, , , ] block[3,3,5,2];     s:[64, , , ] block[2,2,4,2] ;
                ####b：[64, , , ] block[3, 3, 12, 3]  ;     l:[64, , , ] block[3, 5, 27, 3]  ;
                if mode == "t":
                    layers = [32, 64, 128, 256]
                    num_block = [3, 3, 5, 2]
                if mode == "s":
                    layers = [64, 128, 256, 512]
                    num_block = [2, 2, 4, 2]
                if mode == "b":
                    layers = [64, 128, 256, 512]
                    num_block = [3, 3, 12, 3]
                if mode == "l":
                    layers = [64, 128, 256, 512]
                    num_block = [3, 5, 27, 3]
                drop_path_rate = 0.1
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(num_block))]
                self.backbones1.append(BackboneClass(in_chans=dim if i == 0 else layers[i-1], embed_dim=layers[i], num_blocks=num_block[i],
                                                     drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],use_gn=use_gn))
                self.backbones2.append(BackboneClass(in_chans=dim if i == 0 else layers[i-1], embed_dim=layers[i], num_blocks=num_block[i],
                                                     drop_path_rate=dpr[sum(num_block[:i]):sum(num_block[:i + 1])],use_gn=use_gn))

            self.carms.append(CARM(dim=layers[i], time_step=time_step,size=(input_size//((2**i))),variant=variant,non=non1))

            use_gn1 = False                                                                                               ######融合模块、解码器没时间维度使用bn
            # d_ratio = [8, 4, 2, 1]  ####交叉融合 尺寸减小率
            d_ratio = [input_size//16, input_size//32, max(input_size//64,1), max(input_size//128,1)]  ####交叉融合 尺寸减小率
            self.scfms.append(
                SCFM(dim=layers[i], num_heads=layers[i]//32, d_ratio=d_ratio[i], reduction=1, use_gn=use_gn1,
                     non=non2, topk=topk))  ####### Stem输出不算的话这里要除2


        self.temporal_encoder1 = LTAE2d(
            in_channels=layers[-1],
            d_model=256,        ####尺寸
            n_head=16,                    ###layers[-1]//32
            mlp=[256, layers[-1]],
            return_att=True,
            d_k=4,                        ###一个头的qkv的通道数
        )
        self.temporal_encoder2 = LTAE2d(
            in_channels=layers[-1],
            d_model=256,        ####尺寸
            n_head=16,
            mlp=[256, layers[-1]],
            return_att=True,
            d_k=4,                        ###一个头的qkv的通道数
        )
        self.temporal_aggregator1 = Temporal_Aggregator(mode="att_group")
        self.temporal_aggregator2 = Temporal_Aggregator(mode="att_group")
        # ###temporal_aggregator 后接1*1
        # self.conv1x1_1 = nn.ModuleList([
        #     nn.Sequential(
        #         nn.Conv2d(layers[i], layers[i], kernel_size=1),  # 1x1 卷积，
        #         norm_layer(layers[i], use_gn=use_gn1),  # GroupNorm（或自定义 norm）
        #         nn.ReLU(inplace=True)
        #     )
        #     for i in range(3)  # 生成 3 个相同的分支
        # ])
        # self.conv1x1_2 = nn.ModuleList([
        #     nn.Sequential(
        #         nn.Conv2d(layers[i], layers[i], kernel_size=1),  # 1x1 卷积，
        #         norm_layer(layers[i], use_gn=use_gn1),  # GroupNorm（或自定义 norm）
        #         nn.ReLU(inplace=True)
        #     )
        #     for i in range(3)  # 生成 3 个相同的分支
        # ])


        # Decoder
        # 统一通道到fusedim
        fusedim = decode_dim
        if decoders == "FPN+":     ###逐层加
            try:
                from decoders.FPN_jiafa import ProgressiveDecoder as decoder  # 单独运行时
            except ImportError:
                from .decoders.FPN_jiafa import ProgressiveDecoder as decoder  # 作为包导入时
            self.decoder = decoder(channels=layers,use_gn=use_gn1,mode=upmode)

        if decoders == "EMCAD":
            try:
                from decoders.EMCAD import EMCAD as decoder
            except ImportError:
                from .decoders.EMCAD import EMCAD as decoder
            self.decoder = decoder(channels=layers[::-1], use_gn=use_gn1)   ##这个顺序是反的 深层到千层

        if decoders == "Unet":
            from .decoders.Unet import Decoder as decoder
            self.decoder = decoder(in_channels=layers, use_gn=use_gn1, mode=upmode)   ########['nearest', 'bilinear', 'learned-3x3','learned-3x3-zeropad']

        if decoders == "MLP":
            try:
                from decoders.MLPDecoder import DecoderHead as decoder
            except ImportError:
                from .decoders.MLPDecoder import DecoderHead as decoder
            self.decoder = decoder(in_channels=layers, embed_dim=fusedim, use_gn=use_gn1)

        if decoders == "MLPAlign":
            try:
                from decoders.MLPAlignDecoder import DecoderHead as decoder
            except ImportError:
                from .decoders.MLPAlignDecoder import DecoderHead as decoder
            self.decoder = decoder(in_channels=layers, embed_dim=fusedim, use_gn=use_gn1)

        if decoders == "UPernet":    ###跨层融合
            try:
                from decoders.UPernet import UPerHead as decoder
            except ImportError:
                from .decoders.UPernet import UPerHead as decoder
            self.decoder = decoder(in_channels=layers, channels=fusedim, use_gn=use_gn1)

        if decoders == "FPN":     ###统一通道，逐层加
            try:
                from decoders.fpn import FPNHead as decoder
            except ImportError:
                from .decoders.fpn import FPNHead as decoder
            self.decoder = decoder(in_channels=layers,channel=fusedim,use_gn=use_gn1,mode=upmode)

        if decoders == "DSC":              ####统一通道，逐层可分离卷积上采样+cat
            try:
                from decoders.DSC import FPNHead as decoder
            except ImportError:
                from .decoders.DSC import FPNHead as decoder
            self.decoder = decoder(in_channels=layers, unified=fusedim, use_gn=use_gn1)

        if decoders == "DSC+":              ####统一通道，逐层可分离卷积上采样+相加
            try:
                from decoders.DSC_plus import FPNHead as decoder
            except ImportError:
                from .decoders.DSC_plus import FPNHead as decoder
            self.decoder = decoder(in_channels=layers, unified=fusedim, use_gn=use_gn1)


        if decoders in ["FPN+", "EMCAD", "Unet"]:                ####这些是逐阶段融合 通道=layers[0] 可设置分类头
            self.out_conv = nn.Sequential(
                nn.Conv2d(layers[0], num_class, kernel_size=1, bias=True),
                norm_layer(num_class, use_gn=use_gn1),                                         ###  bu+relu
                nn.ReLU(inplace=True),
            )
        else:
            self.out_conv = nn.Sequential(
                nn.Conv2d(fusedim, num_class, kernel_size=1, bias=True),
                norm_layer(num_class, use_gn=use_gn1),                                         ###  bu+relu
                nn.ReLU(inplace=True),
            )
        # self.finup = Upsample(upmode, num_class)

        self.aux_head = aux_head
        if aux_head:
            if decoders in ["FPN+", "EMCAD", "Unet"]:
                ## ========================== 辅助头部分 ==========================
                self.aux_fuseconvs = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(layers[i+1], layers[0], kernel_size=3, padding=1, bias=True),
                        norm_layer(layers[0], use_gn1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(layers[0], num_class, kernel_size=1, padding=0, bias=True),
                        # norm_layer(num_class, use_gn=use_gn1),                                         ###  bu+relu
                        # nn.ReLU(inplace=True),
                    )   ####layers0 layers1 layers2 layers3
                    for i in range(3)
                ])

            if decoders in ["FPN", "DSC", "DSC+" ]:                                      ###这些通道比较多，相加 输出
                self.aux_fuseconvs = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(fusedim, layers[0], kernel_size=3, padding=1, bias=True),
                        norm_layer(layers[0], use_gn1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(layers[0], num_class, kernel_size=1, padding=0, bias=True),
                        norm_layer(num_class, use_gn=use_gn1),                                         ###  bu+relu
                        nn.ReLU(inplace=True),
                    )   ####layers0 layers1 layers2 layers3
                    for i in range(3)
                ])

    def reshape_BTCHW_to_BTCHW5(self, x_maps, B, T):
        """
        x_maps: list[Tensor], each tensor shape = (B*T, C, H, W)
        return: list[Tensor], each tensor shape = (B, T, C, H, W)
        """
        out = []
        for x in x_maps:
            BT, C, H, W = x.shape
            assert BT == B * T, f"BT={BT} != B*T={B * T}"
            x = x.view(B, T, C, H, W)
            out.append(x)
        return out

    def forward(self, x1, x2):
        if x1.dim() == 4:  # (B, C, H, W)                   ###只是用来判断mask
            B, C, H, W = x1.shape
            B, C2, H, W = x2.shape
            T = self.time_step  # 你的时间步长度
            # 扩展为 5 维
            input = x1.view(B, T, C//T, H, W)
            input2 = x2.view(B, T, C2//T, H, W)
        pad_mask = (
            (input == 0).all(dim=-1).all(dim=-1).all(dim=-1)
        )  # B, T    pad mask
        pad_mask2 = (
            (input2 == 0).all(dim=-1).all(dim=-1).all(dim=-1)
        )

        input_size = x1.shape[-2]
        # MultiConv Stem
        x1 = self.multi_conv1(x1)
        x2 = self.multi_conv2(x2)
        skip_connections = []

        # MultiConv 输出
        x1, x2 = self.carms[0](x1, x2)
        # fused = self.scfms[0](x1, x2)
        # skip_connections.append(fused)

        # Stage 循环
        x1_maps = []
        x2_maps = []
        for j in range(self.stages):  # j = 0,1,2,3
            i = j + 1
            x1 = self.backbones1[j](x1)
            x2 = self.backbones2[j](x2)
            x1, x2 = self.carms[i](x1, x2)
            x1_maps.append(x1)
            x2_maps.append(x2)

        # ============================
        # Temporal modeling
        # ============================
        x1_outs = []
        x2_outs = []
        x1_maps = self.reshape_BTCHW_to_BTCHW5(x1_maps, B, T)           ####改变维度
        x2_maps = self.reshape_BTCHW_to_BTCHW5(x2_maps, B, T)
        x1_deep, att1 = self.temporal_encoder1(
            x1_maps[-1],
            batch_positions=None,
            pad_mask=pad_mask
        )
        x2_deep, att2 = self.temporal_encoder2(
            x2_maps[-1],
            batch_positions=None,
            pad_mask=pad_mask2
        )
        x1_outs.append(x1_deep)
        x2_outs.append(x2_deep)
        # ---- 其余层：Temporal Aggregator ----
        for k in range(self.stages - 1):  # 0,1,2
            x1_k = self.temporal_aggregator1(
                x1_maps[k],
                pad_mask=pad_mask,
                attn_mask=att1
            )
            # x1_k = self.conv1x1_1[k](x1_k)
            x2_k = self.temporal_aggregator2(
                x2_maps[k],
                pad_mask=pad_mask2,
                attn_mask=att2
            )
            # x2_k = self.conv1x1_2[k](x2_k)
            x1_outs.append(x1_k)
            x2_outs.append(x2_k)

        # 当前顺序是 [deep, stage0, stage1, stage2]
        # 调整为 stage0 → stage3 + deep       由浅到深
        x1_outs = x1_outs[1:] + x1_outs[:1]
        x2_outs = x2_outs[1:] + x2_outs[:1]

        # ============================
        #  Fusion + Skip
        # ============================
        for j in range(self.stages):
            fused = self.scfms[j](x1_outs[j], x2_outs[j])
            skip_connections.append(fused)

        # Decoder
        # print(x.shape)             #####调试用的
        # print(skip_connections[-1].shape)
        # print(skip_connections[-2].shape)
        # print(skip_connections[-3].shape)
        # print(skip_connections[-4].shape)

        if self.decoders in ["FPN+", "EMCAD", "Unet", "FPN", "DSC", "DSC+"]:
            y3, y2, y1, fused = self.decoder(skip_connections)        ##### 注意顺序：通道 深 → 浅
            aux_feats = [y3, y2, y1]
        else:
            fused = self.decoder(skip_connections)


        out = self.out_conv(fused)               # (B, num_class, H/, W/)
        # if out.shape[-1] != input_size:
        #     # out = F.interpolate(out, size=(input_size, input_size), mode="bilinear", align_corners=False)    # (B, num_class, H, W)
        #     out = self.finup(out)
        # ========================== 仅训练时计算辅助头 ==========================
        if self.aux_head:
            if self.training:   # 只在训练阶段执行
                # 由深到浅提取
                aux3 = self.aux_fuseconvs[2](aux_feats[0])
                aux2 = self.aux_fuseconvs[1](aux_feats[1])
                aux1 = self.aux_fuseconvs[0](aux_feats[2])
                # print(aux4.shape,aux3.shape,aux2.shape,aux1.shape)
                aux3 = F.interpolate(aux3, size=(input_size, input_size), mode="bilinear",align_corners=False)
                aux2 = F.interpolate(aux2, size=(input_size, input_size), mode="bilinear",align_corners=False)
                aux1 = F.interpolate(aux1, size=(input_size, input_size), mode="bilinear",align_corners=False)
                return out, aux1, aux2, aux3
            else:
                return out
        else:
            return out



if __name__ == "__main__":            ########stem未做下采样
    from fvcore.nn import FlopCountAnalysis, flop_count_table, parameter_count
    from torchinfo import summary
    from thop import clever_format, profile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")    ####resnet  fasternet  biformer  PVTv2  swintrans
    model = Mynet(img_dim=36*10, sar_dim=36*3, dim=64, decode_dim=64 , decoders="Unet", input_size=64, use_gn=True, time_step=36, topk=[3/4,1/2], variant="C+T/S", non1=False,
                non2=False, stages=4, backbones="resnet", mode="0", num_layers=1, num_class=20, aux_head=False, upmode='learned-3x3-zeropad' ).to(device)
                                                                                             ###['nearest', 'bilinear', 'learned-3x3','learned-3x3-zeropad']
    # model=model.eval()
    print(model)

    img = torch.randn(1, 36*10, 64, 64).to(device)
    sar = torch.randn(1, 36*3, 64, 64).to(device)
    # img = torch.randn(1, 4, 256, 256).to(device)
    # sar = torch.randn(1, 1, 256, 256).to(device)
    output = model(img,sar)
    print(output.shape)
    # output, aux1, aux2, aux3 = model(img,sar)
    # print(output.shape, aux1.shape, aux2.shape, aux3.shape)
    # output, output_aux = model(img,sar)
    # print(output.shape, output_aux.shape)



    flops = FlopCountAnalysis(model, (img, sar))
    params = parameter_count(model)
    print(flop_count_table(flops))             #####表格

    summary(model, [img.shape, sar.shape])       ####尺寸

    flops, params = profile(model, (img, sar), verbose=False)        #### thop

    flops = flops * 2             ###一个 MAC（Multiply–Accumulate）算作 2 个 FLOPs（乘+加）
    flops, params = clever_format([flops, params], "%.4f")
    print('Total GFLOPS: %s' % flops)
    print('Total params: %s' % params)
