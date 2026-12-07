"""
Taken from https://github.com/TUM-LMF/MTLCC-pytorch/blob/master/src/models/convlstm/convlstm.py
authors: TUM-LMF
"""
import torch.nn as nn
from torch.autograd import Variable
import torch



####---------------------------------------------以下是TAE-----------------------------------------------
import copy

import numpy as np
import torch
import torch.nn as nn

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

class PositionalEncoder(nn.Module):
    def __init__(self, d, T=1000, repeat=None, offset=0):
        super(PositionalEncoder, self).__init__()
        self.d = d
        self.T = T
        self.repeat = repeat
        self.denom = torch.pow(
            T, 2 * (torch.arange(offset, offset + d).float() // 2) / d
        )
        self.updated_location = False

    def forward(self, batch_positions):
        if not self.updated_location:
            self.denom = self.denom.to(batch_positions.device)
            self.updated_location = True
        sinusoid_table = (
            batch_positions[:, :, None] / self.denom[None, None, :]
        )  # B x T x C
        sinusoid_table[:, :, 0::2] = torch.sin(sinusoid_table[:, :, 0::2])  # dim 2i
        sinusoid_table[:, :, 1::2] = torch.cos(sinusoid_table[:, :, 1::2])  # dim 2i+1

        if self.repeat is not None:
            sinusoid_table = torch.cat(
                [sinusoid_table for _ in range(self.repeat)], dim=-1
            )

        return sinusoid_table


class LTAE2d(nn.Module):
    def __init__(
        self,
        in_channels=128,
        n_head=16,
        d_k=4,
        mlp=[256, 128],
        dropout=0.2,
        d_model=256,
        T=1000,
        return_att=False,
        positional_encoding=False,                        #################
    ):
        """
        Lightweight Temporal Attention Encoder (L-TAE) for image time series.
        Attention-based sequence encoding that maps a sequence of images to a single feature map.
        A shared L-TAE is applied to all pixel positions of the image sequence.
        Args:
            in_channels (int): Number of channels of the input embeddings.
            n_head (int): Number of attention heads.
            d_k (int): Dimension of the key and query vectors.
            mlp (List[int]): Widths of the layers of the MLP that processes the concatenated outputs of the attention heads.
            dropout (float): dropout
            d_model (int, optional): If specified, the input tensors will first processed by a fully connected layer
                to project them into a feature space of dimension d_model.
            T (int): Period to use for the positional encoding.
            return_att (bool): If true, the module returns the attention masks along with the embeddings (default False)
            positional_encoding (bool): If False, no positional encoding is used (default True).
        """
        super(LTAE2d, self).__init__()
        self.in_channels = in_channels
        self.mlp = copy.deepcopy(mlp)
        self.return_att = return_att
        self.n_head = n_head

        if d_model is not None:
            self.d_model = d_model
            self.inconv = nn.Conv1d(in_channels, d_model, 1)
        else:
            self.d_model = in_channels
            self.inconv = None
        assert self.mlp[0] == self.d_model

        if positional_encoding:
            self.positional_encoder = PositionalEncoder(
                self.d_model // n_head, T=T, repeat=n_head
            )
        else:
            self.positional_encoder = None

        self.attention_heads = MultiHeadAttention(
            n_head=n_head, d_k=d_k, d_in=self.d_model
        )
        self.in_norm = nn.GroupNorm(
            num_groups=n_head,
            num_channels=self.in_channels,
        )
        self.out_norm = nn.GroupNorm(
            num_groups=n_head,
            num_channels=mlp[-1],
        )

        layers = []
        for i in range(len(self.mlp) - 1):
            layers.extend(
                [
                    nn.Linear(self.mlp[i], self.mlp[i + 1]),
                    nn.BatchNorm1d(self.mlp[i + 1]),
                    nn.ReLU(),
                ]
            )

        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, batch_positions=None, pad_mask=None, return_comp=False):
        sz_b, seq_len, d, h, w = x.shape
        if pad_mask is not None:
            pad_mask = (
                pad_mask.unsqueeze(-1)
                .repeat((1, 1, h))
                .unsqueeze(-1)
                .repeat((1, 1, 1, w))
            )  # BxTxHxW
            pad_mask = (
                pad_mask.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
            )

        out = x.permute(0, 3, 4, 1, 2).contiguous().view(sz_b * h * w, seq_len, d)
        out = self.in_norm(out.permute(0, 2, 1)).permute(0, 2, 1)

        if self.inconv is not None:
            out = self.inconv(out.permute(0, 2, 1)).permute(0, 2, 1)

        if self.positional_encoder is not None:
            bp = (
                batch_positions.unsqueeze(-1)
                .repeat((1, 1, h))
                .unsqueeze(-1)
                .repeat((1, 1, 1, w))
            )  # BxTxHxW
            bp = bp.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
            out = out + self.positional_encoder(bp)

        out, attn = self.attention_heads(out, pad_mask=pad_mask)

        out = (
            out.permute(1, 0, 2).contiguous().view(sz_b * h * w, -1)
        )  # Concatenate heads
        out = self.dropout(self.mlp(out))
        out = self.out_norm(out) if self.out_norm is not None else out
        out = out.view(sz_b, h, w, -1).permute(0, 3, 1, 2)

        attn = attn.view(self.n_head, sz_b, h, w, seq_len).permute(
            0, 1, 4, 2, 3
        )  # head x b x t x h x w

        if self.return_att:
            return out, attn
        else:
            return out


class LTAE2d_3(nn.Module):
    def __init__(
        self,
        in_channels=128,
        n_head=16,
        d_k=4,
        mlp=[256, 128],
        dropout=0.2,
        d_model=256,
        T=1000,
        return_att=False,
        positional_encoding=False,                        #################
        attn_4 = False
    ):
        """
        Lightweight Temporal Attention Encoder (L-TAE) for image time series.
        Attention-based sequence encoding that maps a sequence of images to a single feature map.
        A shared L-TAE is applied to all pixel positions of the image sequence.
        Args:
            in_channels (int): Number of channels of the input embeddings.
            n_head (int): Number of attention heads.
            d_k (int): Dimension of the key and query vectors.
            mlp (List[int]): Widths of the layers of the MLP that processes the concatenated outputs of the attention heads.
            dropout (float): dropout
            d_model (int, optional): If specified, the input tensors will first processed by a fully connected layer
                to project them into a feature space of dimension d_model.
            T (int): Period to use for the positional encoding.
            return_att (bool): If true, the module returns the attention masks along with the embeddings (default False)
            positional_encoding (bool): If False, no positional encoding is used (default True).
        """
        super(LTAE2d_3, self).__init__()
        self.in_channels = in_channels
        self.mlp = copy.deepcopy(mlp)
        self.return_att = return_att
        self.n_head = n_head

        if d_model is not None:
            self.d_model = d_model
            self.inconv = nn.Conv1d(in_channels, d_model, 1)
        else:
            self.d_model = in_channels
            self.inconv = None
        assert self.mlp[0] == self.d_model

        if positional_encoding:
            self.positional_encoder = PositionalEncoder(
                self.d_model // n_head, T=T, repeat=n_head
            )
        else:
            self.positional_encoder = None

        self.attention_heads = MultiHeadAttention(
            n_head=n_head, d_k=d_k, d_in=self.d_model, attn_4 = attn_4
        )
        self.in_norm = nn.GroupNorm(
            num_groups=n_head,
            num_channels=self.in_channels,
        )
        self.out_norm = nn.GroupNorm(
            num_groups=n_head,
            num_channels=mlp[-1],
        )

        layers = []
        for i in range(len(self.mlp) - 1):
            layers.extend(
                [
                    nn.Linear(self.mlp[i], self.mlp[i + 1]),
                    nn.BatchNorm1d(self.mlp[i + 1]),
                    nn.ReLU(),
                ]
            )

        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn4=None, batch_positions=None, pad_mask=None, return_comp=False):
        sz_b, seq_len, d, h, w = x.shape
        if pad_mask is not None:
            pad_mask = (
                pad_mask.unsqueeze(-1)
                .repeat((1, 1, h))
                .unsqueeze(-1)
                .repeat((1, 1, 1, w))
            )  # BxTxHxW
            pad_mask = (
                pad_mask.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
            )

        out = x.permute(0, 3, 4, 1, 2).contiguous().view(sz_b * h * w, seq_len, d)
        out = self.in_norm(out.permute(0, 2, 1)).permute(0, 2, 1)

        if self.inconv is not None:
            out = self.inconv(out.permute(0, 2, 1)).permute(0, 2, 1)

        if self.positional_encoder is not None:
            bp = (
                batch_positions.unsqueeze(-1)
                .repeat((1, 1, h))
                .unsqueeze(-1)
                .repeat((1, 1, 1, w))
            )  # BxTxHxW
            bp = bp.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
            out = out + self.positional_encoder(bp)

        out, attn = self.attention_heads(out, pad_mask=pad_mask, attn4=attn4)

        out = (
            out.permute(1, 0, 2).contiguous().view(sz_b * h * w, -1)
        )  # Concatenate heads
        out = self.dropout(self.mlp(out))
        out = self.out_norm(out) if self.out_norm is not None else out
        out = out.view(sz_b, h, w, -1).permute(0, 3, 1, 2)

        attn = attn.view(self.n_head, sz_b, h, w, seq_len).permute(
            0, 1, 4, 2, 3
        )  # head x b x t x h x w

        if self.return_att:
            return out, attn
        else:
            return out

class MultiHeadAttention(nn.Module):
    """Multi-Head Attention module
    Modified from github.com/jadore801120/attention-is-all-you-need-pytorch
    """

    def __init__(self, n_head, d_k, d_in, attn_4=False):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_in = d_in

        self.Q = nn.Parameter(torch.zeros((n_head, d_k))).requires_grad_(True)
        nn.init.normal_(self.Q, mean=0, std=np.sqrt(2.0 / (d_k)))

        self.fc1_k = nn.Linear(d_in, n_head * d_k)
        nn.init.normal_(self.fc1_k.weight, mean=0, std=np.sqrt(2.0 / (d_k)))

        self.attention = ScaledDotProductAttention(temperature=np.power(d_k, 0.5), attn_4=attn_4)

    def forward(self, v, attn4=None, pad_mask=None, return_comp=False):
        d_k, d_in, n_head = self.d_k, self.d_in, self.n_head
        sz_b, seq_len, _ = v.size()

        q = torch.stack([self.Q for _ in range(sz_b)], dim=1).view(
            -1, d_k
        )  # (n*b) x d_k

        k = self.fc1_k(v).view(sz_b, seq_len, n_head, d_k)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, seq_len, d_k)  # (n*b) x lk x dk

        if pad_mask is not None:
            pad_mask = pad_mask.repeat(
                (n_head, 1)
            )  # replicate pad_mask for each head (nxb) x lk

        v = torch.stack(v.split(v.shape[-1] // n_head, dim=-1)).view(
            n_head * sz_b, seq_len, -1
        )
        if return_comp:
            output, attn, comp = self.attention(
                q, k, v, pad_mask=pad_mask, return_comp=return_comp, attn4=attn4
            )
        else:
            output, attn = self.attention(
                q, k, v, pad_mask=pad_mask, return_comp=return_comp, attn4=attn4
            )
        attn = attn.view(n_head, sz_b, 1, seq_len)
        attn = attn.squeeze(dim=2)

        output = output.view(n_head, sz_b, 1, d_in // n_head)
        output = output.squeeze(dim=2)

        if return_comp:
            return output, attn, comp
        else:
            return output, attn


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention
    Modified from github.com/jadore801120/attention-is-all-you-need-pytorch
    """

    def __init__(self, temperature, attn_dropout=0.1, attn_4=False):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)
        self.attn_4 = attn_4
        if attn_4:
            # 可学习融合参数（logit 形式）
            self.attn_a = nn.Parameter(torch.tensor(0.0))

    def forward(self, q, k, v, attn4=None, pad_mask=None, return_comp=False):
        attn = torch.matmul(q.unsqueeze(1), k.transpose(1, 2))
        attn = attn / self.temperature
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(1), -1e3)
        if return_comp:
            comp = attn
        # compat = attn
        attn = self.softmax(attn)
        attn = self.dropout(attn)
        if self.attn_4 and attn4 is not None :
            a = torch.sigmoid(self.attn_a)               # a ∈ (0,1)
            b = 1.0 - a
            attn = a * attn + b * attn4                                 ###attn4提前上采样
            # 再做一次归一化（非常重要）
            attn = attn / (attn.sum(dim=2, keepdim=True) + 1e-6)
        output = torch.matmul(attn, v)

        if return_comp:
            return output, attn, comp
        else:
            return output, attn


class Temporal_Aggregator(nn.Module):
    def __init__(self, mode="mean"):
        super(Temporal_Aggregator, self).__init__()
        self.mode = mode

    def forward(self, x, pad_mask=None, attn_mask=None):
        if pad_mask is not None and pad_mask.any():
            if self.mode == "att_group":
                n_heads, b, t, h, w = attn_mask.shape
                attn = attn_mask.view(n_heads * b, t, h, w)

                if x.shape[-2] > w:
                    attn = nn.Upsample(
                        size=x.shape[-2:], mode="bilinear", align_corners=False
                    )(attn)
                else:
                    attn = nn.AvgPool2d(kernel_size=w // x.shape[-2])(attn)

                attn = attn.view(n_heads, b, t, *x.shape[-2:])
                attn = attn * (~pad_mask).float()[None, :, :, None, None]

                out = torch.stack(x.chunk(n_heads, dim=2))  # hxBxTxC/hxHxW
                out = attn[:, :, :, None, :, :] * out
                out = out.sum(dim=2)  # sum on temporal dim -> hxBxC/hxHxW
                out = torch.cat([group for group in out], dim=1)  # -> BxCxHxW
                return out
            elif self.mode == "att_mean":
                attn = attn_mask.mean(dim=0)  # average over heads -> BxTxHxW
                attn = nn.Upsample(
                    size=x.shape[-2:], mode="bilinear", align_corners=False
                )(attn)
                attn = attn * (~pad_mask).float()[:, :, None, None]
                out = (x * attn[:, :, None, :, :]).sum(dim=1)
                return out
            elif self.mode == "mean":
                out = x * (~pad_mask).float()[:, :, None, None, None]
                out = out.sum(dim=1) / (~pad_mask).sum(dim=1)[:, None, None, None]
                return out
        else:
            if self.mode == "att_group":
                n_heads, b, t, h, w = attn_mask.shape
                attn = attn_mask.view(n_heads * b, t, h, w)
                if x.shape[-2] > w:
                    attn = nn.Upsample(
                        size=x.shape[-2:], mode="bilinear", align_corners=False
                    )(attn)
                else:
                    attn = nn.AvgPool2d(kernel_size=w // x.shape[-2])(attn)
                attn = attn.view(n_heads, b, t, *x.shape[-2:])
                out = torch.stack(x.chunk(n_heads, dim=2))  # hxBxTxC/hxHxW
                out = attn[:, :, :, None, :, :] * out
                out = out.sum(dim=2)  # sum on temporal dim -> hxBxC/hxHxW
                out = torch.cat([group for group in out], dim=1)  # -> BxCxHxW
                return out
            elif self.mode == "att_mean":
                attn = attn_mask.mean(dim=0)  # average over heads -> BxTxHxW
                attn = nn.Upsample(
                    size=x.shape[-2:], mode="bilinear", align_corners=False
                )(attn)
                out = (x * attn[:, :, None, :, :]).sum(dim=1)
                return out
            elif self.mode == "mean":
                return x.mean(dim=1)













####---------------------------------------------以下是conv-lstm-----------------------------------------------
class ConvGRUCell(nn.Module):              ####ConvGRU
    def __init__(self, input_size, input_dim, hidden_dim, kernel_size, bias):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        padding = (kernel_size[0]//2, kernel_size[1]//2)
        # 用一个卷积同时生成更新门 z 和重置门 r 的预激活
        self.conv_zr = nn.Conv2d(in_channels=input_dim+hidden_dim, out_channels=2*hidden_dim,
                                 kernel_size=kernel_size, padding=padding, bias=bias)
        # 用另一个卷积生成候选隐藏态 h~
        self.conv_h = nn.Conv2d(in_channels=input_dim+hidden_dim, out_channels=hidden_dim,
                                kernel_size=kernel_size, padding=padding, bias=bias)
    def forward(self, x, h_prev):
        self.height, self.width = x.shape[-2:]
        # x: (B, C, H, W), h_prev: (B, hidden_dim, H, W)
        combined = torch.cat([x, h_prev], dim=1)
        zr = self.conv_zr(combined)
        z, r = torch.split(zr, self.hidden_dim, dim=1)
        z = torch.sigmoid(z)
        r = torch.sigmoid(r)
        combined2 = torch.cat([x, r * h_prev], dim=1)
        h_tilde = torch.tanh(self.conv_h(combined2))
        h_next = (1 - z) * h_prev + z * h_tilde
        return h_next
    def init_hidden(self, batch_size, device):
        return torch.zeros(batch_size, self.hidden_dim, self.height, self.width, device=device)


class ConvLSTMCell(nn.Module):
    def __init__(self, input_size, input_dim, hidden_dim, kernel_size, bias):
        """
        Initialize ConvLSTM cell.

        Parameters
        ----------
        input_size: (int, int)
            Height and width of input tensor as (height, width).
        input_dim: int
            Number of channels of input tensor.
        hidden_dim: int
            Number of channels of hidden state.
        kernel_size: (int, int)
            Size of the convolutional kernel.
        bias: bool
            Whether or not to add the bias.
        """

        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.kernel_size = kernel_size
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.bias = bias

        #   卷积形式3选1  下面
        self.conv = nn.Conv2d(                                           #########普通卷积  计算量大
            in_channels=self.input_dim + self.hidden_dim,
            out_channels=4 * self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias,
        )
        # self.DWconv = nn.Sequential(nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,             ####DW+1*1
        #                                       out_channels=4 * self.hidden_dim,kernel_size=self.kernel_size,
        #                                       padding=self.padding,groups=self.input_dim),
        #                             nn.Conv2d(in_channels=4 * self.hidden_dim,
        #                                       out_channels=4 * self.hidden_dim,kernel_size=1))
        # self.Groupcov=nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,                      ####分组卷积，最少参量
        #                        out_channels=4 * self.hidden_dim,
        #                        kernel_size=self.kernel_size,
        #                        padding=self.padding, groups=16)


    def forward(self, input_tensor, cur_state):
        self.height, self.width = input_tensor.shape[-2:]
        h_cur, c_cur = cur_state

        combined = torch.cat(
            [input_tensor, h_cur], dim=1
        )  # concatenate along channel axis
        ##--------
        combined_conv = self.conv(combined)                                  #### 卷积形式3选1  在上面   ###########
        # combined_conv = self.DWconv(combined)
        # combined_conv = self.Groupcov(combined)
        ###---------
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next

    def init_hidden(self, batch_size, device, x):
        self.height, self.width = x.shape[-2:]
        return (
            Variable(
                torch.zeros(batch_size, self.hidden_dim, self.height, self.width)
            ).to(device),
            Variable(
                torch.zeros(batch_size, self.hidden_dim, self.height, self.width)
            ).to(device),
        )

###LSTM 当骨干的时候 应该输出的是 B T C H W即最后一层layer的隐藏层layer_output_list[-1]
class ConvLSTM(nn.Module):     ####B T C H W   按照T分割成T个 B C H W分别输入LSTMcell
    def __init__(
        self,
        input_size,
        input_dim,
        time_step,
        hidden_dim,
        kernel_size,
        num_layers=1,
        batch_first=True,
        bias=True,
        return_all_layers=False,
        dropout=0.0,
    ):
        super(ConvLSTM, self).__init__()

        self._check_kernel_size_consistency(kernel_size)
        self.time_step = time_step

        # Make sure that both `kernel_size` and `hidden_dim` are lists having len == num_layers
        kernel_size = self._extend_for_multilayer(kernel_size, num_layers)
        hidden_dim = self._extend_for_multilayer(hidden_dim, num_layers)
        if not len(kernel_size) == len(hidden_dim) == num_layers:
            raise ValueError("Inconsistent list length.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.bias = bias
        self.return_all_layers = return_all_layers

        cell_list = []
        for i in range(0, self.num_layers):
            cur_input_dim = self.input_dim if i == 0 else self.hidden_dim[i - 1]

            cell_list.append(
                ConvLSTMCell(input_size=input_size,
                    input_dim=cur_input_dim,
                    hidden_dim=self.hidden_dim[i],
                    kernel_size=self.kernel_size[i],
                    bias=self.bias,
                )
            )

        self.cell_list = nn.ModuleList(cell_list)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, input_tensor, hidden_state=None, pad_mask=None):
        """

        Parameters
        ----------
        input_tensor: todo
            5-D Tensor either of shape (t, b, c, h, w) or (b, t, c, h, w)
        hidden_state: todo
            None. todo implement stateful
        pad_maks (b , t)
        Returns
        -------
        last_state_list, layer_output
        """
        self.height, self.width = input_tensor.shape[-2:]
        if not self.batch_first:
            # (t, b, c, h, w) -> (b, t, c, h, w)
            input_tensor=input_tensor.permute(1, 0, 2, 3, 4)

        # 判断输入维度
        if input_tensor.dim() == 4:  # (B_T, C, H, W)
            B, C, H, W = input_tensor.shape
            T = self.time_step  # 你的时间步长度
            # 扩展为 5 维
            input_tensor = input_tensor.view(B//T, T, C, H, W)
            # 如果原来的 C 不可整除 T，可以考虑 repeat 或 interpolate，这里假设可以整除

        # Implement stateful ConvLSTM
        if hidden_state is not None:
            raise NotImplementedError()
        else:
            hidden_state = self._init_hidden(
                batch_size=input_tensor.size(0), device=input_tensor.device, x=input_tensor
            )

        layer_output_list = []
        last_state_list = []

        seq_len = input_tensor.size(1)
        cur_layer_input = input_tensor

        for layer_idx in range(self.num_layers):

            h, c = hidden_state[layer_idx]
            output_inner = []
            for t in range(seq_len):
                h, c = self.cell_list[layer_idx](
                    input_tensor=cur_layer_input[:, t, :, :, :], cur_state=[h, c]
                )
                output_inner.append(h)

            layer_output = torch.stack(output_inner, dim=1)
            if pad_mask is not None:
                last_positions = (~pad_mask).sum(dim=1) - 1
                layer_output = layer_output[:, last_positions, :, :, :]

            cur_layer_input = layer_output

            layer_output_list.append(layer_output)
            last_state_list.append([h, c])

        if not self.return_all_layers:
            layer_output_list = layer_output_list[-1:]
            last_state_list = last_state_list[-1:]

        # return layer_output_list, last_state_list
        # return self.dropout(last_state_list[-1][0])
        return last_state_list[-1][0]

    # layer_output_list，它保存了每一层的输出序列：
    # layer_output_list = [
    #     layer0_output,            # (b, t, hidden_dim[0], H, W)
    #     layer1_output,            # (b, t, hidden_dim[1], H, W)
    #     ...

    # # last_state_list 是一个 list，长度 = num_layers
    # last_state_list = [
    #     [h, c],  # layer 0 的最后 hidden 和 cell
    #     [h, c],  # layer 1 的最后 hidden 和 cell            #(B h_dim H W)
    #     ...
    # ]
    # states[0] = [h, c]，表示第0层的最终(h, c)
    # states[0][0] = h，是第0层的最后hiddenstate
    # states[0][1] = c，是第0层的最后cell
    # state如果你有2层
    # ConvLSTM(num_layers=2)：states[0]是第一层的最后(h, c)
    # states[1]是第二层的最后(h, c)

    # 例如a = a[0][:, -1,:,:,:]   b = b[0][0]  是一个东西都是第0层的最后h 隐藏层

    def _init_hidden(self, batch_size, device,x):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.cell_list[i].init_hidden(batch_size, device,x))
        return init_states

    @staticmethod
    def _check_kernel_size_consistency(kernel_size):
        if not (
            isinstance(kernel_size, tuple)
            or (
                isinstance(kernel_size, list)
                and all([isinstance(elem, tuple) for elem in kernel_size])
            )
        ):
            raise ValueError("`kernel_size` must be tuple or list of tuples")

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        if not isinstance(param, list):
            param = [param] * num_layers
        return param


# # LSTMblock提取中间特征，B T C H W，并且下采样至B*T 2C H/2 W/2
class ConvLSTMBlock(nn.Module):
    def __init__(self, input_size, input_dim, hidden_dim, kernel_size=(3, 3), time_step=3, num_layers=1, down=True):
        super(ConvLSTMBlock, self).__init__()
        self.time_step = time_step
        self.lstm = ConvLSTM(input_size=input_size, input_dim=input_dim, hidden_dim=hidden_dim, kernel_size=kernel_size, time_step=time_step,
                         num_layers=num_layers)

        # 下采样卷积：将通道数从 C -> 2*C，kernel_size=3，stride=2，padding=1
        #   这里通道翻倍可以从lstm里的hidden_dim翻倍，然后再通过这个下采样，但是通道不翻倍
        self.down = down
        if down:
            self.downsample_conv = nn.Conv2d(in_channels=hidden_dim,
                                         out_channels=hidden_dim,
                                         kernel_size=3,
                                         stride=2,
                                         padding=1)
            self.bn = nn.GroupNorm(16, hidden_dim)         ####通道数
        # self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        # 从 ConvLSTM 的输出列表中取出最后一层 [B, T, C, H, W]
        layer_output_list, _ = self.lstm(x)
        last_layer_out = layer_output_list[-1]                      ###最后一层的输出h
        B, T, C, H, W = last_layer_out.shape
        # 合并批次和时间维度 -> [B*T, C, H, W]
        x = last_layer_out.view(B * T, C, H, W)
        if self.down:
            # 卷积下采样，输出形状 [B*T, 2*C, H/2, W/2]
            x = self.downsample_conv(x)
            x = self.bn(x)
        # x = self.relu(x)
        return x       # 形状: [B*T, 2*C, H/2, W/2]

class ConvLSTM_Seg(nn.Module):
    def __init__(
        self, num_classes, time_step, input_size, input_dim, hidden_dim, kernel_size,num_layers, pad_value=0
    ):
        super(ConvLSTM_Seg, self).__init__()
        self.time_step = time_step
        self.convlstm_encoder = ConvLSTM(
            input_dim=input_dim,
            input_size=input_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            kernel_size=kernel_size,
            return_all_layers=False,
        )
        self.classification_layer = nn.Conv2d(
            in_channels=hidden_dim,
            out_channels=num_classes,
            kernel_size=kernel_size,
            padding=1,
        )
        self.pad_value = pad_value

    def forward(self, input, batch_positions=None):
        pad_mask = (
            (input == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)
        )  # BxT pad mask
        pad_mask = pad_mask if pad_mask.any() else None
        # 判断输入维度
        if input.dim() == 4:  # (B, C, H, W)
            B, C, H, W = input.shape
            T = self.time_step  # 你的时间步长度
            # 扩展为 5 维
            input = input.view(B, T, C//T, H, W)
            # 如果原来的 C 不可整除 T，可以考虑 repeat 或 interpolate，这里假设可以整除

        _, states = self.convlstm_encoder(input, pad_mask=pad_mask)
        out = states[0][1]  # take last cell state as embedding
        out = self.classification_layer(out)

        return out


class BConvLSTM_Seg(nn.Module):       ###双向
    def __init__(
        self, num_classes, time_step, input_size, input_dim, hidden_dim, kernel_size, num_layers, pad_value=0
    ):
        super(BConvLSTM_Seg, self).__init__()
        self.time_step = time_step
        self.convlstm_forward = ConvLSTM(
            input_dim=input_dim,
            input_size=input_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            kernel_size=kernel_size,
            return_all_layers=False,
            time_step=time_step
        )
        self.convlstm_backward = ConvLSTM(
            input_dim=input_dim,
            input_size=input_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            kernel_size=kernel_size,
            return_all_layers=False,
            time_step=time_step
        )
        self.classification_layer = nn.Conv2d(
            in_channels=2 * hidden_dim,
            out_channels=num_classes,
            kernel_size=kernel_size,
            padding=1,
        )
        self.pad_value = pad_value

    def forward(self, input, batch_posistions=None):
        pad_mask = (
            (input == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)
        )  # BxT pad mask
        pad_mask = pad_mask if pad_mask.any() else None

        # 判断输入维度
        if input.dim() == 4:  # (B, C, H, W)
            B, C, H, W = input.shape
            T = self.time_step  # 你的时间步长度
            # 扩展为 5 维
            input = input.view(B, T, C//T, H, W)
            # 如果原来的 C 不可整除 T，可以考虑 repeat 或 interpolate，这里假设可以整除

        # FORWARD
        _, forward_states = self.convlstm_forward(input, pad_mask=pad_mask)
        out = forward_states[0][1]  # take last cell state as embedding

        # BACKWARD
        x_reverse = torch.flip(input, dims=[1])
        if pad_mask is not None:
            pmr = torch.flip(pad_mask.float(), dims=[1]).bool()
            x_reverse = torch.masked_fill(x_reverse, pmr[:, :, None, None, None], 0)
            # Fill leading padded positions with 0s
        _, backward_states = self.convlstm_backward(x_reverse)

        out = torch.cat([out, backward_states[0][1]], dim=1)
        out = self.classification_layer(out)
        return out


class BConvLSTM(nn.Module):
    def __init__(self, input_size, input_dim, hidden_dim, kernel_size):
        super(BConvLSTM, self).__init__()
        self.convlstm_forward = ConvLSTM(
            input_dim=input_dim,
            input_size=input_size,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
            return_all_layers=False,
        )
        self.convlstm_backward = ConvLSTM(
            input_dim=input_dim,
            input_size=input_size,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
            return_all_layers=False,
        )

    def forward(self, input, pad_mask=None):
        # FORWARD
        _, forward_states = self.convlstm_forward(input, pad_mask=pad_mask)
        out = forward_states[0][1]  # take last cell state as embedding

        # BACKWARD
        x_reverse = torch.flip(input, dims=[1])
        if pad_mask is not None:
            pmr = torch.flip(pad_mask.float(), dims=[1]).bool()
            x_reverse = torch.masked_fill(x_reverse, pmr[:, :, None, None, None], 0)
            # Fill leading padded positions with 0s
        _, backward_states = self.convlstm_backward(x_reverse)

        out = torch.cat([out, backward_states[0][1]], dim=1)
        return out

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # img = torch.rand(1, 4, 256, 256).to(device)

    #convLSTM模块
    ###LSTM 当骨干的时候 应该输出的是 B T C H W即最后一层layer的隐藏层layer_output_list[-1]
    # model = ConvLSTM(input_size=(128, 128), input_dim=6, hidden_dim=64, kernel_size=(3,3),time_step=3, num_layers=4).to(device)
    # img = torch.rand(2, 3, 6, 128, 128).to(device)
    # img = torch.rand(1, 18, 128, 128).to(device)
    # output,b = model(img)
    # output0 = output[-1][:, -1,:,:,:]
    # b = b[-1][0]                                  # 第一位是第几层   第二代表（h，c）  最终输出c B T H W
    # print(f"Output shape: {output[-1].shape}")       ###模块堆叠的中间层输出 B T C H W
    # print(f"Output shape: {output0.shape}")
    # print(f"Output shape: {b.shape}")
    # print(f"相减{output0-b}")

    # # LSTMblock提取中间特征，B T C H W，并且下采样至B*T 2C H/2 W/2
    model = ConvLSTMBlock(input_size=(128,128), input_dim=8, hidden_dim=64, kernel_size=(3, 3), time_step=3, num_layers=2).to(device)
    model = BConvLSTM_Seg(num_classes=2, time_step=3, input_size=(128,128), input_dim=8, hidden_dim=88,kernel_size=(3, 3), num_layers=2).to(device)
    # img = torch.rand(2, 3, 6, 128, 128).to(device)
    # img = torch.rand(2, 3, 64, 128, 128).to(device)
    img = torch.rand(2, 24, 128, 128).to(device)
    output = model(img)
    print(f"Output shape: {output.shape}")


    ## 分类 语义分割
    # model = ConvLSTM_Seg(num_classes=2, time_step=3, input_size=(128,128), input_dim=6, hidden_dim=64,
    #                      kernel_size=(3,3), num_layers=4, pad_value=0).to(device)
    # model = BConvLSTM_Seg(num_classes=2, time_step=3, input_size=(128,128), input_dim=6, hidden_dim=64,
    #                       kernel_size=(3,3), num_layers=4, pad_value=0).to(device)
    # img = torch.rand(2, 18, 128, 128).to(device)
    # output = model(img)
    # print(f"Output shape: {output.shape}")