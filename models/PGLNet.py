import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial
from torch.nn.init import _calculate_fan_in_and_fan_out
from timm.models.layers import to_2tuple, trunc_normal_

class DSConv(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=None, d=1, bias=False):
        super().__init__()
        if p is None:
            p = (d * (k - 1)) // 2
        self.dw = nn.Conv2d(
            c_in, c_in, kernel_size=k, stride=s,
            padding=p, dilation=d, groups=c_in, bias=bias
        )
        self.pw = nn.Conv2d(c_in, c_out, 1, 1, 0, bias=bias)
        self.bn = nn.BatchNorm2d(c_out) 
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.bn(x)
        x = self.dw(x)
        x = self.pw(x)
        return self.act(x)

class GateLayer(nn.Module):
    def __init__(self, net_depth, dim, kernel_size=3, gate_act=nn.Sigmoid):
        super().__init__()
        self.dim = dim

        self.net_depth = net_depth
        self.kernel_size = kernel_size
        self.reduction_dim = max(4, dim//8)
        
        self.Wv = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim, padding_mode='reflect'),
        )

        self.Wg = nn.Sequential(
            nn.Conv2d(dim, self.reduction_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.reduction_dim, dim, 1),
            gate_act() if gate_act in [nn.Sigmoid, nn.Tanh] else gate_act(inplace=True)
        )

        self.proj = DSConv(dim, dim, kernel_size, 1, kernel_size//2, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            gain = (8 * self.net_depth) ** (-1/4)
            fan_in, fan_out = _calculate_fan_in_and_fan_out(m.weight)
            std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
            trunc_normal_(m.weight, std=std)

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, X):
        out = self.Wv(X) * self.Wg(X)
        out = self.proj(out)
        return out


class ResidualDualScaleGate(GateLayer):
    def __init__(self, net_depth, dim, kernel_size=5, gate_act=nn.Sigmoid):
        if kernel_size != 5 or gate_act is not nn.Sigmoid:
            raise ValueError('Residual dual-scale gating requires kernel_size=5 and Sigmoid')
        super().__init__(net_depth, dim, kernel_size, gate_act)
        self.detail = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, padding_mode='reflect')
        self.detail.apply(self._init_weights)
        self.detail_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        shared = self.Wv[0](x)
        weight = self.Wg(x)
        original = self.Wv[1](shared) * weight
        correction = self.detail(shared) * (1.0 - weight)
        return self.proj(original + self.detail_scale * correction)


class ComplementaryGateLayer(nn.Module):
    """PGL-Net GateLayer variant with shared projection and two local scales.

    The outer DAMBlock supplies normalization and the residual connection.
    fusion='mean' is the parameter-matched static-fusion ablation: the gate
    remains registered but is not evaluated or used in that forward path.
    """
    def __init__(self, net_depth, dim, kernel_size=5, gate_act=nn.Sigmoid,
                 fusion='complementary'):
        super().__init__()
        if gate_act is not nn.Sigmoid:
            raise ValueError('Complementary gating requires Sigmoid weights')
        if kernel_size != 5 or fusion not in ('complementary', 'mean'):
            raise ValueError('Expected kernel_size=5 and complementary/mean fusion')
        self.net_depth = net_depth
        self.fusion = fusion
        self.shared = nn.Conv2d(dim, dim, 1)
        self.detail = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, padding_mode='reflect')
        self.context = nn.Conv2d(dim, dim, 5, padding=2, groups=dim, padding_mode='reflect')
        q = max(4, dim // 8)
        self.gate = nn.Sequential(nn.Conv2d(dim, q, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(q, dim, 1), nn.Sigmoid())
        self.proj = DSConv(dim, dim, 5, 1, 2, 1)
        self.apply(self._init_weights)
        if fusion == 'mean':
            self.gate.requires_grad_(False)

    # Same depth-dependent initialization rule as the original GateLayer.
    _init_weights = GateLayer._init_weights

    def forward(self, x):
        shared = self.shared(x)
        detail, context = self.detail(shared), self.context(shared)
        if self.fusion == 'mean':
            fused = 0.5 * (detail + context)
        else:
            weight = self.gate(x)
            fused = weight * detail + (1.0 - weight) * context
        return self.proj(fused)


class DAMBlock(nn.Module):
    def __init__(self, net_depth, dim, kernel_size=3, conv_layer=GateLayer, norm_layer=nn.BatchNorm2d, gate_act=nn.Sigmoid):
        super().__init__()
        self.norm = norm_layer(dim)
        self.conv = conv_layer(net_depth, dim, kernel_size, gate_act)
    
    def forward(self, x):
        identity = x
        x = self.norm(x)
        x = self.conv(x)
        x = identity + x
        return x


class BasicLayer(nn.Module):
    def __init__(self, net_depth, dim, depth, kernel_size=3, 
                 conv_layer=GateLayer, norm_layer=nn.BatchNorm2d, gate_act=nn.Sigmoid):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.blocks = nn.ModuleList([
            DAMBlock(net_depth, dim, kernel_size, conv_layer, norm_layer, gate_act)
            for i in range(depth)
        ])

    def forward(self, x):
        out = x
        for blk in self.blocks:
            out = blk(out)
        return out


class PatchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = patch_size

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=patch_size,
                              padding=(kernel_size-patch_size+1)//2, padding_mode='reflect')

    def forward(self, x):
        x = self.proj(x)
        return x


class PatchUnEmbed(nn.Module):
    def __init__(self, patch_size=4, out_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.out_chans = out_chans
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = 1

        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans*patch_size**2, kernel_size=kernel_size,
                      padding=kernel_size//2, padding_mode='reflect'),
            nn.PixelShuffle(patch_size)
        )

    def forward(self, x):
        x = self.proj(x)
        return x


class PAFusion(nn.Module):
    def __init__(self, dim, height=2, reduction=8):
        super(PAFusion, self).__init__()
        self.dim = dim
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Independent PWConv (1x1 Conv) for Encoder and Decoder features
        self.pw_enc = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.pw_dec = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        
        self.act = nn.ReLU(inplace=True)
        
        self.final_conv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)

    def forward(self, in_feats):
        
        up_feat = in_feats[0]
        skip_feat = in_feats[1]
        
        gap_up = self.avg_pool(up_feat)     # (B, C, 1, 1)
        gap_skip = self.avg_pool(skip_feat) # (B, C, 1, 1)
        
        feat_up = self.pw_dec(gap_up)       # (B, C, 1, 1)
        feat_skip = self.pw_enc(gap_skip)   # (B, C, 1, 1)
        
        fused_stats = feat_up + feat_skip
        fused_stats = self.act(fused_stats)
        
        # affine_params shape: (B, 2C, 1, 1)
        affine_params = self.final_conv(fused_stats)
        
        gamma, beta = torch.chunk(affine_params, 2, dim=1)
        
        # Apply Affine Transformation to Skip Feature
        skip_aligned = skip_feat * gamma + beta
        out = up_feat + skip_aligned
        
        return out


class ResidualLocalPAFusion(PAFusion):
    def __init__(self, dim):
        super().__init__(dim)
        self.spatial = nn.Conv2d(1, 1, 3, padding=1, padding_mode='reflect')
        self.local_scale = nn.Parameter(torch.zeros(()))

    def forward(self, in_feats):
        up_feat, skip_feat = in_feats
        difference = (up_feat - skip_feat).abs().mean(dim=1, keepdim=True)
        correction = torch.tanh(self.spatial(difference)) * skip_feat
        return super().forward(in_feats) + self.local_scale * correction


class StdAwarePAFusion(PAFusion):
    """改动3：均值+标准差双统计量物理仿射对齐（零卷积参数增量，仅1个可学习标量）。
    全局均值反映大气光偏移 A(1-t)，全局标准差反映透射率对比度衰减 t(x)。
    std_scale 零初始化，保证迁移原版权重时初始前向输出100%等价。
    """
    def __init__(self, dim):
        super().__init__(dim)
        # 零初始化标准差注入系数，确保与原版预训练权重无缝衔接
        self.std_scale = nn.Parameter(torch.zeros(()))

    def _compute_global_std(self, x):
        # 计算空间维度的通道标准差，加 eps 防止梯度除零
        var = torch.var(x, dim=(2, 3), unbiased=False, keepdim=True)
        return torch.sqrt(var + 1e-6)

    def forward(self, in_feats):
        up_feat, skip_feat = in_feats

        # 一阶统计量（均值）+ 零初始化缩放的二阶统计量（标准差）
        stat_up = self.avg_pool(up_feat) + self.std_scale * self._compute_global_std(up_feat)
        stat_skip = self.avg_pool(skip_feat) + self.std_scale * self._compute_global_std(skip_feat)

        feat_up = self.pw_dec(stat_up)
        feat_skip = self.pw_enc(stat_skip)

        fused_stats = self.act(feat_up + feat_skip)
        affine_params = self.final_conv(fused_stats)
        gamma, beta = torch.chunk(affine_params, 2, dim=1)

        skip_aligned = skip_feat * gamma + beta
        return up_feat + skip_aligned


class SARFusion(StdAwarePAFusion):
    """SARF (Spatially-Adaptive Rectification Fusion)：
    同时结合改动2（跨层差异引导的局部空间修正）与改动3（均值+标准差双统计量全局仿射校准）。
    """
    def __init__(self, dim):
        super().__init__(dim)
        # 3x3 空间卷积提取跨层局部差异掩码
        self.spatial = nn.Conv2d(1, 1, 3, padding=1, padding_mode='reflect')
        self.local_scale = nn.Parameter(torch.zeros(()))

    def forward(self, in_feats):
        up_feat, skip_feat = in_feats
        # 跨层通道平均绝对差异作为空间残余雾霾线索
        difference = (up_feat - skip_feat).abs().mean(dim=1, keepdim=True)
        correction = torch.tanh(self.spatial(difference)) * skip_feat
        return super().forward(in_feats) + self.local_scale * correction


class PGLNet(nn.Module):
    def __init__(self, kernel_size=5, base_dim=32, depths=[4, 4, 4, 4, 4, 4, 4], conv_layer=GateLayer, norm_layer=nn.BatchNorm2d,
                 gate_act=nn.Sigmoid, fusion_layer=PAFusion, bottleneck_conv_layer=None,
                 deepest_fusion_layer=None):
        super(PGLNet, self).__init__()
        # setting
        assert len(depths) % 2 == 1
        stage_num = len(depths)
        half_num = stage_num // 2
        net_depth = sum(depths)
        embed_dims = [2**i*base_dim for i in range(half_num)]
        embed_dims = embed_dims + [2**half_num*base_dim] + embed_dims[::-1]

        self.patch_size = 2 ** (stage_num // 2)
        self.stage_num = stage_num
        self.half_num = half_num

        # input convolution
        self.inconv = PatchEmbed(patch_size=1, in_chans=3, embed_dim=embed_dims[0], kernel_size=3)

        # backbone
        self.layers = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.skips = nn.ModuleList()
        self.fusions = nn.ModuleList()

        for i in range(self.stage_num):
            self.layers.append(BasicLayer(dim=embed_dims[i], depth=depths[i], net_depth=net_depth, kernel_size=kernel_size,
                                      conv_layer=(bottleneck_conv_layer if i == half_num and bottleneck_conv_layer is not None else conv_layer),
                                      norm_layer=norm_layer, gate_act=gate_act))

        for i in range(self.half_num):
            self.downs.append(PatchEmbed(patch_size=2, in_chans=embed_dims[i], embed_dim=embed_dims[i+1]))
            self.ups.append(PatchUnEmbed(patch_size=2, out_chans=embed_dims[i], embed_dim=embed_dims[i+1]))
            self.skips.append(nn.Conv2d(embed_dims[i], embed_dims[i], 1))
            stage_fusion = deepest_fusion_layer if i == half_num - 1 and deepest_fusion_layer is not None else fusion_layer
            self.fusions.append(stage_fusion(embed_dims[i]))

        # output convolution
        self.outconv = PatchUnEmbed(patch_size=1, out_chans=3, embed_dim=embed_dims[-1], kernel_size=3)


    def forward(self, x):
        feat = self.inconv(x)

        skips = []

        for i in range(self.half_num):
            feat = self.layers[i](feat)
            skips.append(self.skips[i](feat))
            feat = self.downs[i](feat)

        feat = self.layers[self.half_num](feat)

        for i in range(self.half_num-1, -1, -1):
            feat = self.ups[i](feat)
            feat = self.fusions[i]([feat, skips[i]])
            feat = self.layers[self.stage_num-i-1](feat)

        x = self.outconv(feat) + x

        return x


__all__ = ['PGLNet', 'pglnet_t', 'pglnet_s', 'pglnet_b', 'pglnet_d']

def pglnet_t():
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2], conv_layer=GateLayer,
                 norm_layer=nn.BatchNorm2d, gate_act=nn.Sigmoid, fusion_layer=PAFusion)

def pglnet_s():
    return PGLNet(kernel_size=5, base_dim=24, depths=[4, 4, 4, 8, 4, 4, 4], conv_layer=GateLayer,
                 norm_layer=nn.BatchNorm2d, gate_act=nn.Sigmoid, fusion_layer=PAFusion)

def pglnet_b():
    return PGLNet(kernel_size=5, base_dim=24, depths=[8, 8, 8, 16, 8, 8, 8], conv_layer=GateLayer,
                 norm_layer=nn.BatchNorm2d, gate_act=nn.Sigmoid, fusion_layer=PAFusion)

def pglnet_d():
    return PGLNet(kernel_size=5, base_dim=24, depths=[16, 16, 16, 32, 16, 16, 16], conv_layer=GateLayer,
                 norm_layer=nn.BatchNorm2d, gate_act=nn.Sigmoid, fusion_layer=PAFusion)


# Descriptive aliases; these retain the original PGL-Net module implementations.
DCAF = PAFusion
LGRB = DAMBlock
LGT = GateLayer

# MCAR-Net 专属模块命名别名：
# CDGM: Complementary Dual-scale Gated Modulation (互补双尺度门控调制)
# SARF: Spatially-Adaptive Rectification Fusion (空间自适应校准融合)
CDGM = ResidualDualScaleGate
SARF = SARFusion
MCARNet = PGLNet


def pglnet_t_cdbg():
    """Tiny baseline depth, CDBG only in the four bottleneck residual blocks."""
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  bottleneck_conv_layer=ComplementaryGateLayer)


def pglnet_t_dualmean():
    """Static two-branch fusion control; gate parameters remain inactive."""
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  bottleneck_conv_layer=partial(ComplementaryGateLayer, fusion='mean'))


def rgld_t():
    """RGLD-Net-T: a residual global-local dehazing variant based on PGL-Net-T."""
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  bottleneck_conv_layer=ResidualDualScaleGate,
                  deepest_fusion_layer=ResidualLocalPAFusion)


def rgld_t_scale():
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  bottleneck_conv_layer=ResidualDualScaleGate)


def rgld_t_local():
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  deepest_fusion_layer=ResidualLocalPAFusion)


def mcar_t():
    """MCAR-Net-T (Multi-scale Complementary & Affine Rectification Network - Tiny):
    包含全部3项改动：
    1. 瓶颈层4块采用 CDGM (ResidualDualScaleGate) 互补双尺度门控调制 (+7684 params)
    2. 全3层跳跃融合采用双统计量（均值+标准差）物理仿射对齐 (+3 params)
    3. 最深层跳跃融合叠加跨层差异引导的局部空间修正 SARF (+11 params)
    合计仅增加 7698 个参数 (+0.98%)。
    """
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  fusion_layer=StdAwarePAFusion,
                  bottleneck_conv_layer=CDGM,
                  deepest_fusion_layer=SARF)


def mcar_s():
    """MCAR-Net-S (Small 版本): 深度 [4, 4, 4, 8, 4, 4, 4]，包含全部3项改动。"""
    return PGLNet(kernel_size=5, base_dim=24, depths=[4, 4, 4, 8, 4, 4, 4],
                  fusion_layer=StdAwarePAFusion,
                  bottleneck_conv_layer=CDGM,
                  deepest_fusion_layer=SARF)


def mcar_t_cdgm():
    """消融变体1：仅包含改动1（CDGM 互补双尺度门控调制）。"""
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  bottleneck_conv_layer=CDGM)


def mcar_t_local():
    """消融变体2：仅包含改动2（最深层跳跃连接局部空间残差修正）。"""
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  deepest_fusion_layer=ResidualLocalPAFusion)


def mcar_t_std():
    """消融变体3：仅包含改动3（全跳跃连接均值+标准差双统计量校准）。"""
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  fusion_layer=StdAwarePAFusion)


def mcar_t_sarf():
    """消融变体2+3：包含改动2+改动3（完整 SARF 融合模块，不含瓶颈层 CDGM）。"""
    return PGLNet(kernel_size=5, base_dim=24, depths=[2, 2, 2, 4, 2, 2, 2],
                  fusion_layer=StdAwarePAFusion,
                  deepest_fusion_layer=SARF)


def extract_clean_state_dict(checkpoint):
    """从各种检查点格式中提取不带 'module.' 前缀的模型 state_dict。"""
    state_dict = checkpoint
    if isinstance(checkpoint, dict):
        for key in ['params', 'params_ema', 'model', 'net', 'state_dict']:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break
    if not isinstance(state_dict, dict):
        raise ValueError('Checkpoint must contain a model state dictionary')
    return {k.removeprefix('module.'): v for k, v in state_dict.items()}


def initialize_mcar_from_pglnet(model, baseline_state):
    """加载原版 PGL-Net state_dict（或完整 checkpoint dict）到 MCAR-Net / RGLD-Net，
    并将所有新增残差分支的缩放系数（detail_scale, local_scale, std_scale）重置为 0，
    确保微调起点与原版 PGL-Net 输出 100% 数值等价。
    """
    baseline_state = extract_clean_state_dict(baseline_state)
    if not any(isinstance(module, (ResidualDualScaleGate, ResidualLocalPAFusion, StdAwarePAFusion))
               for module in model.modules()):
        raise ValueError('Expected an MCAR-Net or RGLD-Net model')
    target_state = model.state_dict()
    added_keys = set()
    for name, module in model.named_modules():
        if isinstance(module, ResidualDualScaleGate):
            added_keys.update(f'{name}.{suffix}' for suffix in
                              ('detail.weight', 'detail.bias', 'detail_scale'))
        if isinstance(module, (ResidualLocalPAFusion, SARFusion)):
            added_keys.update(f'{name}.{suffix}' for suffix in
                              ('spatial.weight', 'spatial.bias', 'local_scale'))
        if isinstance(module, StdAwarePAFusion):
            added_keys.add(f'{name}.std_scale')
    expected_keys = set(target_state) - added_keys
    if set(baseline_state) != expected_keys:
        missing = sorted(expected_keys - set(baseline_state))
        unexpected = sorted(set(baseline_state) - expected_keys)
        raise ValueError(f'Baseline state mismatch: missing={missing}, unexpected={unexpected}')
    for name, value in baseline_state.items():
        if value.shape != target_state[name].shape:
            raise ValueError(f'Baseline shape mismatch for {name}')
    target_state.update(baseline_state)
    model.load_state_dict(target_state, strict=True)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, ResidualDualScaleGate):
                module.detail_scale.zero_()
            if isinstance(module, (ResidualLocalPAFusion, SARFusion)):
                module.local_scale.zero_()
            if isinstance(module, StdAwarePAFusion):
                module.std_scale.zero_()
    return model


# 兼容旧函数名
initialize_rgld_from_pglnet = initialize_mcar_from_pglnet


MODEL_REGISTRY = {
    'pglnet_t': pglnet_t, 'pglnet_s': pglnet_s,
    'pglnet_b': pglnet_b, 'pglnet_d': pglnet_d,
    'pglnet_t_cdbg': pglnet_t_cdbg, 'pglnet_t_dualmean': pglnet_t_dualmean,
    'rgld_t': rgld_t, 'rgld_t_scale': rgld_t_scale, 'rgld_t_local': rgld_t_local,
    'mcar_t': mcar_t, 'mcar_s': mcar_s,
    'mcar_t_cdgm': mcar_t_cdgm, 'mcar_t_local': mcar_t_local,
    'mcar_t_std': mcar_t_std, 'mcar_t_sarf': mcar_t_sarf,
}


def build_model(name):
    if name not in MODEL_REGISTRY:
        raise ValueError(f'Unsupported model: {name}; choose from {list(MODEL_REGISTRY)}')
    return MODEL_REGISTRY[name]()
