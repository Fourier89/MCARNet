"""检查 MCAR-Net 及其消融变体的结构、参数增量、基线预训练权重无缝迁移等价性、反向传播梯度与检查点严格加载。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from models import (
    build_model,
    initialize_mcar_from_pglnet,
    CDGM,
    SARF,
    StdAwarePAFusion,
    ResidualLocalPAFusion,
)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)

    baseline = build_model('pglnet_t').eval()
    baseline_state = {key: value.clone() for key, value in baseline.state_dict().items()}
    baseline_count = sum(p.numel() for p in baseline.parameters())

    inputs = torch.randn(2, 3, 64, 80)
    with torch.no_grad():
        reference = baseline(inputs)

    # (模型名, 新增参数数, CDGM块数, 局部空间修正块数, 双统计量融合块数)
    variants = (
        ('mcar_t_cdgm', 7684, 4, 0, 0),
        ('mcar_t_local', 11, 0, 1, 0),
        ('mcar_t_std', 3, 0, 0, 3),
        ('mcar_t_sarf', 14, 0, 1, 3),
        ('mcar_t', 7698, 4, 1, 3),
    )

    for name, extra_params, cdgm_blocks, local_blocks, std_blocks in variants:
        model = build_model(name)
        assert [len(stage.blocks) for stage in model.layers] == [2, 2, 2, 4, 2, 2, 2]
        assert sum(isinstance(m, CDGM) for m in model.modules()) == cdgm_blocks
        assert sum(isinstance(m, (ResidualLocalPAFusion, SARF)) for m in model.modules()) == local_blocks
        assert sum(isinstance(m, StdAwarePAFusion) for m in model.modules()) == std_blocks

        # 验证包装后的 checkpoint 字典也能正常提取并迁移
        wrapped_ckp = {'model': {f'module.{k}': v.clone() for k, v in baseline_state.items()}}
        initialize_mcar_from_pglnet(model, wrapped_ckp)

        count = sum(p.numel() for p in model.parameters())
        assert count - baseline_count == extra_params, f'{name}: expected +{extra_params}, got +{count - baseline_count}'

        # 评估模式下与原版 PGL-Net-T 输出必须 100% 逐位一致
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(inputs), reference, rtol=0, atol=0)

        # 训练模式下（含 BatchNorm 更新）输出也必须一致
        model.train()
        baseline.load_state_dict(baseline_state, strict=True)
        baseline.train()
        with torch.no_grad():
            torch.testing.assert_close(model(inputs), baseline(inputs), rtol=0, atol=0)
        baseline.eval()

        # 两步梯度测试：第0步验证零初始化标量获得非零梯度；第1步开启标量后验证卷积分支获得非零梯度
        for step in range(2):
            model.zero_grad(set_to_none=True)
            output = model(inputs)
            assert output.shape == inputs.shape and torch.isfinite(output).all()
            output.square().mean().backward()
            for key, param in model.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(), f'{name}: {key}'
                if step == 0 and key.endswith(('.detail_scale', '.local_scale', '.std_scale')):
                    assert param.grad.abs().sum() > 0, f'{name}: zero grad on {key} at step 0'
                if step == 1 and key.endswith(('.detail.weight', '.spatial.weight')):
                    assert param.grad.abs().sum() > 0, f'{name}: zero grad on {key} at step 1'
            if step == 0:
                with torch.no_grad():
                    for module in model.modules():
                        if isinstance(module, CDGM):
                            module.detail_scale.fill_(0.1)
                        if isinstance(module, (ResidualLocalPAFusion, SARF)):
                            module.local_scale.fill_(0.1)
                        if isinstance(module, StdAwarePAFusion):
                            module.std_scale.fill_(0.1)

        # 严格权重保存与重加载验证
        clone = build_model(name).eval()
        clone.load_state_dict(model.state_dict(), strict=True)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(clone(inputs), model(inputs), rtol=0, atol=0)

        print(f'{name:14s}: {count:,} params (+{extra_params:4d}); zero-init transfer & gradient checks passed')


if __name__ == '__main__':
    main()
