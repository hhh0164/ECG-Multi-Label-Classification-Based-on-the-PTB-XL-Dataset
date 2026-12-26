# 模型权重

- `exp13_ecg_resnet1d_wide_best.pt`：最终模型 exp13 的权重（77,462,133 bytes）。
- 同一文件也位于 `../02_项目代码/checkpoints/exp13_ecg_resnet1d_wide_best.pt`，
  与代码配置中的 `output.checkpoint` 路径一致，可直接运行校验：

```bash
cd ../02_项目代码
PTBXL_DB_DIR=/path/to/ptb-xl-1.0.3 python scripts/verify_checkpoint.py \
  --config configs/exp13_ecg_resnet1d_wide.yaml --split test
```

其他实验权重见 GitHub Releases：
https://github.com/hhh0164/ECG-Multi-Label-Classification-Based-on-the-PTB-XL-Dataset/releases/tag/models-exp13
