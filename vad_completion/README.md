# VAD-GS 插件

在 StreetGaussians 的 Waymo 训练中，VAD-GS 按计划检测缺失区域，新点在渲染前写入，随即参与宿主后续环节。

## 准备

- 将 `vad_completion/` 放在 [VAD-GS 的 test3_random_probe 分支](https://github.com/YikangZhang1641/VAD-GS/tree/316329f6523b918c645de684ca31ec6cb9ecfde8)（`316329f`）根目录，另备 [StreetGaussians](https://github.com/zju3dv/street_gaussians/tree/c343613afadcb0006b1dfd1ffa8597132f662d26)（`c343613`）。构建时会校验关键源码版本。
- 在 Linux 下安装两项目依赖、CUDA 版 PyTorch、COLMAP、nvdiffrast 和 PyYAML。
- 为所选图像准备 `sky_mask/`、`sam_masks/`、`sam_bkgd_masks/`、`depth_v2/` 和 `normal_img/` 下的同名 PNG。动态掩码 ID 需与轨迹一致，背景值为 255，VGGT 的 `predictions.npz` 可选。

## 构建与训练

```bash
export VAD_ROOT=/path/to/VAD-GS
export STREET_ROOT=/path/to/street_gaussians
export BUILD=/path/to/work/vad-build  # 使用两个仓库之外的绝对路径
cd "$STREET_ROOT"
python -m pip install --no-build-isolation ./submodules/simple-knn \
  ./submodules/diff-gaussian-rasterization "$VAD_ROOT/submodules/MyPropagation"
export PYTHONPATH="$STREET_ROOT:$BUILD:$VAD_ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m vad_completion.build "$VAD_ROOT" "$STREET_ROOT" "$BUILD"
python "$BUILD/train_vad.py" --config /path/to/host.yaml
```

运行宿主 `train.py` 可关闭插件。渲染与评估沿用宿主脚本。宿主检查点未保存补点缓存，中断后无法精确恢复补点进度。

## 导出新增点

```bash
python -m vad_completion.export /path/to/model/added_points /path/to/new_clouds
```

仅需在线补点时，在 YAML 顶层设置 `vad_export: false`
