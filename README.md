# VAD-GS 插件

插件在宿主前向计算前写入高斯，采样、损失、优化、增密和剪枝由宿主负责。

在 Linux 下安装 VAD-GS 和所选宿主的依赖及 CUDA 扩展（含 simple-knn、MyPropagation）。Waymo 数据需有 `sky_mask/`、`sam_masks/`、`sam_bkgd_masks/`、`depth_v2/`、`normal_img/` 下的同名 PNG。

## StreetGaussians

使用 [StreetGaussians c343613](https://github.com/zju3dv/street_gaussians/tree/c343613afadcb0006b1dfd1ffa8597132f662d26)。仅需在线补点时，在 YAML 顶层设置 `vad_export: false`。

```bash
VAD=/path/to/VAD-GS
HOST=/path/to/street_gaussians
W=/path/to/work/street
cd "$HOST"
python -m pip install --no-build-isolation ./submodules/simple-knn \
  ./submodules/diff-gaussian-rasterization "$VAD/submodules/MyPropagation"
export PYTHONPATH="$HOST:$W:$VAD${PYTHONPATH:+:$PYTHONPATH}"
python -m vad_completion.build "$VAD" "$HOST" "$W"
python "$W/train_vad.py" --config /path/to/host.yaml
```

## OmniRe

使用 [DriveStudio e59bda4](https://github.com/ziyc/drivestudio/tree/e59bda4fa681f829dbb1d65f0de582b0f633c450)，另装 `addict` 和 `joblib`。实测环境为 PyTorch 2.1.2、CUDA 11.8、gsplat 1.3.0、PyTorch3D 0.7.8。

输入需含 `pointcloud.npz`，激光原点和辅助字段缺失时填零。指定同一序列的 COLMAP 目录，内含 `triangulated/sparse/model/`。

```bash
VAD=/path/to/VAD-GS
HOST=/path/to/drivestudio
W=/path/to/work/omnire
cd "$HOST"
export PYTHONPATH="$HOST:$W:$VAD${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_VAD_SCENE=/path/to/181 OMNI_COLMAP=/path/to/colmap OMNI_VISIBILITY="$W/visibility"
python -m vad_completion.build "$VAD" "$HOST" "$W" --adapter omnire
python -m vad_completion.prepare_omnire "$OMNI_VAD_SCENE" "$W/data/181" --frames 60  # 只需一次
python "$W/train_vad.py" --config_file configs/omnire.yaml \
  --output_root "$W/output" --project waymo --run_name plugin dataset=waymo/1cams \
  data.scene_idx=181 data.data_root="$W/data" data.end_timestep=59 \
  data.pixel_source.test_image_stride=4 render.render_full=false render.render_novel=null logging.vis_freq=-1
```

两个宿主均可用 `python -m vad_completion.export /path/to/run/added_points /path/to/new_clouds` 导出分层 PLY。背景用世界坐标，车辆用各自的局部坐标。
