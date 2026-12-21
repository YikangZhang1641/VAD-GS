# VAD-GS 插件

StreetGaussians、BézierGS 和 HUGSIM 使用 [VAD-GS test3_random_probe · a821a70](https://github.com/YikangZhang1641/VAD-GS/tree/a821a70ae48d47bf4b8bca79eb43000e644e2b66)。将 `vad_completion/` 放进该版本根目录，在独立工作目录构建。插件在前向计算前写入高斯，采样、损失、优化、增密和剪枝由宿主负责。

Linux 下安装两仓依赖和 CUDA 扩展（含 simple-knn、MyPropagation）。Waymo 需有 `lidar_depth/*.npy` 及 `sky_mask`、`sam_masks`、`sam_bkgd_masks`、`depth_v2`、`normal_img` 同名 PNG。只处理可信的预处理数据。

默认按宿主训练集分别生成 `predictions_train.npz`。使用官方 `script/generate_vggt_visibility.py --config 预处理.yaml --train-config 划分.yaml`，指定 VGGT-Omega 源码、权重及各自的输入与输出路径。Street 用实际宿主划分，Bézier 用 `data.split_setting: nvs-75`。缺失或错分会报错。仅在无先验消融时给 Street 的 YAML 设置 `data.vggt_predictions: ''`，Bézier 则设 `export BEZIER_VGGT=''`。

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

## BézierGS

使用 [BézierGS 6df0a36](https://github.com/LogosIntelligenceLab/BezierGS/tree/6df0a36e1f6d4d9a43bca76487753bd97f381d47)。安装宿主要求的 [光栅器](https://github.com/SuLvXiangXin/diff-gaussian-rasterization/tree/9c90be1bddda63209cd48f8facb5cd286eb198d6)、nvdiffrast、COLMAP、addict 和 joblib。

当前适配 Waymo 前视相机 0、三次曲线和固定相机。输入为可信的 VAD-GS 预处理场景，需有原始五路图像、前视先验、Waymo 与 CasTrack 两套轨迹。两组共用由 SAM 掩码转换的实例标签。补点在 960×640 下按米判断，背景点写入静态控制点，车辆点按宿主轨迹拟合，宿主照常逐级升分辨率。

```bash
set -e
VAD=/path/to/VAD-GS
HOST=/path/to/BezierGS
W=/path/to/new_work
SRC=/path/to/181
cd "$HOST"
export PYTHONPATH="$HOST:$W:$VAD${PYTHONPATH:+:$PYTHONPATH}" BEZIER_VISIBILITY="$W/visibility"
python -m vad_completion.bezier.build "$VAD" "$HOST" "$W"
python -m vad_completion.subset "$SRC" "$W/slice" --frames 60
python -m vad_completion.bezier.prepare "$W/slice" "$W/data/181" --frames 60
# 在 $W/data/181 生成此划分的 predictions_train.npz，或用 BEZIER_VGGT 指定绝对路径
python -m vad_completion.bezier.views "$W/data/181" "$BEZIER_VISIBILITY" --frames 60
steps='[1500,2000,5000,7000,10000,14000,15000,20000,25000]'
common=(--config configs/waymo/181.yaml source_path="$W/data/181" 'camera_list=[0]' cam_num=1 end_time=59
        test_iterations="$steps" checkpoint_iterations="$steps")
python "$W/train_base.py" "${common[@]}" model_path="$W/base"
python "$W/train_vad.py" "${common[@]}" model_path="$W/plugin"
```

两组串行各 30,000 步。裁切其他区间用 `subset --start 20 --frames 60`，切片重新从 0 编号，宿主也设 `start_time=0 end_time=59`。SAM 存的是 Waymo 标注 ID 时给 prepare 加 `--sam-ids waymo`，默认是 CasTrack。Street 若使用另一套跟踪 ID，需提供场景对应的 `data.sam_id_map`。

续训保留同版本同先验的全部 `*chkpnt*.pth`、`extra_*.pt` 和关联 `maps_*.pt`，指定 `checkpoint=/旧目录/chkpnt1500.pth` 和新输出目录。指标见 `eval/metrics_test_*.json`，注入量见 `insertions.jsonl`。

## HUGSIM

使用 [HUGSIM 62c690d](https://github.com/hyzhou404/HUGSIM/tree/62c690d39fd90020e68a196bd8bcc1c4d4191f2e) 的 main 分支及 gsplat 渲染器。将 `VAD`、`HOST`、`W`、`WAYMO` 分别设为两个仓库、新工作目录、已解码数据集的绝对路径。`OMEGA` 和 `WEIGHTS` 指向 VGGT-Omega 源码目录和 512 权重文件。三路 SAM 实例编号应为原始 Waymo 跟踪 ID。

```bash
set -e
export HUG_RAW="$W/raw" HUG_VIEWS="$W/visibility"
export PYTHONPATH="$VAD:$W/build:$HOST:${PYTHONPATH:-}"
python -m vad_completion.hugsim.build "$VAD" "$HOST" "$W/build"
python -m vad_completion.subset "$WAYMO/108" "$HUG_RAW" --start 20 --frames 60 --guidance-cameras 0 1 2
python -m vad_completion.hugsim.prepare "$HOST" "$HUG_RAW" "$W/data"
python -m vad_completion.hugsim.prior "$HUG_RAW" "$W/prior" "$OMEGA" "$WEIGHTS"
python "$VAD/script/generate_vggt_visibility.py" --config "$W/prior/prior.yaml"
python -m vad_completion.hugsim.views "$HUG_RAW" "$HUG_VIEWS"
```

将 `HRNET` 设为 InverseForm 权重的绝对路径，按宿主说明安装 UniDepth。以下从 `data/waymo/run.sh` 的语义分割步骤开始，两组共用融合结果和地面模型。

```bash
set -e
cd "$HOST/data/InverseForm"
for cam in 1 2 3; do
  torchrun --standalone --nproc_per_node=1 validation.py --input_dir "$W/data/images/cam_$cam" \
    --output_dir "$W/data/semantics/cam_$cam" --model_path "$HRNET" \
    --arch ocrnet.HRNet_Mscale --hrnet_base 48 --has_edge True
done
cd "$HOST/data"
python utils/create_dynamic_mask.py --data_path "$W/data" --data_type waymo
python utils/estimate_depth.py --out "$W/data"
python utils/merge_depth_wo_ground.py --out "$W/data" --total 200000
python utils/merge_depth_ground.py --out "$W/data" --total 200000 --datatype waymo
cd "$HOST"
args=(--data_cfg configs/waymo.yaml --source_path "$W/data")
python "$W/build/train_ground.py" "${args[@]}" --model_path "$W/ground"
for run in base vad; do
  mkdir -p "$W/$run/ckpts"
  ln -s "$W/ground/ckpts/ground_chkpnt30000.pth" "$W/$run/ckpts/"
  python "$W/build/train_$run.py" "${args[@]}" --model_path "$W/$run"
done
```

每五个时刻留出第五个，三路同时留出。宿主每步独立抽样。补点每轮遍历训练视图，重复时从未用视图中抽取。背景写入普通高斯层，动态点按跟踪 ID 写入对应物体。Waymo 配置关闭车辆轨迹优化，缺失的 `uc_opt_pos` 补为 `false`。同配置续训给相应命令设置 `HUG_RESUME=/原输出目录/resume.pt`，保留原目录和先验。原生权重在 `ckpts/`，逐视图指标在 `views.jsonl`，注入记录在 `insertions.jsonl`。

## 点云导出

使用 `python -m vad_completion.export /path/to/run/added_points /path/to/new_clouds` 导出分层 PLY。背景用世界坐标，车辆用各自的局部坐标。
