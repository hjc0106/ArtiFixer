# ArtiFixer Stage2：目标物体 front_views 二维修复流程

停车场场景（`parking_lot_best`）上，对单个物体做 **直立环视 → 2D 修复 →（可选）本地精细化 3DGS** 的固化流程。  
已在 `white_pickup_1` / `white_car_2`（object_2）上验证；**2D `pred/` 质量达标后**，可批量其他 object，或再接本地 / 远程 3D refinement。

配套脚本（目前覆盖 ①–⑤）：[`scripts/run_artifixer_front_views_pipeline.sh`](../scripts/run_artifixer_front_views_pipeline.sh)  
⑥ 本地蒸馏暂用手写 docker 命令（见下文），尚未写入 `.sh`。

## 总览

```text
Stage1 (objects.json / masks / cameras)
  + Stage2 *_final.ply（推荐）
       │
       ▼
① prepare object_package
       │
       ▼
② caption.h5     ← 推荐：OpenAI(模板+anchors) → 单卡 Wan 编码
       │
       ▼
③ prepared reconstructed_colmap scene
       │
       ▼
④ regenerate front_views（直立球环）
       │
       ▼
⑤ 四卡推理 → pred/
       │
       ▼
⑥ 本地 ArtiFixer3D 蒸馏 → refined_local.ply   （可选；docker）
       │
       └─（可选）normalization → refined_world.ply / 回写场景
```

## 推荐配方（固化）

| 项 | 推荐值 |
|----|--------|
| PLY | Stage2 `*_final.ply` + `--stage-dir` 仍用 stage1 |
| 轨迹 | `front_views`，ring 12°，circumradius 1.5，camera_distance_scale 3.0 |
| Caption | OpenAI 改写默认车辆模板（含黑底/无地面/无阴影强约束）→ 单卡 Wan |
| Caption 存放 | `_captions/<scene_id>/`（场景外） |
| 推理 GPU | 空闲 4 卡，如 `NVIDIA_VISIBLE_DEVICES=4,5,6,7` |
| SAVE_DIR | 按实验加后缀，避免互相覆盖 |

默认车辆模板：[`data_processing/captioning/templates/vehicle_studio.txt`](../data_processing/captioning/templates/vehicle_studio.txt)  
（含 `no floor / no ground plane / no contact shadow / no reflection / floating in void black space`）

## 快速用法

```bash
cd /home/hongjiacheng/Codes/ArtiFixer

# 全流程（默认 object_2 / white_car_2；CAPTION_MODE=openai）
./scripts/run_artifixer_front_views_pipeline.sh

# 手写文案编码（不用 OpenAI）
CAPTION_MODE=text \
CAPTION_TEXT="A clean studio multi-view rendering of a single white sedan ..." \
./scripts/run_artifixer_front_views_pipeline.sh

# 只重做 caption + 接到 front_views + 推理
STAGE=caption,install_caption,infer \
CAPTION_MODE=openai \
SAVE_DIR=worldact/outputs/parking_lot_best/artifixer_2d_stage2_front_views_v2_caption_openai_strict \
./scripts/run_artifixer_front_views_pipeline.sh

# 已有 front_views 场景，只换 caption 再推理
CAPTION_H5=worldact/outputs/parking_lot_best/artifixer_prepared_stage2/_captions/white_car_2/caption_openai_strict.h5 \
STAGE=install_caption,infer \
SAVE_DIR=worldact/outputs/parking_lot_best/artifixer_2d_stage2_front_views_v2_caption_openai_strict \
./scripts/run_artifixer_front_views_pipeline.sh

# 或直接调用推理脚本
SCENE_ID=white_car_2_front_views \
SAVE_DIR=worldact/outputs/parking_lot_best/artifixer_2d_stage2_front_views_v2_caption_openai_strict \
NVIDIA_VISIBLE_DEVICES=4,5,6,7 \
./run_art_front_views.sh
```

`STAGE` 可选（逗号分隔）：  
`all` | `prepare_package` | `caption` | `prepare_scene` | `regenerate` | `install_caption` | `infer`

## 路径约定（object_2 / white_car_2）

| 角色 | 路径 |
|------|------|
| Stage1 | `worldact/outputs/parking_lot_best/stage1/` |
| Stage2 PLY | `.../stage2/object_2_white_car_in_vehicle_cluster_final.ply` |
| Package | `.../artifixer_preview_stage2_object_2/object_2/object_package/` |
| Captions（场景外） | `.../artifixer_prepared_stage2/_captions/white_car_2/` |
| Prepared | `.../artifixer_prepared_stage2/white_car_2/` |
| Front views | `.../artifixer_prepared_stage2/white_car_2_front_views/` |
| 初始局部 PLY | `.../white_car_2_front_views/initial_object/object_local.ply`（由 Stage2 final 归一化） |
| 归一化 | `.../white_car_2_front_views/normalization.json`（`world_to_local` / `local_to_world`） |
| 推理 pred | `.../<SAVE_DIR>/artifixer-14b/.../<SCENE_FRONT>/frames/batch_0000/pred/` |
| 本地蒸馏输出 | `.../white_car_2_front_views/artifixer3d/` 或 `artifixer3d_<steps>/` |
| Prepare 配置 | `worldact/configs/artifixer/car_front_views.yaml` |

### Caption 变体与 SAVE_DIR

| 文件 | 含义 | 建议 SAVE_DIR 后缀 |
|------|------|-------------------|
| `caption.h5` / 手写长句 | 基线 studio | `_v2` / `_nostrict` |
| `caption_strict.h5` | 手写 + 强约束 | `_caption_strict` / `_nobg` |
| `caption_openai.h5` | OpenAI 改写（旧模板） | `_caption_openai` |
| `caption_openai_strict.h5` | OpenAI + 强约束模板（推荐） | `_caption_openai_strict` |

换变体：把文件拷到 `*_front_views/captions/<scene>/`，并改该场景 `split.json` 的 `prompt_path`（脚本 `install_caption` 阶段会做）。

## 分步说明

### ① Prepare object package

Stage2 final PLY + Stage1 目录。`--ply` 必须指向 final，否则可能吃到带地面噪点的 stage1 PLY。  
`car_front_views.yaml` 需 `min_mask_area_ratio: 0.0005`。

成功：`object_package/anchors/` 有图；高斯数 ≈ final PLY（object_2 ≈ 1930）。

### ② Caption

**硬性要求：**

1. **Wan 编码只用 1 张 GPU**（`CAPTION_GPU` / `CUDA_VISIBLE_DEVICES=4`）。多卡 `device_map=auto` 会写坏 bf16（数值到 ±100 → `pred` 雪花噪声）。正常：`std ≈ 0.08`，`|min|/|max| < 10`。
2. 文件放在 **`_captions/<scene_id>/`**，不要只放在即将被 `rmtree` 的 prepared 场景里。

#### 推荐：OpenAI 模板 + anchors

```bash
set -a; source ./openai.env; set +a   # 或 packy.env
export CUDA_VISIBLE_DEVICES=4

python -m data_processing.captioning.generate_captions \
  --input_path worldact/outputs/parking_lot_best/artifixer_preview_stage2_object_2/object_2/object_package/anchors \
  --output_path worldact/outputs/parking_lot_best/artifixer_prepared_stage2/_captions/white_car_2/caption_openai_strict.h5 \
  --caption_backend openai \
  --use_default_vehicle_template \
  --save_prompt_path worldact/outputs/parking_lot_best/artifixer_prepared_stage2/_captions/white_car_2/prompt_openai_strict.txt \
  --text_encoder_model_id /datacc05/hongjiacheng/Wan2.1-T2V-14B-Diffusers
```

管线等价：`CAPTION_MODE=openai`（默认）。

#### 备选：手写 `CAPTION_TEXT`

长句 + 强约束；`CAPTION_MODE=text`。

### 新目标

**不要复用其他物体的 `.h5` embedding。** 复用模板/流程，改 `<OBJECT>` 描述或再跑 OpenAI。

```bash
OBJECT_ID=4 SCENE_ID=black_suv_4 \
PLY=worldact/outputs/parking_lot_best/stage2/<object_4_*_final.ply> \
CAPTION_MODE=openai \
SAVE_DIR=worldact/outputs/parking_lot_best/artifixer_2d_stage2_front_views_v2_obj4 \
./scripts/run_artifixer_front_views_pipeline.sh
```

### ③ Prepared scene

`python -m data_processing.worldact_object_inputs`（建议 docker）。  
成功：`split.json`、`transforms.json`、`images/`、`captions/.../caption.h5`。

### ④ Regenerate front_views

`--mode front_views --stage-dir <stage1> --ring-elevation-deg 12 --circumradius-scale 1.5 --camera-distance-scale 3.0`  
成功：`trajectory_qc.json` 中 `"passed": true`；看 `trajectory_preview.jpg`。

### ⑤ 推理

空闲四卡；输出 `pred/` + `rendered/`。

### ⑥ 本地精细化 3DGS（ArtiFixer3D 蒸馏）

用 **prepared front_views 场景 + 2D `pred/` + `object_local.ply`**，在 docker 内跑 `data_processing.run_artifixer3d`，得到局部坐标系下的 `refined_local.ply`。  
**不走远程 Job API**；服务器也不会复用你本地的 `pred/`（远程会重新推理）。

#### 输入是否够用

| 需要 | 典型路径（white_car_2） | 说明 |
|------|-------------------------|------|
| `--scene_root` | `.../artifixer_prepared_stage2/white_car_2_front_views` | 含 `split.json` / `transforms.json` / anchors 布局 |
| `--artifixer_frames_dir` | `.../<SAVE_DIR>/.../<scene>/frames/batch_0000/pred` | `00000.png`…，张数对齐 `target_indices` |
| `--initial_ply` | `.../initial_object/object_local.ply` | 须在 `scene_root` 或 `output_root` 下 |
| （回世界坐标） | `normalization.json` | 与 package 同源；`object_local` = Stage2 final × `world_to_local` |

`object_local.ply`：由 Stage2 `*_final.ply` 经 package 归一化得到（同高斯数，局部系），再拷进 prepared scene；**不是**世界系 final 原文件。

#### 推荐配方

| 项 | 推荐值 |
|----|--------|
| 镜像 | `artifixer:cuda13-gsplat` |
| GPU | 单卡空闲即可（如 `NVIDIA_VISIBLE_DEVICES=2`） |
| phases | `distill`（先出 PLY；需要再开 `render` / `prepare_artifixer3d_plus`） |
| steps | Job 默认 **5000**（快）；加长试 **30000**（慢，且易顶满 `max_n_gaussians=1e6`） |
| 输出根 | 按 steps 分目录，如 `artifixer3d` / `artifixer3d_30k`，避免覆盖 |

#### Docker 命令（white_car_2 示例）

```bash
cd /home/hongjiacheng/Codes/ArtiFixer

REPO=/home/hongjiacheng/Codes/ArtiFixer
CACHE=/datacc05/hongjiacheng/artifixer-cache
SCENE=worldact/outputs/parking_lot_best/artifixer_prepared_stage2/white_car_2_front_views
PRED=worldact/outputs/parking_lot_best/artifixer_2d_stage2_front_views_v2_caption_nobg/artifixer-14b/distilled_views_reconstructed_colmap_auto12_evenly_spaced_sink7_trajectory/white_car_2_front_views/frames/batch_0000/pred
OUT=${SCENE}/artifixer3d_30k   # 或 artifixer3d
STEPS=30000                    # 或 5000
mkdir -p "$REPO/$OUT"

docker run --rm \
  --name artifixer3d_white_car_2 \
  --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=2 \
  --ipc=host --shm-size=16g \
  --entrypoint bash \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
  -e PYTHONPATH=/workspace/artifixer \
  -e TORCH_EXTENSIONS_DIR=/cache/torch_extensions \
  -e TORCH_HOME=/cache/torch \
  -e HF_HOME=/cache/huggingface \
  -e XDG_CACHE_HOME=/cache/xdg \
  -e NCCL_P2P_DISABLE=1 \
  -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro \
  -v "$REPO":/workspace/artifixer \
  -v "$CACHE":/cache \
  -w /workspace/artifixer \
  artifixer:cuda13-gsplat \
  -lc "python -m data_processing.run_artifixer3d \
    --scene_root ${SCENE} \
    --artifixer_frames_dir ${PRED} \
    --initial_ply ${SCENE}/initial_object/object_local.ply \
    --export_ply_path ${OUT}/refined_local.ply \
    --output_root ${OUT} \
    --artifixer3d_steps ${STEPS} \
    --phases distill \
    --replace"
```

成功标志：

- `.../${OUT}/refined_local.ply` 非空、PLY header 正常  
- `.../${OUT}/runs/<scene>/<scene>/ours_${STEPS}/ckpt_${STEPS}.pt`

日志末尾可见 `Training Complete` / `exporting ply`。若容器卡在 zombie python，产物已写出则可 `docker rm -f <name>`。

#### 预期与注意

- 蒸馏多为 **densify + 尺度变细 + 贴 pred**，对已较好的 Stage2 车模，**几何骨架位移往往很小**；steps 加长不等于观感巨变。  
- 30k 时常顶满 100 万高斯，后期只 Relocate，速度明显变慢（相对 5k）。  
- 导出 PLY 可能含少量飞点；对比/可视化建议先按局部半径滤主体，或看同相机渲染而非只看点云。  
- `--initial_ply` / `--export_ply_path` 必须落在 `--scene_root` 或 `--output_root` 下（服务侧路径校验）。

#### 回世界坐标（可选）

`refined_local.ply` 在局部系。需要场景世界系资产时，用同目录 `normalization.json` 的 `local_to_world` 做逆归一化 / 走现有 `import_refined_result` 一类流程（与远程 Job 下载后的 import 相同坐标系约定）。

#### 备选：远程 Job API

不消费本地 `pred/`；服务端重新 2D+3D：

```bash
python -m data_processing.run_artifixer_refinement --phase all ...
```

本地已有合格 `pred/` 时，优先⑥。

## 排障

| 现象 | 原因 |
|------|------|
| `caption HDF5 does not exist` | caption 在被 `rmtree` 的 scene 内 |
| `pred` 彩色雪花 | ① 多卡编码坏 embedding；② 推理 GPU 已被占满 |
| 0 anchors | `min_mask_area_ratio` 过大 |
| anchors 地面噪点 | 未用 stage2 final `--ply` |
| 背景脏 / 车底影子重 | 换用带强约束的 caption，并换 `SAVE_DIR` 对比 |
| 蒸馏报缺 pred 帧 | `pred/` 文件名须为 `00000.png`…，覆盖全部 generated indices |
| `initial_ply` / export 路径非法 | 路径须在 `scene_root` 或 `output_root` 下 |
| 精细化「看起来差不多」 | 常见：骨架几乎不动；先比渲染 / 滤飞点，再考虑换 pred 或加长 steps |
| 30k 极慢 / 高斯顶满 | `max_n_gaussians=1e6`；后期 Added=0，属预期 |
| 训练完容器不退 | 偶发 zombie；确认 `refined_local.ply` 已写出后 `docker rm -f` |

```bash
python3 - <<'PY'
import h5py, numpy as np
from pathlib import Path
p = Path("worldact/outputs/parking_lot_best/artifixer_prepared_stage2/_captions/white_car_2/caption_openai_strict.h5")
with h5py.File(p) as f:
    d = f[list(f.keys())[0]]
    u = np.asarray(d[:], np.uint16)
    cap = d.attrs.get("caption", "")
    if isinstance(cap, bytes):
        cap = cap.decode()
bf = (u.astype(np.uint32) << 16).view(np.float32)
print(cap)
print("tokens", bf.shape, "std", float(bf.std()), "min", float(bf.min()), "max", float(bf.max()))
assert bf.std() < 1.0 and abs(bf).max() < 10
print("OK")
PY
```

## 2D / 3D 之后

1. 用本配方批量其他 `OBJECT_ID`（①–⑤）  
2. 本地精细化 3DGS：按 **⑥** 对选定 `pred/` 蒸馏  
3. 需要官方远程链路时：`run_artifixer_refinement.py --phase submit|all`（不复用本地 `pred/`）

## 依赖

- 镜像：`artifixer:cuda13-gsplat`
- Checkpoint：`/datacc05/hongjiacheng/artifixer-checkpoints/artifixer-14b.pt`
- Wan：`/datacc05/hongjiacheng/Wan2.1-T2V-14B-Diffusers`
- Cache：`/datacc05/hongjiacheng/artifixer-cache`
- OpenAI：`openai.env` 或 `packy.env`（`OPENAI_API_KEY` / `OPENAI_API_BASE` / `OPENAI_MODEL`）
