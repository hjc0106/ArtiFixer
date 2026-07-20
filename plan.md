prepare job
    -> inference job
    -> distillation job
    -> refined_local.ply

  ## 一、目标接口

  新增两个核心接口：

  POST /v1/preparations
  POST /v1/distillations

  继续复用：

  GET  /v1/jobs/{job_id}
  POST /v1/jobs/{job_id}/cancel
  GET  /v1/jobs/{job_id}/download

  可选地再增加一个组合接口：

  POST /v1/refinements

  组合接口内部串联 prepare、inference 和 distillation，但建议等三个独立阶段稳定后再实现。

  ## 二、统一任务模型

  扩展现有 JobRecord，增加任务类型和上游依赖：

  JobType = Literal[
      "prepare",
      "inference",
      "distillation",
      "refinement",
  ]

  class JobRecord(BaseModel):
      id: str
      job_type: JobType
      status: Literal[
          "queued",
          "running",
          "succeeded",
          "failed",
          "cancelled",
      ]
      stage: str | None = None
      progress: float = 0.0
      parent_job_ids: list[str] = []
      request: dict
      output_dir: str | None = None
      result: dict | None = None
      error: str | None = None

  准备任务的阶段：

  validating_input
  preparing_colmap
  reconstructing
  rendering
  scaling
  captioning
  validating_split
  succeeded

  蒸馏任务的阶段：

  resolving_inference_output
  validating_predictions
  materializing_distillation
  training_artifixer3d
  rendering_validation
  exporting_ply
  validating_ply
  succeeded

  ## 三、共享盘路径约束

  服务端只允许访问固定根目录：

  /data/scenes/worldact/

  对应本地：

  /datacc05/hongjiacheng/artifixer-scenes/worldact/

  实现统一路径校验：

  ALLOWED_SCENE_ROOT = Path("/data/scenes/worldact").resolve()

  def resolve_scene_path(raw: str) -> Path:
      path = Path(raw).resolve(strict=False)
      if not path.is_relative_to(ALLOWED_SCENE_ROOT):
          raise HTTPException(403, "path outside allowed scene root")
      return path

  还需要：

  - 拒绝 ..
  - 拒绝目录外 symlink
  - 禁止客户端提交 checkpoint 路径
  - 禁止客户端提交 shell command
  - 输出目录由服务端根据任务 ID 生成
  - replace_if_exists=false 时不得覆盖已有 prepared scene

  ## 四、Prepare API

  请求结构：

  class PreparationRequest(BaseModel):
      scene_name: str
      colmap_dir: str
      selected_image_names_file: str
      trajectory_path: str | None = None
      output_root: str

      reconstruction_steps: int = Field(default=2000, ge=100, le=10000)
      metric_scale: float | None = Field(default=1.0, gt=0)
      phases: list[Literal[
          "prepare",
          "reconstruct",
          "render",
          "scale",
          "caption",
      ]] = [
          "prepare",
          "reconstruct",
          "render",
          "scale",
          "caption",
      ]

      replace_if_exists: bool = False

  提交示例：

  {
    "scene_name": "parking_object_1",
    "colmap_dir": "/data/scenes/worldact/parking/object_1/raw/colmap",
    "selected_image_names_file": "/data/scenes/worldact/parking/object_1/raw/selected_images.txt",
    "trajectory_path": "/data/scenes/worldact/parking/object_1/raw/target_trajectory.json",
    "output_root": "/data/scenes/worldact/parking/object_1/prepared",
    "reconstruction_steps": 2000,
    "metric_scale": 1.0,
    "replace_if_exists": false
  }

  服务端使用固定参数数组执行：

  cmd = [
      python_bin,
      "-m",
      "data_processing.prepare_colmap_artifixer_inputs",
      "--colmap_dir",
      str(colmap_dir),
      "--output_root",
      str(output_root),
      "--selected_image_names_file",
      str(selected_file),
      "--reconstruction_steps",
      str(request.reconstruction_steps),
      "--phases",
      ",".join(request.phases),
  ]

  if request.trajectory_path:
      cmd += ["--trajectory_path", str(trajectory_path)]

  if request.metric_scale is not None:
      cmd += ["--metric_scale", str(request.metric_scale)]

  if request.replace_if_exists:
      cmd += ["--replace"]

  必须使用：

  subprocess.Popen(cmd, shell=False)

  不要拼接 shell 字符串。

  ## 五、Prepare 前置校验

  占用 GPU 前检查：

  ### COLMAP结构

  colmap/
    images/
    sparse/0/
      cameras.bin
      images.bin
      points3D.bin

  检查：

  - 至少3张图片
  - selected_images.txt 至少3行
  - selected文件名全部存在
  - COLMAP数据库可以被官方 reader 加载
  - 相机内参有限且焦距为正
  - 位姿不存在 NaN/Inf
  - sparse点非空

  ### Target trajectory

  如果提供 trajectory_path：

  - 必须只包含 target frames
  - 至少1帧
  - 所有矩阵为4×4
  - c2w矩阵可逆
  - 所有帧分辨率一致
  - 宽高为16的倍数
  - 焦距为正
  - target相机不能与对象中心重合

  ### 输出目录

  - 目标目录位于允许根目录
  - 不允许输出到输入目录内部
  - 已存在且未设置 replace 时返回409

  ## 六、Prepare 后置验证

  不能只根据 subprocess退出码判断成功。必须解析准备结果并定位最终 split.json。

  验证：

  split.json
  transforms_path
  image_root
  render_dir
  opacity_dir
  selected_indices_path
  prompt_path
  reconstruction_checkpoint
  target_indices_path（trajectory模式必须有）

  进一步检查：

  - render数量与 transforms frame数量一致
  - opacity数量与 render数量一致
  - selected indices非空
  - selected和target不重叠
  - caption HDF5能被官方 load_encoded_prompt 读取
  - embedding不是全零
  - reconstruction checkpoint存在且非空
  - camera_scale > 0
  - opacity不是全部全黑或全白

  最好直接实例化官方 dataset：

  dataset = ReconstructedColmapEvalDataset(
      split="test",
      split_path=split_path,
      num_views=len(selected_indices),
      use_target_indices=has_trajectory,
      ...
  )
  item = dataset[0]

  成功结果写入：

  {
    "split_path": "/data/scenes/worldact/parking/object_1/prepared/.../split.json",
    "scene_id": "parking_object_1",
    "selected_view_count": 6,
    "target_view_count": 32,
    "reconstruction_checkpoint": ".../ckpt_2000.pt",
    "metric_scale": 1.0,
    "camera_scale": 0.01
  }

  ## 七、扩展现有 Inference API

  现有请求已经基本满足需求：

  class InferenceRequest(BaseModel):
      split_path: str
      render_trajectory: Literal[
          "val_frames",
          "all_frames",
          "trajectory",
      ]
      scene_id: str | None
      num_views: int | None
      num_inference_steps: int = 4
      max_neighbors_per_encode: int | None
      output_fps: int = 15
      save_frame_outputs_only: bool = False
      replace_if_exists: bool = False

  建议增加：

  preparation_job_id: str | None = None

  调用方可以二选一：

  {
    "preparation_job_id": "prepare_xxx",
    "render_trajectory": "trajectory",
    "num_views": 6,
    "save_frame_outputs_only": true
  }

  或继续直接传：

  {
    "split_path": "/data/scenes/.../split.json",
    "render_trajectory": "trajectory"
  }

  当使用 preparation_job_id 时，服务端从 prepare结果中获取 split，避免客户端传错路径。

  ## 八、Inference 输出契约

  推理完成后，JobRecord.result 必须明确返回：

  {
    "scene_id": "parking_object_1",
    "split_path": ".../split.json",
    "output_root": "/data/jobs/infer_xxx/output",
    "prediction_dir": "/data/jobs/infer_xxx/output/.../frames/batch_0000/pred",
    "rendered_dir": "/data/jobs/infer_xxx/output/.../frames/batch_0000/rendered",
    "prediction_count": 32,
    "target_frame_indices": [0, 1, 2]
  }

  服务端需要检查：

  - prediction数量等于 target数量
  - 每个目标 index都有输出
  - 图片可以被 PIL读取
  - 分辨率与 target render匹配
  - 图片中不存在全黑、全白或 NaN异常

  蒸馏接口应依赖这个结构化结果，不要递归搜索任意输出目录。

  ## 九、Distillation API

  请求：

  class DistillationRequest(BaseModel):
      inference_job_id: str
      preparation_job_id: str | None = None
      scene_root: str | None = None
      split_path: str | None = None

      artifixer3d_steps: int = Field(default=5000, ge=500, le=30000)
      config_name: str = "apps/colmap_3dgut_sparse_mcmc_lpips"
      use_base_checkpoint: bool = True
      render_validation: bool = True
      export_ply: bool = True
      replace_if_exists: bool = False

  优先通过两个 job ID解析所有路径：

  prepare job -> scene_root / split / base checkpoint
  inference job -> prediction_dir

  禁止客户端直接提交 artifixer_frames_dir，减少路径错误。

  ## 十、调用官方 ArtiFixer3D

  服务端执行：

  python -m data_processing.run_artifixer3d \
    --scene_root <prepared_scene_root> \
    --split_path <prepared_split.json> \
    --scene_id <scene_id> \
    --artifixer_frames_dir <prediction_dir> \
    --output_root <job_output>/artifixer3d \
    --artifixer3d_steps 5000 \
    --config_name apps/colmap_3dgut_sparse_mcmc_lpips \
    --phases distill,render

  如果使用基础 checkpoint：

  --base_checkpoint <prepared_reconstruction_checkpoint>

  注意：必须使用当前官方入口：

  data_processing.run_artifixer3d

  不能调用不存在的 scripts/run_artifixer3d.py。

  ## 十一、PLY导出

  run_artifixer3d 默认主要产生 checkpoint 和 render，不一定自动输出目标 PLY。服务端需要增加明确的 export阶段。

  有两种实现方式。

  推荐方式：运行3DGRUT checkpoint导出脚本：

  python -m <3dgrut_export_entry> \
    --checkpoint <artifixer3d_checkpoint> \
    --output <job_output>/refined_local.ply

  或者在 ArtiFixer3D训练配置覆盖：

  export_ply.enabled=True
  export_ply.path=<job_output>/refined_local.ply

  导出后验证：

  - PLY存在且非空
  - 具有 x/y/z
  - 具有 scale、rotation、opacity
  - 具有 SH DC项
  - 所有字段有限
  - 高斯数量在合理范围内

  结果：

  {
    "artifixer3d_checkpoint": ".../ckpt_5000.pt",
    "refined_local_ply": ".../refined_local.ply",
    "validation_render_dir": ".../renders",
    "gaussian_count": 125430
  }

  ## 十二、下载产物

  扩展现有下载接口，根据 job类型返回不同内容。

  ### Prepare

  split.json
  preparation_summary.json
  prepare.log

  不需要打包完整 reconstruction renders，避免ZIP过大。

  ### Inference

  predicted_frames/
  rendered_frames/
  inference_request.json
  inference_summary.json
  run.log

  ### Distillation

  refined_local.ply
  artifixer3d_checkpoint.pt
  renders_before/
  renders_after/
  distillation_summary.json
  run.log

  checkpoint可能较大，可以增加：

  GET /v1/jobs/{job_id}/download?include_checkpoint=false

  默认只下载 PLY和诊断结果。

  ## 十三、取消语义

  现有取消接口需要真正终止进程：

  1. Job manager保存 subprocess PID或process group ID。
  2. 取消时先写 cancellation_requested=true。
  3. 向整个进程组发送 SIGTERM。
  4. 等待30秒。
  5. 未退出则发送 SIGKILL。
  6. 清理临时输出。
  7. 最终状态设为 cancelled。

  启动 subprocess 时：

  subprocess.Popen(
      cmd,
      start_new_session=True,
      shell=False,
  )

  prepare、inference和distillation每个阶段切换前都检查取消标志。

  ## 十四、推荐服务端文件结构

  service/
    app.py
    models.py
    jobs.py
    path_policy.py
    subprocess_runner.py
    validators/
      colmap.py
      trajectory.py
      prepared_split.py
      predictions.py
      gaussian_ply.py
    pipelines/
      prepare.py
      inference.py
      distillation.py
      refinement.py
    artifacts.py

  职责：

  - app.py：HTTP接口
  - jobs.py：状态持久化、排队、取消
  - path_policy.py：共享盘路径白名单
  - subprocess_runner.py：日志、超时、进程组
  - prepare.py：官方 preparation命令
  - inference.py：现有 ArtiFixer推理
  - distillation.py：ArtiFixer3D和 PLY导出

  ## 十五、实施顺序

  1. 增加路径白名单和统一 subprocess runner。
  2. 实现 /v1/preparations，用 flowers数据做回归测试。
  3. 为 /v1/inference 增加 preparation_job_id 和结构化输出。
  4. 实现 /v1/distillations。
  5. 跑通 ArtiFixer3D checkpoint生成。
  6. 接通3DGRUT PLY导出。
  7. 实现真实取消。
  8. 最后实现 /v1/refinements 组合任务。

  验收时先使用：

  3个 anchor
  4至8个 target
  500步 reconstruction
  500步 ArtiFixer3D
  4步 ArtiFixer inference

  先验证路径、帧对应关系和 PLY导出，再提升到：

  6个 anchor
  32个 target
  2000步 reconstruction
  5000步 ArtiFixer3D

  服务端完成到 /v1/inference 只能算“目标视图修复”；完成 /v1/distillations 并稳定导出 refined_local.ply 后，才算真正接入目标级3D
  refine。