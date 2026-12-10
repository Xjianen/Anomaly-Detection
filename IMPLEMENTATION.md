# 实现详解：分割、点云投影与深度图

本文档详细记录当前仓库里**三个阶段**的实现方式、所使用的模型、坐标系约定和全部可调参数。所有内容均以当前代码为准（`segment/sam_segment.py`、`data_loader.py`、`data/dataset.py`、`test.py`、`depth.py`）。

---

## 0. 总览：一条从图像到 3D 的流水线

```
RGB 查询图像
   │
   ├─[阶段 1] SAM 前景分割 ──────────► 二值 mask（椅子=255，背景=0）
   │           （segment/sam_segment.py）
   │
   ├─[阶段 2] DA3 深度估计 + mask 过滤 + 反投影 ─► 世界坐标点云（PLY）
   │           （depth.py，用 data/dataset.py 读图和 mask）
   │
   └─[阶段 3] 从点云渲染深度图 ────────► 深度 PNG（近红远蓝）
               （depth.py，render_view=original 时与 RGB 逐像素对齐）
```

三个阶段各自独立：

| 阶段 | 入口脚本 | 核心模型 | 产物 |
|---|---|---|---|
| 1 分割 | `segment/run_segmentation.py` | SAM (ViT-H/L/B) | `shape_*/sam_mask/*.png` |
| 1 评估 | `test.py` | 同上 SAM | mIoU 数值 |
| 2 点云 | `depth.py` | Depth Anything 3 | `tmp/<stem>_points.ply` |
| 3 深度图 | `depth.py` | 无（纯几何栅格化） | `tmp/<stem>_depth.png` |

> **重要：仓库里有两套数据加载器，用途不同，别混淆。**
>
> - `data_loader.py` 的 `AnomalyMaskDataset`：**给 `test.py` 算 mIoU 用**。读 `images/<文件夹>/` 下的 anomaly 图片，配 `annotations/<文件夹>/seg_new_*.png` 彩色标注。
> - `data/dataset.py` 的 `BrokenChairsDataset`：**给 `depth.py` 生成点云用**。读 `shapes/shape_xxxx/images/*.png` 配 `shape_*/sam_mask/*.png`（阶段 1 已经生成好的 SAM mask）。

---

## 1. 阶段 1：前景分割（SAM）

### 1.1 使用的模型

- **模型**：Segment Anything Model（SAM），Meta 官方 `segment-anything` 包。
- **权重**：`sam_vit_h_4b8939.pth`（默认 `vit_h`，可选 `vit_l` / `vit_b`）。
- **加载方式**：`sam_model_registry[model_type](checkpoint=...)` → `.to(device)` → `SamPredictor`。
- **任务**：在白底、带灰色地面阴影的渲染椅子图上，抠出椅子前景（含灰/深色椅子），去掉阴影。

### 1.2 `segment/run_segmentation.py`（批量分割入口）

遍历 `--data_root` 下所有 `shape_*/images/*.png`，把 mask 写到同级的 `sam_mask/`（与图片同名）。已有 mask 默认跳过，`--overwrite` 可强制重算。

```bash
python -m segment.run_segmentation \
    --checkpoint /path/to/sam_vit_h_4b8939.pth \
    --data_root /data/xje/datasets/brokenchairs180k/shapes \
    --model_type vit_h --device cuda \
    --shape_filter shape_1127   # 可选：只跑单个 shape 调试
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data_root` | `/data/xje/datasets/brokenchairs180k/shapes` | 含 `shape_xxxx` 子目录的根目录 |
| `--checkpoint` | 必填 | SAM `.pth` 权重路径 |
| `--model_type` | `vit_h` | `vit_h` / `vit_l` / `vit_b` |
| `--device` | `cuda` | 推理设备 |
| `--shape_filter` | `None` | 只处理名字含该字符串的 shape |
| `--overwrite` | `False` | 已存在 mask 时是否重算 |

### 1.3 `SAMSegmenter.segment()` 的十步策略

这是分割质量的核心，不是简单地把整张图丢给 SAM，而是"传统视觉生成 prompt + SAM 精修 + 后处理"的组合：

1. **背景减法**：灰度 `gray < bg_gray_thresh`（默认 240）为候选前景 `non_bg`。
2. **形态学闭运算**：用 9×9 椭圆核闭运算桥接细腿、椅子横档等被断开的区域（`close_kernel_size`）。
3. **阴影掩码**（仅用于挑 prompt，不直接删像素）：RGB 通道极差 `max(R,G,B)-min(R,G,B) < shadow_channel_diff`(15) 且灰度落在 `(shadow_gray_low, shadow_gray_high)` = (80,210) 视为阴影色。
4. **连通域分析**：在闭运算后的 `non_bg` 上跑 `connectedComponentsWithStats`。
5. **构造 prompt 候选**：面积 ≥ `min_component_area`(500) 的连通域；阴影占比 > 80% 的整块跳过（若全被跳过则回退用全部连通域）；按面积降序取前 `max_prompts`(8) 个。
6. **多 prompt SAM 推理**：每个候选给一个点 prompt（质心，label=1）+ 一个外扩 10 px 的框 prompt，`multimask_output=True` 出多个候选 mask；**选与非背景重叠面积最大的那个**（追求覆盖率，而不是选分数最高的）。
7. **并集 + 与非背景相交**：所有选中的 mask 取并集，再 `& non_bg` 去掉背景泄漏。
8. **回退保护**：若 SAM 结果面积 < 非背景面积的 15%，直接用背景减法结果，避免 SAM 失效时丢前景。
9. **形态学清理**：3×3 闭+开 → 去掉面积 < 500 的小连通域 → 填补 ≤ `max_hole_area`(1000) 的小孔。
10. **去阴影斑块**：最大连通域（椅子主体）永不处理；其余面积 < 主体 30% 的连通域，若阴影色像素占比 > 60% 则删除（只删椅子底部散落的阴影块，不碰灰/深色椅子部件）。

> 阴影信息**只用来筛选 prompt 和删独立阴影块**，从不从最终 mask 里按颜色抠像素——这是为了兼容灰色 / 深色椅子。

### 1.4 `SAMSegmenter.__init__` 全部参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `checkpoint_path` | 必填 | SAM 权重路径 |
| `model_type` | `vit_h` | 模型规格 |
| `device` | `cuda` | 设备 |
| `bg_gray_thresh` | `240` | 灰度阈值，≥ 此值视为白底 |
| `shadow_channel_diff` | `15` | 阴影判定的 RGB 通道极差上限 |
| `shadow_gray_low` | `80` | 阴影灰度下限 |
| `shadow_gray_high` | `210` | 阴影灰度上限 |
| `max_prompts` | `8` | 最多取多少个连通域做 prompt |
| `min_component_area` | `500` | prompt 候选的最小面积（像素） |
| `close_kernel_size` | `9` | 背景减法后闭运算核大小 |
| `max_hole_area` | `1000` | 允许填补的最大孔洞面积 |

### 1.5 分割质量评估（`test.py` + `data_loader.py`）

`test.py` 用**同一个 SAMSegmenter** 对原图重新分割，与人工标注算 mIoU，用来量化分割好坏。

**数据配对规则**（`data_loader.py`）：
- 遍历 `images_root` 的每个一级子文件夹（如 `104`）；
- 只收文件名含 `anomaly` 的图片，每文件夹最多 `num_per_folder`(100) 张；
- 标注文件名由图片名替换前缀得到：`render_xxx_anomaly.png` → `seg_new_xxx_anomaly.png`，在 `annotations_root/<同名文件夹>/` 下找；找不到则跳过并告警。
- 标注是**彩色 PNG**：`(0,0,0)` 为背景，**其余任意像素**为前景；`load_annotation_mask()` 用 `np.any(image!=0, axis=2)` 转成 0/1 二值图。

**mIoU 计算**：
- 两个类别：0=背景，1=前景；用全局混淆矩阵累加所有图片的 `intersection` 与 `union`；
- 逐类 IoU = 总交集 / 总并集；mIoU = 各类 IoU 的平均；
- 全程未出现的类别跳过（IoU=None）；预测尺寸与标注不一致时，预测用 `INTER_NEAREST` resize 到标注尺寸。
- 预测 mask 临时写到代码目录里的 `sam_pred_masks_*` 文件夹，评估结束自动删除（`--keep_masks` 可保留排查）。

```bash
python test.py --checkpoint /path/to/sam_vit_h_4b8939.pth
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--checkpoint` | 必填 | SAM 权重 |
| `--model_type` | `vit_h` | 模型规格 |
| `--device` | `cuda` | 设备 |
| `--images_root` | `/data/xje/datasets/brokenchairs180k/images` | 图片根目录 |
| `--annotations_root` | `/data/xje/datasets/brokenchairs180k/annotations` | 标注根目录 |
| `--num_per_folder` | `100` | 每文件夹最多取多少张 |
| `--limit` | `None` | 只评估前 N 张（调试用） |
| `--keep_masks` | `False` | 保留临时预测 mask |

---

## 2. 阶段 2：深度预测 → mask 过滤 → 点云投影（`depth.py` 主流程）

### 2.1 使用的模型

- **模型**：Depth Anything 3（DA3），ByteDance-Seed 官方仓库 `ByteDance-Seed/Depth-Anything-3`。
- **默认权重**：`weights/DA3METRIC-LARGE`（本地目录，路径含 `/` 时走 `DepthAnything3.from_pretrained()`；否则走 `DepthAnything3(model_name=...)`）。
- **推理**：`model.inference([image_rgb], process_res=504)`，一次一张图。
- **两次安装**（服务器上）：

```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3
pip install "xformers" "torch>=2" torchvision
pip install -e .                       # 安装 depth_anything_3 包
# export HF_ENDPOINT=https://hf-mirror.com   # HF 不通时
```

- **数据来源**：`data/dataset.py` 的 `BrokenChairsDataset`，从 `shapes/shape_xxxx/images/*.png` 读 RGB（BGR→RGB），从 `shape_*/sam_mask/*.png` 读灰度 mask（阶段 1 的产物）。按 shape 分组，默认取第一个有 mask 的 shape。

### 2.2 相机内参 K（只用内参）

```python
K = [[355.0, 0.0, 128.0],
     [0.0, 355.0, 128.0],
     [0.0,   0.0,   1.0]]
```

即 `fx = fy = 355`，主点 `cx = cy = 128`。**只用 K 做反投影/投影；用户提供的 RT / RT_ 从来不作为输入位姿使用**，即使通过 `--intrinsics_json` 传进去也会被忽略（只读其中的 `K` 字段）。

### 2.3 外参约定（关键，之前踩过坑）

DA3 的 `prediction.extrinsics` 是 **world-to-camera (w2c)** 矩阵（官方 `utils/export/glb.py` 明确写了 `c2w = np.linalg.inv(ext_w2c)`）。代码在 `infer_depth()` 里**取一次逆**得到 c2w，之后全文件只用这一个约定：

```
c2w = [R | t],    p_world = R @ p_cam + t
```

- `as_4x4()` 把 `(3,4)` / `(4,4)` / `(N,4,4)` 的外参统一成 4×4。
- metric 缩放时，c2w 的平移列 `t` 也乘同一个因子，保证深度和位姿同尺度（见 2.4）。

> 历史问题：早期版本把 w2c 当成 c2w 直接用，导致点云被错误旋转/平移，渲染出的深度图与 RGB 对不上。现在已修正。

### 2.4 米制缩放（metric scale）

DA3Metric 系列的深度是"相对深度"，按官方建议的焦距归一化换算成米制：

```
focal = (K[0,0] + K[1,1]) / 2 = 355
factor = focal / 300 ≈ 1.1833
depth_metric = depth_raw * factor
c2w[:3, 3] *= factor                  # 平移同步缩放
```

- 对名字含 `METRIC` 且不含 `NESTED` 的模型**自动启用**；
- `--metric_scale` 强制开启，`--no_metric_scale` 强制关闭。

### 2.5 深度图对齐到原图 + mask 过滤

DA3 返回的 depth 是网络内部处理分辨率（默认 `process_res=504`）下的图，代码先 resize 回原图尺寸（`INTER_LINEAR`）：

```python
if depth.shape != mask.shape[:2]:
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
```

然后只保留**同时在 mask 内、深度有限且 > 0** 的像素：

```python
valid = (mask > 0) & np.isfinite(depth) & (depth > 0)
ys, xs = np.nonzero(valid)
z = depth[valid]
```

这一步就是"用 mask 删掉 mask 以外的深度值"——mask 外的深度彻底不进入点云。

### 2.6 反投影公式（深度 → 相机坐标点）

坐标系：x 向右、y 向下、z 向前（相机坐标）。对每个有效像素 `(u, v)` 深度 `z`：

```
X = (u - cx) * z / fx
Y = (v - cy) * z / fy
Z = z
```

对应 `depth_to_pointcloud()`。输出的 `colors` 直接取原图对应像素的 RGB。

### 2.7 去孤立点（消除悬浮点）

`remove_isolated_points()`，比单纯的"小簇过滤"更强，能删掉**本身很大但离主体很远**的悬浮点云簇：

1. **体素化**：`voxel_size = 0.02`，把点投进 3D 体素格；
2. **连通域**：26 邻域（3×3×3）标记连通域；
3. **找主体**：体素数最多的连通域 = 物体主体（core）；
4. **距离判据**：用 KD-tree 算每个点到 core 的最近距离 `dist`；
5. **保留规则**：`dist <= max_dist_to_core`(0.5) 且（所在连通域 ≥ `min_cluster_voxels`(20) 或 `dist <= 0.1`）才保留；贴着主体的细腿等小部件因距离近被保留；
6. **保底**：如果一个点都不剩，就保留 core，绝不把物体删光。

真实 PLY 实测：39,344 → 38,129 点，删掉 1,215 个远处悬浮点（被删点深度中位数 ≈3.47，保留点最大深度 ≈2.48）。依赖 `scipy`，`--no_denoise` 可关闭。

### 2.8 世界坐标 + PLY 输出

- 去孤立点在**世界坐标系**里做（先 `camera_to_world` 再滤波）。
- 每张 query 图像**单独**写一个 PLY，绝不合并；文件名 `<stem>_points.ply`（stem 为 `shape_id_图片名` 去后缀，重复名自动加序号）。
- ASCII 格式，每行 6 列：`x y z red green blue`（世界坐标 XYZ + RGB）。
- 默认输出到代码目录的 `tmp/`（`--output_dir` 可改）。
- `--no_world` 可保留在相机坐标系。

### 2.9 `depth.py` 阶段二相关参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data_root` | `/data/xje/datasets/brokenchairs180k/shapes` | shape 数据根目录 |
| `--shape_filter` | `None` | 指定 shape；默认取第一个有 mask 的 |
| `--max_images` | `None` | 每个 shape 最多处理多少张 |
| `--model` | `weights/DA3METRIC-LARGE` | DA3 权重（HF repo / 本地路径 / 预设名） |
| `--device` | `cuda` | 设备 |
| `--process_res` | `504` | DA3 内部推理分辨率 |
| `--intrinsics_json` | `None` | 含 `K` 的 JSON（RT/RT_ 忽略） |
| `--metric_scale` / `--no_metric_scale` | 自动 | 强制开/关米制换算 |
| `--output_dir` | `<code_dir>/tmp` | PLY/PNG 输出目录 |
| `--no_world` | `False` | 保留相机坐标，不做 c2w 变换 |
| `--no_denoise` | `False` | 关闭去孤立点 |
| `--voxel_size` | `0.02` | 去噪体素大小 |
| `--min_cluster_voxels` | `20` | 小于该体素数的簇视为噪声 |
| `--max_dist_to_core` | `0.5` | 离主体超过该距离的点删除 |

---

## 3. 阶段 3：深度图渲染（`depth.py`）

深度图有**两条来源**（`--depth_source`），默认走 `render`。

### 3.1 默认路径 `render`：从点云栅格化（与 RGB 对齐的关键）

`process_one_image()` → `build_render_pose()` + `render_depth_from_world()`：

1. **世界点 → 相机点**：`p_cam = R^T (p_world - t)`（`world_to_camera`，用选择的渲染位姿 `c2w`）；
2. **投影到像素**（用 K，可带 `K_render`）：

```
u = round(fx * X_cam / Z_cam + cx)
v = round(fy * Y_cam / Z_cam + cy)
```

3. **同像素取最近**：按 `Z` 升序排序，一个像素只保留最小的 Z（`nearest Z wins`）；
4. **上色**：近红远蓝（见 3.3）。

**为什么 `original` 视角能逐像素对齐 RGB**（也是之前一直对不齐的根因所在）：

- 点是从**这张 RGB 图**用 K 反投影得到的相机点，再用**同一个 K** 投回去，必然落回同一像素网格；
- `--render_view original` 直接复用 DA3 预测的同一个 c2w，构成"世界⇄相机"往返恒等；
- 对齐路径 `auto_expand=False`，画布严格保持原图尺寸 `image_size`，不会平移/裁切。

> 早期三个叠加问题导致对不齐：① 把 w2c 当 c2w（已修）；② 默认视角是 `bird` 俯视而非查询相机（已改为 `original`）；③ `auto_expand` 平移画布（对齐路径已关闭）。

### 3.2 渲染视角 `--render_view`

| 取值 | 含义 | 是否 RGB 对齐 |
|---|---|---|
| `original`（默认） | 复用 DA3 预测相机，K 往返 → 同像素网格 | ✅ 逐像素对齐 |
| `bird` | 物体中心上方、`cam_up = -相机局部Y` 方向俯视 | ❌ 新视角，自动扩画布 |
| `front` | 沿 `cam_fwd = 相机局部Z` 方向看 | ❌ 新视角，自动扩画布 |
| `custom` | 从 `--render_pose_json` 读 `c2w`（可选 `K`） | ❌ 新视角，自动扩画布 |

`bird` / `front` 是**主动选择的新视角**，本来就不该和 RGB 对齐，会自动扩展画布避免裁切；只有 `original` 是"还原查询相机"的对齐模式。

### 3.3 近红远蓝上色（`colorize_depth`）

```
lo, hi = 有效深度的 2% / 98% 分位数
norm  = clip((d - lo) / (hi - lo), 0, 1)
gray  = 255 * (1 - norm)              # 近(d小)→亮端→JET 红；远(d大)→暗端→JET 蓝
RGB   = JET(gray)
```

- 用 2%–98% 分位而不是 min/max，抗离群值；
- `keep_mask` 外（mask 外、被去孤立点删掉的像素）为黑色；
- Windows 中文路径坑：`cv2.imwrite` 会静默失败，改用 `cv2.imencode + tofile`。

### 3.4 备选路径 `model`：直接用 DA3 的深度图

`--depth_source model` 时，把 `depth`（resize 回原图）按 SAM mask 裁切后直接上色：
- 深度图与 RGB 天然同视角、同像素网格，**不依赖外参**；
- 当"预测位姿看起来不对"时可用这条路径拿到对齐深度图。

### 3.5 `--ply` 模式（无需 DA3/GPU）

直接读一个已有 ASCII PLY，去孤立点 + 渲染深度图；可配 `--input_c2w_json {"c2w": [[...4x4...]]}` 把相机坐标 PLY 先转到世界坐标。`--image_size WxH` 指定画布（默认 `2*cx × 2*cy` = 256×256）。

### 3.6 阶段三相关参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--depth_source` | `render` | `render`=点云栅格化；`model`=DA3 原始深度+mask |
| `--render_view` | `original` | `original` / `bird` / `front` / `custom` |
| `--render_pose_json` | `None` | `custom` 视角的 `c2w`（可选 `K`）JSON |
| `--no_depth_image` | `False` | 不写深度 PNG |
| `--ply` | `None` | 直接处理已有 PLY 的路径 |
| `--image_size` | `None` | `--ply` 的画布，默认 `2*cx x 2*cy` |
| `--input_c2w_json` | `None` | `--ply` 输入的 c2w（相机→世界） |

---

## 4. 典型运行命令

```bash
# 阶段 1：SAM 批量分割
python -m segment.run_segmentation --checkpoint weights/sam_vit_h_4b8939.pth \
    --data_root /data/xje/datasets/brokenchairs180k/shapes

# 阶段 1 评估：mIoU
python test.py --checkpoint weights/sam_vit_h_4b8939.pth

# 阶段 2+3：DA3 点云 + 与 RGB 对齐的深度图（默认）
python depth.py --shape_filter shape_1127 --max_images 10

# 阶段 3 备选：DA3 原始深度图 + mask（完全不吃外参）
python depth.py --shape_filter shape_1127 --depth_source model

# 换一个新视角（不与 RGB 对齐）
python depth.py --shape_filter shape_1127 --render_view bird

# 本机处理已有 PLY（无需 GPU）
python depth.py --ply tmp/foo_points.ply --input_c2w_json c2w.json
```

---

## 5. 关键约定与踩坑记录（速查）

1. **两套 dataset 不要混**：评估用 `data_loader.py`（读彩色标注 `seg_new_*`），点云用 `data/dataset.py`（读 `sam_mask/*`）。
2. **只用内参**：K 是唯一的相机内参，RT / RT_ 全程不作为输入位姿。
3. **外参方向**：DA3 `extrinsics` 是 w2c，必须取逆成 c2w 再用；曾因搞反而导致深度图错位。
4. **对齐三要素**：`original` 视角 + 同 K 往返 + `auto_expand=False` + 原图尺寸画布 → PNG 与 RGB 逐像素对齐。
5. **每图一文件**：一张 query 图 = 一个 `<stem>_points.ply` + 一个 `<stem>_depth.png`，都在 `tmp/`，无合并文件。
6. **去孤立点**：按"到主体距离"删远处大簇，不只按簇大小；保底保留主体。
7. **中文路径**：PNG 用 `imencode+tofile` 写，绕开 `cv2.imwrite` 中文路径静默失败。
8. **米制缩放**：`focal/300`，且同步缩放 c2w 平移；`--no_metric_scale` 可关。
9. **上色**：2%–98% 分位 + 反向 JET，近红远蓝，无效像素黑。

---

## 6. 依赖

`requirements.txt`：

```
segment-anything
opencv-python
numpy
scipy
torch
torchvision
```

DA3 需额外按其官方仓库安装 `depth_anything_3`（见 2.1）。
