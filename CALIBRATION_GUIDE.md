# 标定板与平面映射使用说明

## 一、板型与坐标

四种板型均使用绝对行列 ID，坐标原点位于板中心，物理间距为 `s` mm。

| 样式 | `rows × cols` | 编码与标定点 |
| --- | --- | --- |
| `classic` | 棋盘格格子数 | 稀疏 16×16 点阵编码单元；四个非对称定位块；6 个数据字节 + 18 个 RS 纠错字节。编码中心用于定位，并可关联、细化其他棋盘角点 |
| `bullseye` | 棋盘格格子数 | 编码单元增加同心靶标；四个定位块；6 个数据字节 + 16 个 RS 纠错字节。中心靶标提供圆心定位，可补充未编码棋盘角点 |
| `ring_target` | 实际圆环靶标行列数 | 实心中心圆 + 16 扇区编码环；旋转/镜像自同步码本；行列各最多 27。每个圆心携带 ID，适合局部视场；`(0,0)` 中心圆较大 |
| `ring_anchor` | 含锚点的网格行列数 | 使用相同圆环编码，每隔四个网格替换为三扇环锚点。锚点验证方向并辅助局部圆心校正，输出点为成功解码的圆环中心 |

棋盘板默认以步长 3 稀疏布置编码单元，可用 `--markers` 指定位置。`ring_target` 的 12×16 为 192 个圆环；`ring_anchor` 的 12×16 为 12 个锚点和 180 个圆环。圆环板采用 16 位码本；棋盘板采用 RS 纠错。三扇环锚点分别位于 12、4、8 点钟方向，角宽 30°、25°、35°；方向验证成功后应用局部校正，其余点保留原始圆心。

| 样式 | 行 `r`、列 `c` 对应物理坐标 `(x,y)` |
| --- | --- |
| `classic` / `bullseye` | `((c-cols/2)×s, (r-rows/2)×s)` |
| `ring_target` / `ring_anchor` | `((c-(cols-1)/2)×s, (r-(rows-1)/2)×s)` |

保存板图时同时保存**生成元数据 JSON**，其中包含 `marker_style`、`spacing_mm`、行列与编码位置。双相机映射读取这份元数据；仿真真值 JSON 中的 `camera`、`pose`、`marker_centres` 用于误差检查。圆环的毫米坐标需要实际间距；CLI 解码时使用 `--ring-spacing`，并用 `--board-rows`、`--board-cols` 指定中心原点。默认间距 1.0 对应网格单位。

## 二、单相机 N 点平面标定

在固定工作平面上，使用 N 对像素坐标与板上物理坐标拟合图像→平面变换 `H`。

1. 在“标定板生成”页设置板型、行列和实际打印间距，保存 PNG/PDF 与生成元数据，将实物板固定在工作平面。
2. 在“图像解码”页选择图像和板参数，检测、核对 ID 与点位，导出“坐标对 JSON”。同名生成元数据可辅助填写参数。
3. 在“标定计算”页载入坐标对，选择模型、权重并开始标定，查看矩阵、内点和像素误差。棋盘板在编码关联成功后可补充棋盘角点；圆环板使用识别出的编码圆心。

坐标对格式：

```json
[
  {"pixel": [100, 100], "physical": [-10, -5]},
  {"pixel": [300, 100], "physical": [10, -5]},
  {"pixel": [300, 200], "physical": [10, 5]},
  {"pixel": [100, 200], "physical": [-10, 5]}
]
```

```powershell
.\.venv\Scripts\calibboard.exe calibrate points.json --mode projective --weight huber
```

`projective`、`affine`、`similarity` 理论最少点数分别为 4、3、2。投影与仿射求解需要二维分布的点，使用更多且覆盖工作区域的准确点可增强约束。权重 `least_squares`、`huber`、`tukey` 分别对应最小二乘及两种鲁棒拟合；`error_threshold_px` 控制报告状态。物理坐标与工作平面保持一致。

`decode` 的 JSON 记录标记详情；`calibrate` 读取 `pixel`/`physical` 数组。通过 GUI 导出、Python API 的 `marker_correspondences()`、`ring_marker_correspondences()`、`build_correspondences()`，或 `examples\delivery_demo.py` 中的转换过程构造坐标对。该流程求解平面变换；镜头内参与畸变参数可通过专门的相机标定流程取得。

## 三、双相机平面映射

两台相机观察**同一块固定平面板**的不同区域，通过全局编码 ID 分别建立板坐标与相机像素坐标的对应关系。支持视场分离，各侧至少需要 4 个二维分布、成功解码的点。

```text
板坐标 --H_board_to_A--> 相机 A 像素
板坐标 --H_board_to_B--> 相机 B 像素
H_A_to_B = H_board_to_B × inverse(H_board_to_A)
```

两侧各自使用 RANSAC 选取编码内点并拟合单应性，点数统计以实际解码结果为准。棋盘板的双相机流程使用编码中心，单相机 N 点流程还可关联其他棋盘角点。

1. 保存同一份板图与生成元数据，固定板与相机，拍摄 `camera_a.png`、`camera_b.png`。
2. 在“双相机映射”页选择两张图和生成元数据，计算并保存映射；已知镜头参数时同时提供 A、B 参数 JSON。
3. CLI 等价命令：

```powershell
.\.venv\Scripts\calibboard.exe map-cameras camera_a.png camera_b.png `
  --metadata board.json --output mapping.json
```

镜头参数示例（A、B 分别按实际值保存）：

```json
{"width":1280,"height":960,"fx":1200,"fy":1200,"cx":640,"cy":480,"k1":-0.08,"k2":0.02}
```

```powershell
.\.venv\Scripts\calibboard.exe map-cameras camera_a.png camera_b.png `
  --metadata board.json --camera-a a.json --camera-b b.json --output mapping.json
```

结果包含 `a_to_b`、`a_to_board`、`board_to_b` 矩阵，两侧 `inliers_a/b` 和训练内点平均误差 `mean_error_a_px/b_px`。`matrix_pixel_space` 为 `raw` 时，矩阵用于原始像素的平面近似；为 `undistorted` 时，矩阵用于去畸变像素。使用 `map_pixels()` 可将原始 A 像素依次去畸变、变换，再加上 B 镜头畸变：

```python
import json
from pathlib import Path
import numpy as np
from calibboard.camera_mapping import CameraMapping

mapping = CameraMapping.from_dict(
    json.loads(Path("mapping.json").read_text(encoding="utf-8"))
)
pixels_b = mapping.map_pixels(np.array([[320.0, 240.0]], dtype=np.float64))
```

映射作用于标定板所在的固定平面。相机位置或工作平面高度变化后重新标定。在实际工作区域使用额外测量点检查转移精度，同时记录两侧拟合误差。运行 `examples\delivery_demo.py` 可查看视场分离示例及模拟真值对照；其中输出坐标允许位于图像边界之外。
