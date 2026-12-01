# 编码标定板工具 1.0.0

生成、识别四种编码标定板，执行固定平面的 N 点标定和双相机坐标映射。推荐使用 Windows、Python 3.10（含 Tkinter）。

## 安装与启动

在项目目录打开 PowerShell：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps .
.\.venv\Scripts\calibboard.exe --version
.\.venv\Scripts\calibboard-gui.exe
```

`requirements.lock.txt` 固定已验证的 Python 3.10 运行与测试依赖，包含测试扩展所需依赖；`pyproject.toml` 保留项目声明的依赖范围。

图形界面也可通过 `.\.venv\Scripts\python.exe main.py` 启动，包含标定板生成、图像解码、标定计算、双相机映射和成像仿真五页。新目录安装时使用该目录新建的 `.venv`。

## 一键示例与测试

```powershell
.\.venv\Scripts\python.exe examples\delivery_demo.py --output-dir example_output
.\.venv\Scripts\python.exe examples\gui_smoke.py --input-dir example_output
.\.venv\Scripts\python.exe -m pytest -q
```

示例固定随机种子，依次调用 `generate`、`decode`、`calibrate`、`map-cameras`，生成 8×16 圆环板和两张视场分离的模拟图像。`example_output\report.json` 记录通过状态、两侧识别点数、共有 ID 数和真值转移误差；成功时退出码为 0。目录还包含板图与生成元数据、相机图像、解码结果、`points.json`、标定矩阵、映射矩阵和 `transfer_check.json`。转移检查使用模拟投影真值，包含图像范围外的板平面坐标。

GUI 自动检查依次操作生成、解码、标定和映射页，保存 `gui_board.png`、`gui_points.json`、`gui_mapping.json` 与 `gui_workflow_report.json`，完成后自动关窗。

测试覆盖编码纠错、四种板型、成像仿真、N 点标定、双相机映射、命令行示例和 GUI 开关窗；运行产物位于 `.test-output`。

## 单步命令

```powershell
.\.venv\Scripts\calibboard.exe --help
.\.venv\Scripts\calibboard.exe generate --rows 8 --cols 16 --spacing 5 --marker-style ring_target --output board_demo.png --metadata board_demo.json
.\.venv\Scripts\calibboard.exe decode board_demo.png --board-rows 8 --board-cols 16 --ring-spacing 5
.\.venv\Scripts\calibboard.exe calibrate example_output\points.json --mode projective --weight huber
.\.venv\Scripts\calibboard.exe map-cameras example_output\camera_a.png example_output\camera_b.png --metadata example_output\board.json --output example_output\mapping.json
```

`decode` 输出标记详情 JSON；标定所用 `points.json` 使用 `pixel`、`physical` 坐标对。GUI 可导出该格式，示例也展示了转换过程。物理单位、板型定义和镜头参数用法见 [CALIBRATION_GUIDE.md](CALIBRATION_GUIDE.md)。

## 目录导览

| 路径 | 内容 |
| --- | --- |
| `main.py` | GUI 启动入口 |
| `calibboard` | 算法、GUI、CLI 与成像仿真 Python 包 |
| `examples\delivery_demo.py` | 四条 CLI 命令的可重复完整示例 |
| `examples\gui_smoke.py` | GUI 四项工作流自动检查与关窗 |
| `tests` | 核心算法与交付回归测试 |
| `pyproject.toml`、`MANIFEST.in` | 依赖、入口与源码包配置 |
| `requirements.lock.txt` | 已验证的 Python 3.10 运行与测试依赖锁定清单 |
| `VERSION` | 版本号 1.0.0，与包及 CLI 一致 |
| `CALIBRATION_GUIDE.md` | 板型、坐标、标定与双相机映射说明 |
| `board` | 标定板图片、参数与不同位置的标定数据 |
| `board1&2` | 两组标定板图片与参数 |
| `board2`、`board3` | 标定板图片、参数与标定数据 |
| `test_calibG` | 左、中、右位置的标定图片与参数 |

交付程序最小集合：`calibboard`、`examples`、`tests`、`main.py`、`pyproject.toml`、`MANIFEST.in`、`requirements.lock.txt`、`VERSION`、`README.md`、`CALIBRATION_GUIDE.md`。数据目录按原目录名随项目保留；`.venv`、`.idea`、缓存及测试中间产物属于本机环境。

本次示例的图片和计算结果保存在 `examples\results`。
