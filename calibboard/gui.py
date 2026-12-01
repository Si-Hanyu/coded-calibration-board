from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from .calibration import CalibrationResult, fit_calibration
from .camera_mapping import calibrate_camera_images
from .decoder import (
    CoordinatePair,
    DecodeCancelled,
    DecodedMarker,
    build_correspondences,
    decode_image,
    marker_correspondences,
    ring_marker_correspondences,
)
from .generator import (
    BoardConfig,
    choose_marker_positions,
    generate_board,
    load_metadata,
    ring_anchor_positions,
    save_board,
    save_metadata,
)
from .simulator import (
    BoardPose,
    CameraModel,
    DEFAULT_MINIMUM_MARKER_PIXELS,
    DecodeEvaluation,
    ImageDegradation,
    count_size_qualified_markers,
    evaluate_decoding,
    random_pose,
    render_camera_view,
)


def parse_marker_positions(value: str) -> Tuple[Tuple[int, int], ...]:
    value = value.strip()
    if not value:
        return ()
    positions = []
    for item in value.split(","):
        parts = item.strip().split(":")
        if len(parts) != 2:
            raise ValueError("编码位置格式应为 行:列，例如 2:2,2:6")
        positions.append((int(parts[0]), int(parts[1])))
    return tuple(positions)


class ImagePreview(ttk.Frame):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self._source: Optional[Image.Image] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._canvas = tk.Canvas(
            self,
            background="#252526",
            highlightthickness=0,
            width=640,
            height=480,
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas.bind("<Configure>", self._redraw)

    def show(self, image: np.ndarray) -> None:
        if image.ndim == 2:
            self._source = Image.fromarray(image, mode="L")
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self._source = Image.fromarray(rgb)
        self._redraw()

    def clear(self) -> None:
        self._source = None
        self._photo = None
        self._canvas.delete("all")
        self._canvas.create_text(
            max(self._canvas.winfo_width() // 2, 1),
            max(self._canvas.winfo_height() // 2, 1),
            text="暂无图像",
            fill="#b0b0b0",
            font=("Microsoft YaHei UI", 14),
        )

    def _redraw(self, _event: object = None) -> None:
        if self._source is None:
            self.clear()
            return
        width = max(self._canvas.winfo_width() - 20, 1)
        height = max(self._canvas.winfo_height() - 20, 1)
        scale = min(width / self._source.width, height / self._source.height)
        size = (
            max(1, round(self._source.width * scale)),
            max(1, round(self._source.height * scale)),
        )
        resized = self._source.resize(size, Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)
        self._canvas.delete("all")
        self._canvas.create_image(
            self._canvas.winfo_width() // 2,
            self._canvas.winfo_height() // 2,
            image=self._photo,
            anchor=tk.CENTER,
        )


class CalibboardApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("编码标定板工具")
        self.geometry("1180x760")
        self.minsize(980, 640)
        self._board_image: Optional[np.ndarray] = None
        self._board_config: Optional[BoardConfig] = None
        self._decode_image: Optional[np.ndarray] = None
        self._decoded_markers: Sequence[DecodedMarker] = ()
        self._coordinate_pairs: Sequence[CoordinatePair] = ()
        self._simulation_image: Optional[np.ndarray] = None
        self._simulation_result = None
        self._decode_cancel = threading.Event()
        self._decode_progress_events: "queue.Queue[Tuple[float, str]]" = queue.Queue()
        self._status = tk.StringVar(value="就绪")
        self._configure_style()
        self._build_ui()

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 15, "bold"))
        style.configure("Heading.TLabel", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("TButton", padding=(10, 5))

    def _build_ui(self) -> None:
        header = ttk.Frame(self, padding=(16, 12))
        header.pack(fill=tk.X)
        ttk.Label(header, text="编码标定板生成与标定", style="Title.TLabel").pack(
            side=tk.LEFT
        )

        self._tabs = ttk.Notebook(self)
        self._tabs.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))
        self._generate_tab = ttk.Frame(self._tabs)
        self._decode_tab = ttk.Frame(self._tabs)
        self._calibrate_tab = ttk.Frame(self._tabs)
        self._mapping_tab = ttk.Frame(self._tabs)
        self._simulation_tab = ttk.Frame(self._tabs)
        self._tabs.add(self._generate_tab, text="  标定板生成  ")
        self._tabs.add(self._decode_tab, text="  图像解码  ")
        self._tabs.add(self._simulation_tab, text="  位姿仿真测试  ")
        self._tabs.add(self._calibrate_tab, text="  标定计算  ")
        self._tabs.add(self._mapping_tab, text="  双相机映射  ")
        self._build_generate_tab()
        self._build_decode_tab()
        self._build_simulation_tab()
        self._build_calibrate_tab()
        self._build_mapping_tab()

        ttk.Separator(self).pack(fill=tk.X)
        ttk.Label(self, textvariable=self._status, padding=(12, 6)).pack(
            fill=tk.X
        )

    @staticmethod
    def _field(
        parent: tk.Misc,
        row: int,
        label: str,
        variable: tk.Variable,
        width: int = 18,
    ) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=4)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=1, sticky=tk.EW, padx=(8, 0), pady=4)
        return entry

    def _build_generate_tab(self) -> None:
        controls = ttk.LabelFrame(
            self._generate_tab, text="生成参数", padding=12
        )
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 6), pady=12)
        preview_frame = ttk.LabelFrame(
            self._generate_tab, text="打印预览", padding=8
        )
        preview_frame.pack(
            side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 12), pady=12
        )

        self._rows = tk.StringVar(value="12")
        self._cols = tk.StringVar(value="16")
        self._spacing = tk.StringVar(value="5.0")
        self._marker_positions = tk.StringVar(value="")
        self._marker_stride = tk.StringVar(value="3")
        self._cell_pixels = tk.StringVar(value="120")
        self._margin_pixels = tk.StringVar(value="120")
        self._marker_span = tk.StringVar(value="2.0")
        self._marker_style = tk.StringVar(value="classic")
        self._save_metadata = tk.BooleanVar(value=True)

        self._field(controls, 0, "棋盘行数", self._rows)
        self._field(controls, 1, "棋盘列数", self._cols)
        self._field(controls, 2, "单格尺寸 (mm)", self._spacing)
        self._field(controls, 3, "编码位置", self._marker_positions, 28)
        ttk.Label(controls, text="留空时按步长自动布置", foreground="#666").grid(
            row=4, column=0, columnspan=2, sticky=tk.W
        )
        self._field(controls, 5, "自动布置步长", self._marker_stride)
        self._field(controls, 6, "单格像素", self._cell_pixels)
        self._field(controls, 7, "页边距像素", self._margin_pixels)
        self._field(controls, 8, "编码单元跨度", self._marker_span)
        ttk.Label(controls, text="标定板样式").grid(
            row=9, column=0, sticky=tk.W, pady=4
        )
        ttk.Combobox(
            controls,
            textvariable=self._marker_style,
            values=("classic", "bullseye", "ring_target", "ring_anchor"),
            state="readonly",
            width=16,
        ).grid(row=9, column=1, sticky=tk.EW, padx=(8, 0), pady=4)
        ttk.Checkbutton(
            controls,
            text="同时保存 JSON 元数据",
            variable=self._save_metadata,
        ).grid(row=10, column=0, columnspan=2, sticky=tk.W, pady=(8, 12))
        ttk.Button(
            controls, text="生成预览", command=self._generate_preview
        ).grid(row=11, column=0, columnspan=2, sticky=tk.EW, pady=4)
        self._save_button = ttk.Button(
            controls,
            text="保存 PNG / PDF",
            command=self._save_generated_board,
            state=tk.DISABLED,
        )
        self._save_button.grid(
            row=12, column=0, columnspan=2, sticky=tk.EW, pady=4
        )
        controls.columnconfigure(1, weight=1)

        self._board_preview = ImagePreview(preview_frame)
        self._board_preview.pack(fill=tk.BOTH, expand=True)
        self._board_preview.clear()

    def _read_board_config(self) -> BoardConfig:
        rows = int(self._rows.get())
        cols = int(self._cols.get())
        marker_style = self._marker_style.get()
        if marker_style == "ring_target":
            positions = tuple(
                (row, col)
                for row in range(rows)
                for col in range(cols)
            )
        elif marker_style == "ring_anchor":
            anchors = set(ring_anchor_positions(rows, cols))
            positions = tuple(
                (row, col)
                for row in range(rows)
                for col in range(cols)
                if (row, col) not in anchors
            )
        else:
            positions = parse_marker_positions(self._marker_positions.get())
            if not positions:
                positions = choose_marker_positions(
                    rows, cols, int(self._marker_stride.get())
                )
        return BoardConfig(
            rows=rows,
            cols=cols,
            spacing_mm=float(self._spacing.get()),
            marker_positions=positions,
            cell_pixels=int(self._cell_pixels.get()),
            margin_pixels=int(self._margin_pixels.get()),
            marker_span_cells=float(self._marker_span.get()),
            marker_style=marker_style,
        )

    def _generate_preview(self) -> None:
        try:
            config = self._read_board_config()
            image = generate_board(config)
        except (TypeError, ValueError) as exc:
            messagebox.showerror("参数错误", str(exc), parent=self)
            return
        self._board_config = config
        self._board_image = image
        self._board_preview.show(image)
        self._save_button.configure(state=tk.NORMAL)
        self._status.set(
            f"已生成 {config.rows}×{config.cols} 棋盘，"
            f"包含 {len(config.marker_positions)} 个编码单元"
        )

    def _save_generated_board(self) -> None:
        if self._board_image is None or self._board_config is None:
            return
        filename = filedialog.asksaveasfilename(
            parent=self,
            title="保存标定板",
            defaultextension=".png",
            filetypes=(("PNG 图像", "*.png"), ("PDF 文档", "*.pdf")),
        )
        if not filename:
            return
        try:
            output = Path(filename)
            save_board(self._board_image, output)
            if self._save_metadata.get():
                save_metadata(self._board_config, output.with_suffix(".json"))
        except (OSError, ValueError) as exc:
            messagebox.showerror("保存失败", str(exc), parent=self)
            return
        self._status.set(f"已保存：{filename}")

    def _build_decode_tab(self) -> None:
        left = ttk.Frame(self._decode_tab, padding=12)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right = ttk.LabelFrame(self._decode_tab, text="解码结果", padding=8)
        right.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 12), pady=12)

        toolbar = ttk.Frame(left)
        toolbar.pack(fill=tk.X, pady=(0, 8))
        self._decode_path = tk.StringVar()
        ttk.Entry(toolbar, textvariable=self._decode_path).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(toolbar, text="选择图像", command=self._select_decode_image).pack(
            side=tk.LEFT, padx=(8, 0)
        )
        self._decode_button = ttk.Button(
            toolbar, text="检测并解码", command=self._start_decode
        )
        self._decode_button.pack(side=tk.LEFT, padx=(8, 0))
        self._cancel_decode_button = ttk.Button(
            toolbar,
            text="取消",
            command=self._cancel_decode,
            state=tk.DISABLED,
        )
        self._cancel_decode_button.pack(side=tk.LEFT, padx=(8, 0))

        dimensions = ttk.Frame(left)
        dimensions.pack(fill=tk.X, pady=(0, 8))
        self._decode_rows = tk.StringVar()
        self._decode_cols = tk.StringVar()
        self._decode_ring_spacing = tk.StringVar()
        self._partial_decode_fallback = tk.BooleanVar(value=False)
        ttk.Label(dimensions, text="棋盘行数（可选）").pack(side=tk.LEFT)
        ttk.Entry(dimensions, textvariable=self._decode_rows, width=8).pack(
            side=tk.LEFT, padx=(6, 16)
        )
        ttk.Label(dimensions, text="棋盘列数（可选）").pack(side=tk.LEFT)
        ttk.Entry(dimensions, textvariable=self._decode_cols, width=8).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Label(dimensions, text="圆环板间距/mm").pack(
            side=tk.LEFT, padx=(16, 0)
        )
        ttk.Entry(
            dimensions,
            textvariable=self._decode_ring_spacing,
            width=8,
        ).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(
            dimensions,
            text="三定位块恢复（较慢）",
            variable=self._partial_decode_fallback,
        ).pack(side=tk.LEFT, padx=(16, 0))

        self._decode_preview = ImagePreview(left)
        self._decode_preview.pack(fill=tk.BOTH, expand=True)
        self._decode_preview.clear()
        self._decode_progress = ttk.Progressbar(
            left, mode="determinate", maximum=100, value=0
        )
        self._decode_progress.pack(fill=tk.X, pady=(8, 0))

        columns = ("row", "col", "spacing", "physical", "pixel", "center")
        self._decode_tree = ttk.Treeview(
            right, columns=columns, show="headings", height=22
        )
        headings = {
            "row": "行",
            "col": "列",
            "spacing": "间距/mm",
            "physical": "物理坐标/mm",
            "pixel": "像素坐标",
            "center": "中心定位",
        }
        widths = {
            "row": 45,
            "col": 45,
            "spacing": 75,
            "physical": 145,
            "pixel": 145,
            "center": 75,
        }
        for name in columns:
            self._decode_tree.heading(name, text=headings[name])
            self._decode_tree.column(name, width=widths[name], anchor=tk.CENTER)
        self._decode_tree.pack(fill=tk.BOTH, expand=True)
        self._export_pairs_button = ttk.Button(
            right,
            text="导出坐标对 JSON",
            command=self._export_coordinate_pairs,
            state=tk.DISABLED,
        )
        self._export_pairs_button.pack(fill=tk.X, pady=(8, 0))

    def _select_decode_image(self) -> None:
        filename = filedialog.askopenfilename(
            parent=self,
            title="选择标定板图像",
            filetypes=(
                ("图像文件", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
                ("所有文件", "*.*"),
            ),
        )
        if not filename:
            return
        image = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if image is None:
            messagebox.showerror("读取失败", f"无法读取图像：{filename}", parent=self)
            return
        self._decode_path.set(filename)
        self._decode_image = image
        self._decode_preview.show(image)
        self._decode_anchor_positions = ()
        metadata_path = Path(filename).with_suffix(".json")
        metadata_loaded = False
        if metadata_path.exists():
            try:
                metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
                if "rows" in metadata and "cols" in metadata:
                    rows = int(metadata["rows"])
                    cols = int(metadata["cols"])
                elif metadata.get("marker_centres"):
                    indexes = [
                        tuple(map(int, key.split(":")))
                        for key in metadata["marker_centres"]
                    ]
                    rows = max(row for row, _ in indexes) + 1
                    cols = max(col for _, col in indexes) + 1
                else:
                    raise KeyError("rows and cols")
                self._decode_rows.set(str(rows))
                self._decode_cols.set(str(cols))
                if metadata.get("marker_style") in ("ring_target", "ring_anchor"):
                    self._decode_ring_spacing.set(
                        str(float(metadata["spacing_mm"]))
                    )
                if metadata.get("marker_style") == "ring_anchor":
                    self._decode_anchor_positions = tuple(
                        (int(row), int(col))
                        for row, col in metadata.get("anchor_positions", ())
                    )
                metadata_loaded = True
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                metadata_loaded = False
        suffix = "，已读取同名元数据" if metadata_loaded else ""
        self._status.set(f"已载入：{filename}{suffix}")

    def _start_decode(self) -> None:
        path = self._decode_path.get().strip()
        if not path:
            messagebox.showwarning("缺少图像", "请先选择待解码图像。", parent=self)
            return
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            messagebox.showerror("读取失败", f"无法读取图像：{path}", parent=self)
            return
        try:
            rows, cols = self._optional_decode_dimensions()
            use_partial_fallback = self._partial_decode_fallback.get()
            ring_spacing = self._decode_ring_spacing.get().strip()
            ring_spacing_mm = float(ring_spacing) if ring_spacing else None
            if ring_spacing_mm is not None and ring_spacing_mm <= 0:
                raise ValueError("圆环板物理间距必须为正数")
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc), parent=self)
            return
        self._decode_image = image
        self._decode_cancel.clear()
        while not self._decode_progress_events.empty():
            self._decode_progress_events.get_nowait()
        self._decode_progress.configure(value=0)
        self._decode_button.configure(state=tk.DISABLED)
        self._cancel_decode_button.configure(state=tk.NORMAL)
        self._status.set("正在检测定位块并执行 RS 解码…")
        self.after(50, self._poll_decode_progress)

        def work() -> None:
            try:
                markers = decode_image(
                    image,
                    cancelled=self._decode_cancel.is_set,
                    progress=self._report_decode_progress,
                    use_partial_fallback=use_partial_fallback,
                    ring_spacing_mm=ring_spacing_mm,
                    ring_rows=rows,
                    ring_cols=cols,
                    ring_anchor_positions=getattr(
                        self, "_decode_anchor_positions", ()
                    ),
                )
                ring_detected = bool(markers) and all(
                    marker.center_method.startswith("ring_circle")
                    for marker in markers
                )
                if ring_detected:
                    pairs = ring_marker_correspondences(
                        markers, rows, cols
                    )
                elif rows is not None and markers:
                    pairs = build_correspondences(image, markers, rows, cols)
                else:
                    pairs = marker_correspondences(markers)
                self.after(
                    0,
                    lambda: self._finish_decode(
                        markers, pairs, rows, cols, None
                    ),
                )
            except Exception as exc:
                self.after(
                    0,
                    lambda error=exc: self._finish_decode(
                        (), (), rows, cols, error
                    ),
                )

        threading.Thread(target=work, daemon=True).start()

    def _report_decode_progress(self, fraction: float, phase: str) -> None:
        self._decode_progress_events.put((fraction, phase))

    def _poll_decode_progress(self) -> None:
        latest = None
        while True:
            try:
                latest = self._decode_progress_events.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            fraction, phase = latest
            self._decode_progress.configure(value=round(fraction * 100))
            self._status.set(f"{phase}：{round(fraction * 100)}%")
        if str(self._decode_button["state"]) == tk.DISABLED:
            self.after(50, self._poll_decode_progress)

    def _cancel_decode(self) -> None:
        self._decode_cancel.set()
        self._cancel_decode_button.configure(state=tk.DISABLED)
        self._status.set("正在取消解码…")

    def _optional_decode_dimensions(self) -> Tuple[Optional[int], Optional[int]]:
        row_value = self._decode_rows.get().strip()
        col_value = self._decode_cols.get().strip()
        if bool(row_value) != bool(col_value):
            raise ValueError("棋盘行数和列数必须同时填写")
        if not row_value:
            return None, None
        rows, cols = int(row_value), int(col_value)
        if rows < 1 or cols < 1:
            raise ValueError("棋盘行数和列数必须为正整数")
        return rows, cols

    def _finish_decode(
        self,
        markers: Sequence[DecodedMarker],
        pairs: Sequence[CoordinatePair],
        board_rows: Optional[int],
        board_cols: Optional[int],
        error: Optional[Exception],
    ) -> None:
        self._decode_button.configure(state=tk.NORMAL)
        self._cancel_decode_button.configure(state=tk.DISABLED)
        if isinstance(error, DecodeCancelled):
            self._decode_progress.configure(value=0)
            self._status.set("解码已取消")
            return
        if error is not None:
            self._decode_progress.configure(value=0)
            messagebox.showerror("解码失败", str(error), parent=self)
            self._status.set("解码失败")
            return
        self._decode_progress.configure(value=100)
        self._decoded_markers = markers
        self._coordinate_pairs = pairs
        for item in self._decode_tree.get_children():
            self._decode_tree.delete(item)
        for marker in markers:
            if (
                marker.center_method.startswith("ring_circle")
                and board_rows is not None
            ):
                physical = (
                    (marker.payload.col - (board_cols - 1) / 2.0)
                    * marker.payload.spacing_mm,
                    (marker.payload.row - (board_rows - 1) / 2.0)
                    * marker.payload.spacing_mm,
                )
            else:
                physical = (
                    marker.payload.centered_physical_xy(
                        board_rows, board_cols
                    )
                    if board_rows is not None
                    else marker.board_xy
                )
            self._decode_tree.insert(
                "",
                tk.END,
                values=(
                    marker.payload.row,
                    marker.payload.col,
                    f"{marker.payload.spacing_mm:.3f}",
                    f"({physical[0]:.3f}, {physical[1]:.3f})",
                    f"({marker.image_xy[0]:.2f}, {marker.image_xy[1]:.2f})",
                    marker.center_method,
                ),
            )
        if self._decode_image is not None:
            annotated = cv2.cvtColor(self._decode_image, cv2.COLOR_GRAY2BGR)
            for marker in markers:
                corners = np.round(marker.corners).astype(np.int32)
                cv2.polylines(annotated, [corners], True, (0, 180, 0), 3)
                centre = tuple(np.round(marker.image_xy).astype(int))
                cv2.circle(annotated, centre, 6, (0, 0, 255), -1)
                cv2.putText(
                    annotated,
                    f"{marker.payload.row}:{marker.payload.col}",
                    (centre[0] + 8, centre[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
            self._decode_preview.show(annotated)
        self._export_pairs_button.configure(
            state=tk.NORMAL if pairs else tk.DISABLED
        )
        ring_detected = bool(markers) and all(
            marker.center_method.startswith("ring_circle")
            for marker in markers
        )
        if ring_detected and not self._decode_ring_spacing.get().strip():
            suffix = (
                f"，形成 {len(pairs)} 个圆心坐标对"
                "（未提供间距，物理坐标单位为网格间距）"
            )
        elif pairs and board_rows is None:
            suffix = (
                f"，形成 {len(pairs)} 个编码中心坐标对"
                "（物理坐标原点为棋盘左上角）"
            )
        elif pairs:
            suffix = f"，形成 {len(pairs)} 个完整坐标对"
        else:
            suffix = ""
        self._status.set(f"解码完成：识别 {len(markers)} 个编码单元{suffix}")
        if not markers:
            messagebox.showwarning(
                "未识别到编码",
                "未检测到有效编码单元，请检查图像清晰度、对比度和编码单元尺寸。",
                parent=self,
            )

    def _export_coordinate_pairs(self) -> None:
        if not self._coordinate_pairs:
            return
        filename = filedialog.asksaveasfilename(
            parent=self,
            title="导出坐标对",
            defaultextension=".json",
            filetypes=(("JSON 文件", "*.json"),),
        )
        if not filename:
            return
        center_methods = {
            (marker.payload.row, marker.payload.col): marker.center_method
            for marker in self._decoded_markers
        }
        content = []
        for pair in self._coordinate_pairs:
            item = {
                "pixel": list(pair.image_xy),
                "physical": list(pair.physical_xy),
                "row": pair.row,
                "col": pair.col,
                "encoded": pair.encoded,
            }
            if pair.encoded:
                item["center_method"] = center_methods.get(
                    (pair.row, pair.col), "geometry"
                )
            content.append(item)
        try:
            Path(filename).write_text(
                json.dumps(content, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            messagebox.showerror("导出失败", str(exc), parent=self)
            return
        self._calibration_path.set(filename)
        self._status.set(f"已导出 {len(content)} 个坐标对：{filename}")

    def _build_simulation_tab(self) -> None:
        controls = ttk.LabelFrame(
            self._simulation_tab, text="相机、位姿与退化参数", padding=12
        )
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 6), pady=12)
        centre = ttk.LabelFrame(
            self._simulation_tab, text="仿真相机图像", padding=8
        )
        centre.pack(
            side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=12
        )
        results = ttk.LabelFrame(
            self._simulation_tab, text="解码评测", padding=8
        )
        results.pack(side=tk.LEFT, fill=tk.Y, padx=(6, 12), pady=12)

        defaults = {
            "width": "1280",
            "height": "960",
            "fx": "1200",
            "fy": "1200",
            "rx": "8",
            "ry": "-10",
            "rz": "5",
            "tx": "0",
            "ty": "0",
            "tz": "120",
            "k1": "-0.08",
            "k2": "0.02",
            "p1": "0.0",
            "p2": "0.0",
            "k3": "0.0",
            "noise": "2.0",
            "blur": "3",
            "motion": "0",
            "gradient": "0.10",
            "jpeg": "92",
            "occlusion": "0.0",
            "seed": "42",
            "batch": "10",
            "distance_variation": "15",
        }
        self._sim_vars = {
            name: tk.StringVar(value=value) for name, value in defaults.items()
        }
        labels = (
            ("width", "图像宽度"),
            ("height", "图像高度"),
            ("fx", "焦距 fx"),
            ("fy", "焦距 fy"),
            ("rx", "俯仰 rx (°)"),
            ("ry", "偏航 ry (°)"),
            ("rz", "滚转 rz (°)"),
            ("tx", "平移 tx (mm)"),
            ("ty", "平移 ty (mm)"),
            ("tz", "距离 tz (mm)"),
            ("k1", "径向畸变 k1"),
            ("k2", "径向畸变 k2"),
            ("p1", "切向畸变 p1"),
            ("p2", "切向畸变 p2"),
            ("k3", "径向畸变 k3"),
            ("noise", "噪声 σ"),
            ("blur", "高斯模糊核"),
            ("motion", "运动模糊长度"),
            ("gradient", "亮度梯度"),
            ("jpeg", "JPEG 质量"),
            ("occlusion", "遮挡比例"),
            ("seed", "随机种子"),
            ("batch", "批量测试数量"),
            ("distance_variation", "距离变化范围 (%)"),
        )
        split = (len(labels) + 1) // 2
        for index, (name, label) in enumerate(labels):
            row = index % split
            column = 0 if index < split else 2
            ttk.Label(controls, text=label).grid(
                row=row, column=column, sticky=tk.W, padx=(8 if column else 0, 0), pady=4
            )
            ttk.Entry(
                controls, textvariable=self._sim_vars[name], width=11
            ).grid(row=row, column=column + 1, sticky=tk.EW, padx=(6, 0), pady=4)
        button_row = split
        ttk.Button(
            controls, text="随机位姿", command=self._randomize_simulation_pose
        ).grid(row=button_row, column=0, columnspan=4, sticky=tk.EW, pady=(10, 3))
        self._simulate_button = ttk.Button(
            controls, text="生成并测试", command=self._start_simulation
        )
        self._simulate_button.grid(
            row=button_row + 1, column=0, columnspan=4, sticky=tk.EW, pady=3
        )
        self._batch_simulate_button = ttk.Button(
            controls, text="批量随机测试", command=self._start_batch_simulation
        )
        self._batch_simulate_button.grid(
            row=button_row + 2, column=0, columnspan=4, sticky=tk.EW, pady=3
        )
        self._save_simulation_button = ttk.Button(
            controls,
            text="保存图像与真值",
            command=self._save_simulation,
            state=tk.DISABLED,
        )
        self._save_simulation_button.grid(
            row=button_row + 3, column=0, columnspan=4, sticky=tk.EW, pady=3
        )
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)

        self._simulation_preview = ImagePreview(centre)
        self._simulation_preview.pack(fill=tk.BOTH, expand=True)
        self._simulation_preview.clear()
        self._simulation_progress = ttk.Progressbar(
            centre, mode="determinate", maximum=100, value=0
        )
        self._simulation_progress.pack(fill=tk.X, pady=(8, 0))

        self._simulation_text = tk.Text(
            results,
            width=34,
            wrap=tk.WORD,
            font=("Consolas", 10),
            relief=tk.FLAT,
            padx=10,
            pady=10,
        )
        self._simulation_text.pack(fill=tk.BOTH, expand=True)
        self._set_simulation_text("请先在“标定板生成”页生成标定板。\n")

    def _set_simulation_text(self, text: str) -> None:
        self._simulation_text.configure(state=tk.NORMAL)
        self._simulation_text.delete("1.0", tk.END)
        self._simulation_text.insert(tk.END, text)
        self._simulation_text.configure(state=tk.DISABLED)

    def _read_simulation_settings(
        self,
    ) -> Tuple[CameraModel, BoardPose, ImageDegradation]:
        values = self._sim_vars
        width = int(values["width"].get())
        height = int(values["height"].get())
        camera = CameraModel(
            width=width,
            height=height,
            fx=float(values["fx"].get()),
            fy=float(values["fy"].get()),
            cx=width / 2.0,
            cy=height / 2.0,
            k1=float(values["k1"].get()),
            k2=float(values["k2"].get()),
            p1=float(values["p1"].get()),
            p2=float(values["p2"].get()),
            k3=float(values["k3"].get()),
        )
        pose = BoardPose(
            rx_deg=float(values["rx"].get()),
            ry_deg=float(values["ry"].get()),
            rz_deg=float(values["rz"].get()),
            tx_mm=float(values["tx"].get()),
            ty_mm=float(values["ty"].get()),
            tz_mm=float(values["tz"].get()),
        )
        degradation = ImageDegradation(
            gaussian_noise_sigma=float(values["noise"].get()),
            gaussian_blur_kernel=int(values["blur"].get()),
            motion_blur_length=int(values["motion"].get()),
            brightness_gradient=float(values["gradient"].get()),
            jpeg_quality=int(values["jpeg"].get()),
            occlusion_fraction=float(values["occlusion"].get()),
            seed=int(values["seed"].get()),
        )
        camera.validate()
        pose.validate()
        degradation.validate()
        return camera, pose, degradation

    def _ensure_board(self) -> Tuple[np.ndarray, BoardConfig]:
        if self._board_image is None or self._board_config is None:
            config = self._read_board_config()
            self._board_image = generate_board(config)
            self._board_config = config
            self._board_preview.show(self._board_image)
            self._save_button.configure(state=tk.NORMAL)
        return self._board_image, self._board_config

    def _randomize_simulation_pose(self) -> None:
        try:
            seed = int(self._sim_vars["seed"].get())
            distance = float(self._sim_vars["tz"].get())
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc), parent=self)
            return
        pose = random_pose(np.random.default_rng(seed), distance, 25.0, 20.0, 8.0)
        for name, value in (
            ("rx", pose.rx_deg),
            ("ry", pose.ry_deg),
            ("rz", pose.rz_deg),
            ("tx", pose.tx_mm),
            ("ty", pose.ty_mm),
            ("tz", pose.tz_mm),
        ):
            self._sim_vars[name].set(f"{value:.3f}")
        self._sim_vars["seed"].set(str(seed + 1))
        self._status.set("已生成一组随机标定板位姿")

    def _start_simulation(self) -> None:
        try:
            board, config = self._ensure_board()
            camera, pose, degradation = self._read_simulation_settings()
        except (TypeError, ValueError) as exc:
            messagebox.showerror("参数错误", str(exc), parent=self)
            return
        self._set_simulation_busy(True)
        self._simulation_progress.configure(value=10)
        self._status.set("正在生成相机成像仿真…")

        def work() -> None:
            try:
                simulation = render_camera_view(
                    board, config, camera, pose, degradation
                )
                start = time.perf_counter()
                markers = decode_image(
                    simulation.image,
                    use_partial_fallback=True,
                    expected_marker_count=count_size_qualified_markers(
                        simulation
                    ),
                    ring_spacing_mm=(
                        config.spacing_mm
                        if config.marker_style in ("ring_target", "ring_anchor")
                        else None
                    ),
                    ring_rows=config.rows,
                    ring_cols=config.cols,
                    ring_anchor_positions=(
                        ring_anchor_positions(config.rows, config.cols)
                        if config.marker_style == "ring_anchor"
                        else ()
                    ),
                )
                elapsed = time.perf_counter() - start
                evaluation = evaluate_decoding(simulation, markers, elapsed)
                self.after(
                    0,
                    lambda: self._finish_simulation(
                        simulation, markers, evaluation, None
                    ),
                )
            except Exception as exc:
                self.after(
                    0,
                    lambda error=exc: self._finish_simulation(
                        None, (), None, error
                    ),
                )

        threading.Thread(target=work, daemon=True).start()

    def _set_simulation_busy(self, busy: bool) -> None:
        state = tk.DISABLED if busy else tk.NORMAL
        self._simulate_button.configure(state=state)
        self._batch_simulate_button.configure(state=state)

    def _finish_simulation(
        self,
        simulation,
        markers: Sequence[DecodedMarker],
        evaluation: Optional[DecodeEvaluation],
        error: Optional[Exception],
    ) -> None:
        self._set_simulation_busy(False)
        if error is not None or simulation is None or evaluation is None:
            self._simulation_progress.configure(value=0)
            messagebox.showerror("仿真失败", str(error), parent=self)
            self._status.set("仿真失败")
            return
        self._simulation_result = simulation
        self._simulation_image = simulation.image
        annotated = cv2.cvtColor(simulation.image, cv2.COLOR_GRAY2BGR)
        for point in simulation.marker_centres.values():
            cv2.drawMarker(
                annotated,
                tuple(np.round(point).astype(int)),
                (0, 0, 255),
                cv2.MARKER_CROSS,
                14,
                2,
            )
        for marker in markers:
            cv2.polylines(
                annotated,
                [np.round(marker.corners).astype(np.int32)],
                True,
                (0, 200, 0),
                2,
            )
        self._simulation_preview.show(annotated)
        self._simulation_progress.configure(value=100)
        self._save_simulation_button.configure(state=tk.NORMAL)
        self._set_simulation_text(self._format_evaluation(evaluation))
        self._status.set(
            f"仿真完成：召回率 {evaluation.recall:.1%}，"
            f"耗时 {evaluation.elapsed_seconds:.3f} 秒"
        )

    @staticmethod
    def _format_evaluation(evaluation: DecodeEvaluation) -> str:
        mean_error = (
            f"{evaluation.mean_centre_error_px:.3f}"
            if np.isfinite(evaluation.mean_centre_error_px)
            else "N/A"
        )
        max_error = (
            f"{evaluation.max_centre_error_px:.3f}"
            if np.isfinite(evaluation.max_centre_error_px)
            else "N/A"
        )
        return (
            f"期望编码数：{evaluation.expected_markers}\n"
            f"完整可见数：{evaluation.visible_markers}\n"
            f"尺寸达标数（≥{DEFAULT_MINIMUM_MARKER_PIXELS:.0f} px）："
            f"{evaluation.decodable_markers}\n"
            f"检测编码数：{evaluation.detected_markers}\n"
            f"正确编码数：{evaluation.correct_markers}\n"
            f"误检数：{evaluation.false_positives}\n\n"
            f"召回率：{evaluation.recall:.2%}\n"
            f"可见召回率：{evaluation.visible_recall:.2%}\n"
            f"可解码召回率：{evaluation.decodable_recall:.2%}\n"
            f"准确率：{evaluation.precision:.2%}\n"
            f"平均中心误差：{mean_error} px\n"
            f"最大中心误差：{max_error} px\n"
            f"解码耗时：{evaluation.elapsed_seconds:.3f} s\n"
        )

    def _start_batch_simulation(self) -> None:
        try:
            board, config = self._ensure_board()
            camera, _, degradation = self._read_simulation_settings()
            count = int(self._sim_vars["batch"].get())
            base_distance = float(self._sim_vars["tz"].get())
            distance_variation = (
                float(self._sim_vars["distance_variation"].get()) / 100.0
            )
            seed = int(self._sim_vars["seed"].get())
            if not 1 <= count <= 100:
                raise ValueError("批量测试数量必须在 1 到 100 之间")
            if not 0 <= distance_variation < 1:
                raise ValueError("距离变化范围必须在 0% 到 100% 之间")
        except (TypeError, ValueError) as exc:
            messagebox.showerror("参数错误", str(exc), parent=self)
            return
        self._set_simulation_busy(True)
        self._simulation_progress.configure(value=0)
        self._status.set(f"正在执行 {count} 组随机位姿测试…")
        batch_context = {
            "seed": seed,
            "distance_variation": distance_variation,
            "image_size": (camera.width, camera.height),
            "focal_length": (camera.fx, camera.fy),
            "distortion": (camera.k1, camera.k2, camera.p1, camera.p2, camera.k3),
            "marker_count": len(config.marker_positions),
        }

        def work() -> None:
            try:
                rng = np.random.default_rng(seed)
                evaluations = []
                last = None
                for index in range(count):
                    pose = random_pose(
                        rng,
                        base_distance,
                        25.0,
                        20.0,
                        8.0,
                        distance_variation=distance_variation,
                    )
                    sample_degradation = ImageDegradation(
                        **{
                            **degradation.__dict__,
                            "seed": seed + index,
                        }
                    )
                    simulation = render_camera_view(
                        board, config, camera, pose, sample_degradation
                    )
                    start = time.perf_counter()
                    markers = decode_image(
                        simulation.image,
                        use_partial_fallback=True,
                        expected_marker_count=count_size_qualified_markers(
                            simulation
                        ),
                        ring_spacing_mm=(
                            config.spacing_mm
                            if config.marker_style in ("ring_target", "ring_anchor")
                            else None
                        ),
                        ring_rows=config.rows,
                        ring_cols=config.cols,
                        ring_anchor_positions=(
                            ring_anchor_positions(config.rows, config.cols)
                            if config.marker_style == "ring_anchor"
                            else ()
                        ),
                    )
                    evaluation = evaluate_decoding(
                        simulation, markers, time.perf_counter() - start
                    )
                    evaluations.append(evaluation)
                    last = (simulation, markers)
                    self.after(
                        0,
                        lambda value=index + 1: self._simulation_progress.configure(
                            value=100 * value / count
                        ),
                    )
                self.after(
                    0,
                    lambda: self._finish_batch_simulation(
                        evaluations,
                        last,
                        batch_context,
                        None,
                    ),
                )
            except Exception as exc:
                self.after(
                    0,
                    lambda error=exc: self._finish_batch_simulation(
                        (),
                        None,
                        batch_context,
                        error,
                    ),
                )

        threading.Thread(target=work, daemon=True).start()

    def _finish_batch_simulation(
        self,
        evaluations: Sequence[DecodeEvaluation],
        last,
        batch_context: dict,
        error: Optional[Exception],
    ) -> None:
        self._set_simulation_busy(False)
        if error is not None or not evaluations or last is None:
            self._simulation_progress.configure(value=0)
            messagebox.showerror("批量测试失败", str(error), parent=self)
            self._status.set("批量测试失败")
            return
        simulation, markers = last
        total_expected = sum(item.expected_markers for item in evaluations)
        total_visible = sum(item.visible_markers for item in evaluations)
        total_decodable = sum(item.decodable_markers for item in evaluations)
        total_correct = sum(item.correct_markers for item in evaluations)
        total_correct_visible = round(
            sum(item.visible_recall * item.visible_markers for item in evaluations)
        )
        total_correct_decodable = round(
            sum(
                item.decodable_recall * item.decodable_markers
                for item in evaluations
            )
        )
        total_detected = sum(item.detected_markers for item in evaluations)
        total_false = sum(item.false_positives for item in evaluations)
        errors = [
            item.mean_centre_error_px
            for item in evaluations
            if np.isfinite(item.mean_centre_error_px)
        ]
        decode_times = np.array(
            [item.elapsed_seconds for item in evaluations],
            dtype=np.float64,
        )
        width, height = batch_context["image_size"]
        fx, fy = batch_context["focal_length"]
        k1, k2, p1, p2, k3 = batch_context["distortion"]
        text = (
            f"随机位姿数量：{len(evaluations)}\n"
            f"随机种子：{batch_context['seed']}\n"
            f"距离变化：±{batch_context['distance_variation']:.0%}\n"
            f"图像尺寸：{width}×{height}\n"
            f"焦距：fx={fx:g}, fy={fy:g}\n"
            f"畸变：k1={k1:g}, k2={k2:g}, p1={p1:g}, "
            f"p2={p2:g}, k3={k3:g}\n"
            f"每张编码数：{batch_context['marker_count']}\n"
            f"三定位块恢复：启用\n\n"
            f"总期望编码数：{total_expected}\n"
            f"完整可见编码数：{total_visible}\n"
            f"尺寸达标编码数（≥{DEFAULT_MINIMUM_MARKER_PIXELS:.0f} px）："
            f"{total_decodable}\n"
            f"总正确编码数：{total_correct}\n"
            f"总误检数：{total_false}\n\n"
            f"总体召回率：{total_correct / total_expected:.2%}\n"
            f"可见召回率："
            f"{total_correct_visible / total_visible if total_visible else 1:.2%}\n"
            f"可解码召回率："
            f"{total_correct_decodable / total_decodable if total_decodable else 1:.2%}\n"
            f"总体准确率："
            f"{total_correct / total_detected if total_detected else 0:.2%}\n"
            f"平均中心误差："
            f"{np.mean(errors) if errors else float('nan'):.3f} px\n"
            f"解码耗时最小值：{np.min(decode_times):.3f} s\n"
            f"解码耗时中位数：{np.median(decode_times):.3f} s\n"
            f"平均解码耗时：{np.mean(decode_times):.3f} s\n"
            f"解码耗时 P95：{np.percentile(decode_times, 95):.3f} s\n"
            f"解码耗时最大值：{np.max(decode_times):.3f} s\n"
        )
        self._simulation_result = simulation
        self._simulation_image = simulation.image
        self._simulation_preview.show(simulation.image)
        self._save_simulation_button.configure(state=tk.NORMAL)
        self._simulation_progress.configure(value=100)
        self._set_simulation_text(text)
        self._status.set(
            f"批量测试完成：总体召回率 {total_correct / total_expected:.1%}"
        )

    def _save_simulation(self) -> None:
        if self._simulation_image is None or self._simulation_result is None:
            return
        filename = filedialog.asksaveasfilename(
            parent=self,
            title="保存仿真图像",
            defaultextension=".png",
            filetypes=(("PNG 图像", "*.png"),),
        )
        if not filename:
            return
        output = Path(filename)
        if not cv2.imwrite(str(output), self._simulation_image):
            messagebox.showerror("保存失败", f"无法写入：{output}", parent=self)
            return
        simulation = self._simulation_result
        truth = {
            "camera": simulation.camera.__dict__,
            "pose": simulation.pose.__dict__,
            "marker_centres": {
                f"{row}:{col}": list(point)
                for (row, col), point in simulation.marker_centres.items()
            },
            "checker_corners": simulation.checker_corners.tolist(),
        }
        output.with_suffix(".json").write_text(
            json.dumps(truth, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._status.set(f"已保存仿真图像和真值：{output}")

    def _build_calibrate_tab(self) -> None:
        controls = ttk.LabelFrame(
            self._calibrate_tab, text="标定参数", padding=12
        )
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=12, pady=12)
        result_frame = ttk.LabelFrame(
            self._calibrate_tab, text="标定结果", padding=8
        )
        result_frame.pack(
            side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12), pady=12
        )

        self._calibration_path = tk.StringVar()
        self._calibration_mode = tk.StringVar(value="projective")
        self._calibration_weight = tk.StringVar(value="huber")
        self._error_threshold = tk.StringVar(value="1.0")
        self._field(controls, 0, "坐标对 JSON", self._calibration_path, 26)
        ttk.Button(
            controls, text="选择文件", command=self._select_calibration_file
        ).grid(row=1, column=0, columnspan=2, sticky=tk.EW, pady=(0, 12))
        ttk.Label(controls, text="变换模型").grid(
            row=2, column=0, sticky=tk.W, pady=4
        )
        ttk.Combobox(
            controls,
            textvariable=self._calibration_mode,
            values=("projective", "affine", "similarity"),
            state="readonly",
            width=16,
        ).grid(row=2, column=1, padx=(8, 0), pady=4)
        ttk.Label(controls, text="权重函数").grid(
            row=3, column=0, sticky=tk.W, pady=4
        )
        ttk.Combobox(
            controls,
            textvariable=self._calibration_weight,
            values=("least_squares", "huber", "tukey"),
            state="readonly",
            width=16,
        ).grid(row=3, column=1, padx=(8, 0), pady=4)
        self._field(controls, 4, "异常阈值 (px)", self._error_threshold)
        ttk.Button(
            controls, text="开始标定", command=self._run_calibration
        ).grid(row=5, column=0, columnspan=2, sticky=tk.EW, pady=(12, 4))
        controls.columnconfigure(1, weight=1)

        self._calibration_result = tk.Text(
            result_frame,
            wrap=tk.WORD,
            font=("Consolas", 11),
            relief=tk.FLAT,
            padx=12,
            pady=12,
        )
        self._calibration_result.pack(fill=tk.BOTH, expand=True)
        self._calibration_result.insert(
            tk.END, "选择坐标对 JSON 文件并开始标定。\n"
        )
        self._calibration_result.configure(state=tk.DISABLED)

    def _select_calibration_file(self) -> None:
        filename = filedialog.askopenfilename(
            parent=self,
            title="选择坐标对 JSON",
            filetypes=(("JSON 文件", "*.json"), ("所有文件", "*.*")),
        )
        if filename:
            self._calibration_path.set(filename)

    def _run_calibration(self) -> None:
        filename = self._calibration_path.get().strip()
        if not filename:
            messagebox.showwarning("缺少数据", "请选择坐标对 JSON 文件。", parent=self)
            return
        try:
            content = json.loads(Path(filename).read_text(encoding="utf-8"))
            pixels = np.asarray([item["pixel"] for item in content], dtype=np.float64)
            physical = np.asarray(
                [item["physical"] for item in content], dtype=np.float64
            )
            result = fit_calibration(
                pixels,
                physical,
                mode=self._calibration_mode.get(),
                weight=self._calibration_weight.get(),
                error_threshold_px=float(self._error_threshold.get()),
            )
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            messagebox.showerror("标定失败", str(exc), parent=self)
            return
        self._show_calibration_result(result, len(pixels))

    def _show_calibration_result(
        self, result: CalibrationResult, point_count: int
    ) -> None:
        matrix = np.array2string(
            result.matrix,
            precision=9,
            suppress_small=True,
            separator=", ",
        )
        status = "正常" if result.status == "normal" else "异常"
        text = (
            f"状态：{status}\n"
            f"点数：{point_count}\n"
            f"模型：{result.mode}\n"
            f"权重：{result.weight}\n"
            f"迭代次数：{result.iterations}\n"
            f"有效点数：{int(np.count_nonzero(result.inlier_mask))}\n\n"
            f"像素平均误差：{result.mean_pixel_error:.6f} px\n"
            f"像素最大误差：{result.max_pixel_error:.6f} px\n"
            f"切向像素平均误差："
            f"{result.mean_tangential_pixel_error:.6f} px\n\n"
            f"图像坐标到物理坐标矩阵 H：\n{matrix}\n"
        )
        self._calibration_result.configure(state=tk.NORMAL)
        self._calibration_result.delete("1.0", tk.END)
        self._calibration_result.insert(tk.END, text)
        self._calibration_result.configure(state=tk.DISABLED)
        self._status.set(f"标定完成：状态{status}，平均误差 "
                         f"{result.mean_pixel_error:.4f} px")

    def _build_mapping_tab(self) -> None:
        controls = ttk.LabelFrame(self._mapping_tab, text="同一平面标定板", padding=12)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=12, pady=12)
        self._camera_mapping = None
        self._mapping_paths = {
            name: tk.StringVar() for name in
            ("image_a", "image_b", "metadata", "camera_a", "camera_b")
        }
        labels = (
            ("image_a", "相机 A 图像"),
            ("image_b", "相机 B 图像"),
            ("metadata", "标定板元数据 JSON"),
            ("camera_a", "相机 A 参数 JSON (可选)"),
            ("camera_b", "相机 B 参数 JSON (可选)"),
        )
        for index, (name, label) in enumerate(labels):
            self._field(controls, index * 2, label, self._mapping_paths[name], 28)
            ttk.Button(
                controls, text="选择文件",
                command=lambda key=name: self._select_mapping_file(key),
            ).grid(row=index * 2 + 1, column=0, columnspan=2, sticky=tk.EW)
        self._mapping_button = ttk.Button(
            controls, text="计算 A → B 映射", command=self._run_camera_mapping
        )
        self._mapping_button.grid(row=10, column=0, columnspan=2, sticky=tk.EW, pady=12)
        self._save_mapping_button = ttk.Button(
            controls, text="保存映射 JSON", command=self._save_camera_mapping,
            state=tk.DISABLED,
        )
        self._save_mapping_button.grid(
            row=11, column=0, columnspan=2, sticky=tk.EW, pady=4
        )
        controls.columnconfigure(1, weight=1)
        self._mapping_result = tk.Text(
            self._mapping_tab, wrap=tk.WORD, font=("Consolas", 11),
            padx=12, pady=12,
        )
        self._mapping_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=12, pady=12)
        self._mapping_result.insert(
            tk.END,
            "选择两张同一块标定板的图像及生成时保存的元数据。\n"
            "相机可以拍摄不同区域；各图至少要解出四个非共线靶标。\n"
            "存在镜头畸变时，请同时提供两台相机的 CameraModel 参数 JSON。\n",
        )
        self._mapping_result.configure(state=tk.DISABLED)

    def _select_mapping_file(self, name: str) -> None:
        filename = filedialog.askopenfilename(parent=self, title="选择文件")
        if filename:
            self._mapping_paths[name].set(filename)

    def _run_camera_mapping(self) -> None:
        paths = {key: value.get().strip() for key, value in self._mapping_paths.items()}
        if not all(paths[key] for key in ("image_a", "image_b", "metadata")):
            messagebox.showerror(
                "缺少数据", "请选择两张图像和同一标定板的生成元数据 JSON。", parent=self,
            )
            return
        if bool(paths["camera_a"]) != bool(paths["camera_b"]):
            messagebox.showerror(
                "参数错误", "两台相机参数需要同时提供，或同时留空。", parent=self,
            )
            return
        self._mapping_button.configure(state=tk.DISABLED)
        self._save_mapping_button.configure(state=tk.DISABLED)
        self._camera_mapping = None
        self._status.set("正在解码两幅图像并拟合相机映射…")

        def work() -> None:
            try:
                config = load_metadata(Path(paths["metadata"]))
                images = [
                    cv2.imread(paths[key], cv2.IMREAD_GRAYSCALE)
                    for key in ("image_a", "image_b")
                ]
                if any(image is None for image in images):
                    raise ValueError("无法读取相机图像")
                cameras = [None, None]
                if paths["camera_a"]:
                    cameras = [
                        CameraModel(**json.loads(Path(paths[key]).read_text(encoding="utf-8")))
                        for key in ("camera_a", "camera_b")
                    ]
                result = calibrate_camera_images(
                    images[0], images[1], config, cameras[0], cameras[1]
                )
            except (OSError, ValueError, TypeError, KeyError, cv2.error) as exc:
                self.after(0, lambda error=exc: self._finish_camera_mapping(None, error))
                return
            self.after(0, lambda: self._finish_camera_mapping(result, None))

        threading.Thread(target=work, daemon=True).start()

    def _finish_camera_mapping(self, result, error) -> None:
        self._mapping_button.configure(state=tk.NORMAL)
        if error is not None:
            messagebox.showerror("映射标定失败", str(error), parent=self)
            self._status.set("映射标定失败")
            return
        self._camera_mapping = result
        self._save_mapping_button.configure(state=tk.NORMAL)
        self._mapping_result.configure(state=tk.NORMAL)
        self._mapping_result.delete("1.0", tk.END)
        self._mapping_result.insert(tk.END, json.dumps(result.to_dict(), indent=2))
        self._mapping_result.configure(state=tk.DISABLED)
        self._status.set(
            f"映射完成：A {result.inliers_a} 点，B {result.inliers_b} 点"
        )

    def _save_camera_mapping(self) -> None:
        if self._camera_mapping is None:
            return
        filename = filedialog.asksaveasfilename(
            parent=self, title="保存相机映射",
            defaultextension=".json", filetypes=(("JSON 文件", "*.json"),),
        )
        if not filename:
            return
        try:
            Path(filename).write_text(
                json.dumps(self._camera_mapping.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc), parent=self)
            return
        self._status.set(f"已保存相机映射：{filename}")


def main() -> None:
    app = CalibboardApp()
    app.mainloop()


if __name__ == "__main__":
    main()
