"""Exercise the five-page GUI with delivery_demo.py outputs, then close it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from calibboard.gui import CalibboardApp


def run(directory: Path) -> dict:
    directory = directory.resolve()
    for name in ("camera_a.png", "camera_b.png", "board.json", "mapping.json"):
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    app = CalibboardApp()
    report = {"passed": False, "tabs": len(app._tabs.tabs()), "steps": []}
    calibration = []
    show_calibration = app._show_calibration_result

    def record_calibration(result, count):
        calibration.append(result)
        show_calibration(result, count)

    app._show_calibration_result = record_calibration

    def fail(exception_type, exception, traceback):
        report["error"] = f"{exception_type.__name__}: {exception}"
        app.destroy()

    app.report_callback_exception = fail

    def dialog_error(*args, **kwargs):
        raise RuntimeError(str(args))

    def save_with(action, name):
        with patch("calibboard.gui.filedialog.asksaveasfilename",
                   return_value=str(directory / name)):
            action()
        assert (directory / name).is_file()

    def generate_and_decode():
        assert app.winfo_viewable()
        for name, value in (("_rows", "8"), ("_cols", "16"), ("_spacing", "5"),
                            ("_cell_pixels", "120"), ("_margin_pixels", "120"),
                            ("_marker_style", "ring_target")):
            getattr(app, name).set(value)
        app._generate_preview()
        assert len(app._board_config.marker_positions) == 128
        save_with(app._save_generated_board, "gui_board.png")
        assert (directory / "gui_board.json").is_file()
        report["steps"].append("generate")
        app._tabs.select(app._decode_tab)
        with patch("calibboard.gui.filedialog.askopenfilename",
                   return_value=str(directory / "camera_a.png")):
            app._select_decode_image()
        app._decode_rows.set("8")
        app._decode_cols.set("16")
        app._decode_ring_spacing.set("5")
        app._start_decode()
        app.after(50, finish_decode)

    def finish_decode():
        if str(app._decode_button["state"]) == "disabled":
            app.after(50, finish_decode)
            return
        assert len(app._coordinate_pairs) >= 20
        report["decoded_points"] = len(app._coordinate_pairs)
        save_with(app._export_coordinate_pairs, "gui_points.json")
        report["steps"].append("decode")
        app._tabs.select(app._calibrate_tab)
        app._calibration_path.set(str(directory / "gui_points.json"))
        app._run_calibration()
        assert calibration and calibration[0].max_pixel_error < 0.5
        report["calibration_max_error_px"] = calibration[0].max_pixel_error
        report["steps"].append("calibrate")
        app._tabs.select(app._mapping_tab)
        for key, name in (("image_a", "camera_a.png"), ("image_b", "camera_b.png"),
                          ("metadata", "board.json")):
            app._mapping_paths[key].set(str(directory / name))
        app._run_camera_mapping()
        app.after(50, finish_mapping)

    def finish_mapping():
        if str(app._mapping_button["state"]) == "disabled":
            app.after(50, finish_mapping)
            return
        mapping = app._camera_mapping
        assert mapping is not None
        assert min(mapping.inliers_a, mapping.inliers_b) >= 20
        expected = json.loads((directory / "mapping.json").read_text(encoding="utf-8"))
        assert np.allclose(mapping.a_to_b, expected["a_to_b"])
        save_with(app._save_camera_mapping, "gui_mapping.json")
        report["inliers_a"] = mapping.inliers_a
        report["inliers_b"] = mapping.inliers_b
        report["steps"].append("map-cameras")
        report["passed"] = True
        app.after(100, app.destroy)

    def timed_out():
        raise TimeoutError("GUI workflow exceeded 30 seconds")

    with patch("calibboard.gui.messagebox.showerror", side_effect=dialog_error), \
         patch("calibboard.gui.messagebox.showwarning", side_effect=dialog_error):
        app.after(200, generate_and_decode)
        app.after(30000, timed_out)
        app.mainloop()
    (directory / "gui_workflow_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("example_output"))
    report = run(parser.parse_args().input_dir)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
