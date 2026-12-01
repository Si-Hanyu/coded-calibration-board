import pytest

from calibboard.gui import parse_marker_positions


def test_parse_marker_positions():
    assert parse_marker_positions("2:2, 2:6,6:2") == ((2, 2), (2, 6), (6, 2))
    assert parse_marker_positions("  ") == ()


def test_parse_marker_positions_rejects_invalid_value():
    with pytest.raises(ValueError):
        parse_marker_positions("2,3")


def test_gui_opens_and_closes(monkeypatch):
    import tkinter as tk

    from calibboard import gui

    try:
        app = gui.CalibboardApp()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    seen = []

    def close():
        seen.append((app.winfo_viewable(), len(app._tabs.tabs())))
        app.destroy()

    monkeypatch.setattr(gui, "CalibboardApp", lambda: app)
    app.after(200, close)
    gui.main()
    assert seen == [(1, 5)]
