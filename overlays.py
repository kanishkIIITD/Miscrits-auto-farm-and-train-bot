"""Interactive fullscreen Tk overlays for picking click points, regions, and templates."""

from __future__ import annotations

import tkinter as tk
from typing import Callable, Optional, Tuple

from PIL import Image, ImageTk
import numpy as np

from win_utils import WindowInfo, capture_region, get_primary_screen_size


class _ScreenshotOverlay(tk.Toplevel):
    """Base overlay displaying a dimmed screenshot of the virtual/primary screen."""

    def __init__(self, master: tk.Misc, prompt_text: str) -> None:
        super().__init__(master)
        self.sw, self.sh = get_primary_screen_size()
        self.raw_bgr: np.ndarray = capture_region((0, 0, self.sw, self.sh))
        self.rgb_img = Image.fromarray(self.raw_bgr[:, :, ::-1])

        self.overrideredirect(True)
        self.geometry(f"{self.sw}x{self.sh}+0+0")
        self.attributes("-topmost", True)
        self.configure(cursor="crosshair", bg="black")

        # Slight dim for contrast while keeping game UI clearly visible
        dim_factor = 0.72
        arr = (np.array(self.rgb_img, dtype=np.float32) * dim_factor).astype(np.uint8)
        self.tk_bg = ImageTk.PhotoImage(Image.fromarray(arr))

        self.canvas = tk.Canvas(
            self,
            width=self.sw,
            height=self.sh,
            highlightthickness=0,
            bd=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_bg)

        # Prompt banner at top center
        self.canvas.create_rectangle(
            self.sw // 2 - 310, 14, self.sw // 2 + 310, 56,
            fill="#141923", outline="#4fd1c5", width=2,
        )
        self.canvas.create_text(
            self.sw // 2, 35,
            text=f"{prompt_text}   (ESC to cancel)",
            fill="#e6fffa",
            font=("Segoe UI", 11, "bold"),
        )

        self.bind("<Escape>", lambda _e: self._cancel())
        self.grab_set()
        self.focus_force()

    def _cancel(self) -> None:
        self.grab_release()
        self.destroy()


class PointPickerOverlay(_ScreenshotOverlay):
    """Lets the user click one point; returns window-relative [x, y]."""

    def __init__(
        self,
        master: tk.Misc,
        prompt_text: str,
        window: Optional[WindowInfo],
        on_pick: Callable[[int, int], None],
    ) -> None:
        super().__init__(master, prompt_text)
        self._window = window
        self._on_pick = on_pick
        self.canvas.bind("<Button-1>", self._on_click)

    def _on_click(self, event: tk.Event) -> None:
        ox = self._window.left if self._window else 0
        oy = self._window.top if self._window else 0
        rx = int(event.x - ox)
        ry = int(event.y - oy)
        self.grab_release()
        self.destroy()
        self._on_pick(rx, ry)


class RegionPickerOverlay(_ScreenshotOverlay):
    """Lets the user drag a rectangle; returns (window-relative [x, y, w, h], cropped_bgr)."""

    def __init__(
        self,
        master: tk.Misc,
        prompt_text: str,
        window: Optional[WindowInfo],
        on_pick: Callable[[Tuple[int, int, int, int], np.ndarray], None],
    ) -> None:
        super().__init__(master, prompt_text)
        self._window = window
        self._on_pick = on_pick
        self._start_x = 0
        self._start_y = 0
        self._rect_id: Optional[int] = None

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    def _on_press(self, event: tk.Event) -> None:
        self._start_x = int(event.x)
        self._start_y = int(event.y)
        if self._rect_id is not None:
            self.canvas.delete(self._rect_id)
        self._rect_id = self.canvas.create_rectangle(
            self._start_x, self._start_y, self._start_x, self._start_y,
            outline="#4fd1c5", width=2, dash=(4, 2),
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self._rect_id is not None:
            self.canvas.coords(self._rect_id, self._start_x, self._start_y, int(event.x), int(event.y))

    def _on_release(self, event: tk.Event) -> None:
        x1, y1 = min(self._start_x, int(event.x)), min(self._start_y, int(event.y))
        x2, y2 = max(self._start_x, int(event.x)), max(self._start_y, int(event.y))
        w, h = x2 - x1, y2 - y1
        if w < 6 or h < 6:
            return
        crop = self.raw_bgr[y1:y2, x1:x2].copy()
        ox = self._window.left if self._window else 0
        oy = self._window.top if self._window else 0
        rel_reg = (int(x1 - ox), int(y1 - oy), int(w), int(h))
        self.grab_release()
        self.destroy()
        self._on_pick(rel_reg, crop)
