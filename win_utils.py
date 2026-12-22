"""Windows window utilities, DPI awareness, screen capture, and hotkey polling."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageGrab

try:
    import win32api
    import win32con
    import win32gui
    import win32ui
    HAS_WIN32 = True
except ImportError:
    HAS_WIN32 = False

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


# Virtual key codes for global hotkeys (checked via GetAsyncKeyState)
VK_F6 = 0x75
VK_F7 = 0x76
VK_F8 = 0x77


def enable_dpi_awareness() -> None:
    """Ensure consistent physical pixel coordinates across win32gui, PIL, Tk, and PyAutoGUI."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware v2
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)


def list_windows(filter_text: str = "") -> List[WindowInfo]:
    """List visible top-level windows with non-empty titles."""
    if not HAS_WIN32:
        return []
    results: List[WindowInfo] = []
    ft = filter_text.strip().lower()

    def _callback(hwnd: int, _extra: object) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd).strip()
        if not title:
            return True
        if ft and ft not in title.lower():
            return True
        info = get_window_client_info(hwnd)
        if info and info.width > 100 and info.height > 100:
            results.append(info)
        return True

    win32gui.EnumWindows(_callback, None)
    results.sort(key=lambda w: w.title.lower())
    return results


def get_window_client_info(hwnd: int) -> Optional[WindowInfo]:
    """Return the client-area rectangle of a window in physical screen coordinates."""
    if not HAS_WIN32 or not win32gui.IsWindow(hwnd):
        return None
    try:
        if win32gui.IsIconic(hwnd):
            return None
        title = win32gui.GetWindowText(hwnd).strip()
        c_left, c_top, c_right, c_bottom = win32gui.GetClientRect(hwnd)
        sx, sy = win32gui.ClientToScreen(hwnd, (c_left, c_top))
        ex, ey = win32gui.ClientToScreen(hwnd, (c_right, c_bottom))
        width = ex - sx
        height = ey - sy
        if width <= 0 or height <= 0:
            return None
        return WindowInfo(hwnd=hwnd, title=title, left=sx, top=sy, width=width, height=height)
    except Exception:
        return None


def find_window_by_title(title_substring: str) -> Optional[WindowInfo]:
    """Find the first visible window whose title contains the given substring."""
    if not title_substring:
        return None
    matches = list_windows(title_substring)
    if not matches:
        return None
    # Prefer exact match (case-insensitive)
    low = title_substring.strip().lower()
    for m in matches:
        if m.title.lower() == low:
            return m
    return matches[0]


def focus_window(hwnd: int) -> bool:
    """Bring the target window to the foreground (best effort)."""
    if not HAS_WIN32 or not win32gui.IsWindow(hwnd):
        return False
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        win32gui.SetForegroundWindow(hwnd)
        return True
    except Exception:
        try:
            # Windows sometimes restricts SetForegroundWindow; briefly tap Alt? No—just return False cleanly.
            return False
        except Exception:
            return False


def get_primary_screen_size() -> Tuple[int, int]:
    user32 = ctypes.windll.user32
    return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


def capture_region(bbox: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
    """Capture a screen bounding box (left, top, right, bottom) as a BGR numpy array."""
    img: Image.Image = ImageGrab.grab(bbox=bbox, all_screens=True)
    rgb = np.array(img)
    # PIL returns RGB; OpenCV expects BGR
    return rgb[:, :, ::-1].copy()


def capture_window_background(win: WindowInfo) -> Optional[np.ndarray]:
    """Capture a window's client area even when occluded by other windows (must NOT be minimized).

    Uses Win32 PrintWindow with PW_CLIENTONLY | PW_RENDERFULLCONTENT (flag 3), falling back
    to PW_RENDERFULLCONTENT (flag 2) cropped to the client rectangle.
    """
    if not HAS_WIN32 or not win32gui.IsWindow(win.hwnd):
        return None
    if win32gui.IsIconic(win.hwnd):
        return None

    cw, ch = int(win.width), int(win.height)
    if cw <= 0 or ch <= 0:
        return None

    PW_RENDERFULLCONTENT = 0x00000002
    PW_CLIENTONLY = 0x00000001

    def _grab_with_flag(flag: int, bw: int, bh: int) -> Optional[np.ndarray]:
        hdc_win = None
        src_dc = None
        mem_dc = None
        bmp = None
        try:
            hdc_win = win32gui.GetWindowDC(win.hwnd)
            src_dc = win32ui.CreateDCFromHandle(hdc_win)
            mem_dc = src_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(src_dc, bw, bh)
            mem_dc.SelectObject(bmp)
            ok = ctypes.windll.user32.PrintWindow(win.hwnd, mem_dc.GetSafeHdc(), flag)
            if not ok:
                return None
            info = bmp.GetInfo()
            bits = bmp.GetBitmapBits(True)
            bgra = np.frombuffer(bits, dtype=np.uint8).reshape((info["bmHeight"], info["bmWidth"], 4))
            return bgra[:, :, :3].copy()
        except Exception:
            return None
        finally:
            try:
                if bmp is not None:
                    win32gui.DeleteObject(bmp.GetHandle())
                if mem_dc is not None:
                    mem_dc.DeleteDC()
                if src_dc is not None:
                    src_dc.DeleteDC()
                if hdc_win is not None:
                    win32gui.ReleaseDC(win.hwnd, hdc_win)
            except Exception:
                pass

    # Prefer client-only capture (no title bar/borders to crop)
    img = _grab_with_flag(PW_CLIENTONLY | PW_RENDERFULLCONTENT, cw, ch)
    if img is not None and float(np.std(img)) > 1.0:
        return img

    # Fallback: full window capture cropped to client origin offset
    try:
        wl, wt, wr, wb = win32gui.GetWindowRect(win.hwnd)
        ww, wh = wr - wl, wb - wt
        full = _grab_with_flag(PW_RENDERFULLCONTENT, ww, wh)
        if full is not None and float(np.std(full)) > 1.0:
            ox = max(0, win.left - wl)
            oy = max(0, win.top - wt)
            cropped = full[oy : oy + ch, ox : ox + cw].copy()
            if cropped.shape[0] == ch and cropped.shape[1] == cw:
                return cropped
    except Exception:
        pass
    return None


def capture_window(win: Optional[WindowInfo], background: bool = False) -> Tuple[Optional[np.ndarray], Tuple[int, int]]:
    """Capture the given window client area, or the full primary screen if win is None.

    When background=True and win is provided, uses PrintWindow so covered windows capture
    cleanly without pulling them to the front (returns None if minimized or unsupported).
    Returns (bgr_image_or_None, (origin_x, origin_y)).
    """
    if win is None:
        w, h = get_primary_screen_size()
        return capture_region((0, 0, w, h)), (0, 0)
    if background:
        bg_img = capture_window_background(win)
        return bg_img, (win.left, win.top)
    return capture_region(win.bbox), (win.left, win.top)


def click_window_background(
    hwnd: int,
    x: int,
    y: int,
    hover_delay: float = 0.12,
    hold_delay: float = 0.10,
) -> bool:
    """Send mouse move + left click directly to a window without moving the OS cursor or focusing it.

    Coordinates (x, y) are client-area relative. Works with message-driven engines (such as many
    Godot/Win32/Electron apps); games that only poll hardware GetCursorPos ignore PostMessage.
    """
    if not HAS_WIN32 or not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
        return False
    import time
    try:
        lparam = win32api.MAKELONG(int(x), int(y))
        win32gui.PostMessage(hwnd, win32con.WM_MOUSEMOVE, 0, lparam)
        if hover_delay > 0:
            time.sleep(hover_delay)
        win32gui.PostMessage(hwnd, win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, lparam)
        if hold_delay > 0:
            time.sleep(hold_delay)
        win32gui.PostMessage(hwnd, win32con.WM_LBUTTONUP, 0, lparam)
        return True
    except Exception:
        return False


def is_key_down(vk_code: int) -> bool:
    """Return True if the specified Windows virtual key is currently pressed."""
    try:
        state = ctypes.windll.user32.GetAsyncKeyState(vk_code)
        return bool(state & 0x8000)
    except Exception:
        return False


def play_alert(kind: str = "info") -> None:
    """Play a gentle Windows notification chime."""
    if not HAS_WINSOUND:
        return
    try:
        if kind == "target":
            winsound.Beep(880, 140)
            winsound.Beep(1175, 220)
        elif kind == "caught":
            winsound.Beep(784, 120)
            winsound.Beep(988, 120)
            winsound.Beep(1319, 260)
        elif kind == "warn":
            winsound.Beep(440, 260)
            winsound.Beep(370, 320)
        else:
            winsound.Beep(660, 120)
    except Exception:
        pass
