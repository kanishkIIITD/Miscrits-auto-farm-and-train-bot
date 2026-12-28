"""Main threaded state machine for the Miscrits visual hunt-and-catch bot."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import pyautogui

from config import CAPTURES_DIR, BotConfig, Point, ensure_dirs
from vision import ScreenAnalysis, analyze_screen, decide_capture_action, find_continue_button_ocr
from win_utils import (
    WindowInfo,
    capture_window,
    click_window_background,
    find_window_by_title,
    focus_window,
    play_alert,
)

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot.log")

# Keep PyAutoGUI corner failsafe active for immediate manual override
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05


@dataclass
class BotStats:
    searches: int = 0
    encounters: int = 0
    targets_found: int = 0
    caught: int = 0
    fled: int = 0
    defeated: int = 0
    trained: int = 0
    popups_dismissed: int = 0
    errors: int = 0
    started_at: float = 0.0

    @property
    def uptime_seconds(self) -> float:
        if self.started_at <= 0:
            return 0.0
        return max(0.0, time.time() - self.started_at)


LogCallback = Callable[[str, str], None]      # (level, message)
StateCallback = Callable[[str], None]         # state label
StatsCallback = Callable[[BotStats], None]


class MiscritsBot:
    """Visual screen-capture + OCR/template-matching automation loop."""

    def __init__(
        self,
        cfg: BotConfig,
        on_log: Optional[LogCallback] = None,
        on_state: Optional[StateCallback] = None,
        on_stats: Optional[StatsCallback] = None,
        dry_run: bool = False,
    ) -> None:
        self.cfg = cfg
        self.on_log = on_log or (lambda lvl, msg: None)
        self.on_state = on_state or (lambda st: None)
        self.on_stats = on_stats or (lambda stats: None)
        self.dry_run = dry_run

        self.stats = BotStats()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()  # set => paused
        self._thread: Optional[threading.Thread] = None
        self._state = "IDLE"
        self._spot_last_used: List[float] = []
        self._next_spot_idx = 0
        self._battles_since_train = 0
        self._pending_train_reason = ""
        self._pending_train_slots: Optional[List[int]] = None
        self._need_battle_before_train = False
        self._overworld_blocked_ticks = 0
        self._overworld_blocked_alerted = False
        self._window: Optional[WindowInfo] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def _set_state(self, state: str) -> None:
        self._state = state
        self.on_state(state)

    def _log(self, message: str, level: str = "INFO") -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open(LOG_PATH, "a", encoding="utf-8") as fh:
                fh.write(f"[{ts}] [{level}] {message}\n")
        except Exception:
            pass
        self.on_log(level, message)

    def _emit_stats(self) -> None:
        self.on_stats(self.stats)

    def start(self, cfg: Optional[BotConfig] = None) -> bool:
        if self.is_running:
            return False
        if cfg is not None:
            self.cfg = cfg
        issues = self.cfg.validate_for_run()
        if issues:
            for iss in issues:
                self._log(f"Config issue: {iss}", "WARN")
            return False

        ensure_dirs()
        self._stop_event.clear()
        self._pause_event.clear()
        self.stats = BotStats(started_at=time.time())
        num_spots = len(self.cfg.search_spots) if self.cfg.search_spots else 1
        self._spot_last_used = [0.0] * num_spots
        self._next_spot_idx = 0
        self._battles_since_train = 0
        self._pending_train_reason = ""
        self._pending_train_slots = None
        self._need_battle_before_train = False
        self._overworld_blocked_ticks = 0
        self._overworld_blocked_alerted = False
        self._emit_stats()

        self._thread = threading.Thread(target=self._run_loop, name="MiscritsBot", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        self._set_state("STOPPING")

    def toggle_pause(self) -> bool:
        if not self.is_running:
            return False
        if self._pause_event.is_set():
            self._pause_event.clear()
            self._log("Resumed.", "INFO")
            self._set_state("RUNNING")
            return False
        self._pause_event.set()
        self._log("Paused.", "WARN")
        self._set_state("PAUSED")
        return True

    def pause(self, reason: str = "") -> None:
        if not self.is_running:
            return
        self._pause_event.set()
        if reason:
            self._log(f"Paused: {reason}", "WARN")
        self._set_state("PAUSED")

    def _sleep(self, seconds: float) -> bool:
        """Interruptible sleep. Returns False if stopped."""
        deadline = time.time() + max(0.0, seconds)
        while time.time() < deadline:
            if self._stop_event.is_set():
                return False
            while self._pause_event.is_set():
                if self._stop_event.is_set():
                    return False
                time.sleep(0.08)
            remaining = deadline - time.time()
            time.sleep(min(0.08, max(0.01, remaining)))
        return not self._stop_event.is_set()

    def _wait_if_paused(self) -> bool:
        while self._pause_event.is_set():
            if self._stop_event.is_set():
                return False
            time.sleep(0.08)
        return not self._stop_event.is_set()

    def _refresh_window(self) -> Optional[WindowInfo]:
        if not self.cfg.window_title.strip():
            self._window = None
            return None
        win = find_window_by_title(self.cfg.window_title)
        self._window = win
        return win

    def _grab(self) -> Tuple[Optional[np.ndarray], Tuple[int, int]]:
        win = self._refresh_window()
        if self.cfg.window_title.strip() and win is None:
            self._log(
                f"Window matching '{self.cfg.window_title}' not found (or minimized — keep it open behind other windows).",
                "WARN",
            )
            return None, (0, 0)
        try:
            img, origin = capture_window(win, background=self.cfg.background_mode)
            if img is None:
                self._log(
                    "Background capture returned empty (is Miscrits minimized?). Leave it un-minimized behind other windows.",
                    "WARN",
                )
            return img, origin
        except Exception as exc:
            self._log(f"Screen capture failed: {exc}", "ERROR")
            self.stats.errors += 1
            self._emit_stats()
            return None, (0, 0)

    def _click_rel(
        self,
        x: int,
        y: int,
        origin: Tuple[int, int],
        label: str,
        hover_delay: float = 0.06,
        hold_delay: float = 0.08,
    ) -> None:
        sx = int(origin[0] + x)
        sy = int(origin[1] + y)
        # Re-check stop/pause right before emitting input so F7 halts instantaneously (never fires an extra attack!).
        if self._stop_event.is_set() or not self._wait_if_paused():
            return
        if self.dry_run:
            mode = "BG" if self.cfg.background_mode else "FG"
            self._log(f"[DRY-RUN:{mode}] Click {label} rel=({x}, {y}) screen=({sx}, {sy}) win={origin}", "INFO")
            return
        if self.cfg.background_mode and self._window is not None:
            ok = click_window_background(
                self._window.hwnd,
                x,
                y,
                hover_delay=hover_delay,
                hold_delay=hold_delay,
            )
            self._log(
                f"[BG] Click {label} rel=({x}, {y}) hwnd={self._window.hwnd} ok={ok}",
                "INFO" if ok else "WARN",
            )
            return
        self._log(f"Click {label} rel=({x}, {y}) screen=({sx}, {sy}) win={origin}", "INFO")
        # Move first so game hover handlers register the target object before clicking.
        pyautogui.moveTo(sx, sy, duration=0.12 if hover_delay >= 0.12 else 0.05)
        if hover_delay > 0:
            time.sleep(hover_delay)
        pyautogui.mouseDown(sx, sy, button="left")
        if hold_delay > 0:
            time.sleep(hold_delay)
        pyautogui.mouseUp(sx, sy, button="left")

    def _resolve_ui_point(
        self,
        analysis: ScreenAnalysis,
        template_key: str,
        fallback_point: Optional[Point],
    ) -> Optional[Tuple[int, int]]:
        match = analysis.template_scores.get(template_key)
        if match and match.found:
            return (match.x, match.y)
        if fallback_point and len(fallback_point) == 2:
            return (int(fallback_point[0]), int(fallback_point[1]))
        return None

    def _save_snapshot(self, img: np.ndarray, prefix: str, name: str = "") -> None:
        if not self.cfg.save_capture_screenshots:
            return
        ensure_dirs()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name).strip("_")
        fname = f"{ts}_{prefix}_{safe_name}.png" if safe_name else f"{ts}_{prefix}.png"
        path = os.path.join(CAPTURES_DIR, fname)
        try:
            cv2.imwrite(path, img)
            self._log(f"Saved screenshot: captures/{fname}", "INFO")
        except Exception:
            pass

    def _dismiss_popups(self, img: np.ndarray, origin: Tuple[int, int], analysis: ScreenAnalysis) -> bool:
        """Click Keep / Continue / OK popups if detected. Returns True if a popup was dismissed."""
        if analysis.has_keep_popup:
            pt = self._resolve_ui_point(analysis, "keep", self.cfg.keep_btn)
            if pt:
                self._log("Detected 'Captured!' Keep popup. Clicking Keep.", "SUCCESS")
                self._click_rel(pt[0], pt[1], origin, "Keep")
                self.stats.popups_dismissed += 1
                self._emit_stats()
                self._sleep(self.cfg.popup_delay)
                return True
        if analysis.has_continue_popup:
            # Wait briefly for the XP bar animation to finish so a newly trainable Miscrit's
            # "Ready to train" text appears BEFORE we click Continue (avoids waiting a whole extra battle!).
            if (
                self.cfg.auto_train_enabled
                and self.cfg.train_trigger_mode in ("post_battle", "any")
                and self.cfg.has_template(self.cfg.template_post_battle_ready)
                and not analysis.post_battle_ready_slots
            ):
                self._log("Waiting for post-battle XP animation to finish before checking Ready-to-Train...", "INFO")
                wait_deadline = time.time() + 2.4
                while time.time() < wait_deadline:
                    if not self._sleep(0.25):
                        return True
                    p_img, p_origin = self._grab()
                    if p_img is None:
                        continue
                    p_analysis = analyze_screen(p_img, self.cfg)
                    if not p_analysis.has_continue_popup:
                        # Popup was already closed (e.g. manually)
                        return True
                    img, origin, analysis = p_img, p_origin, p_analysis
                    if p_analysis.post_battle_ready_slots:
                        # Brief extra settle in case another trainee slot finishes animating right after
                        if self._sleep(0.35):
                            p_img2, p_origin2 = self._grab()
                            if p_img2 is not None:
                                p_analysis2 = analyze_screen(p_img2, self.cfg)
                                if p_analysis2.has_continue_popup and len(p_analysis2.post_battle_ready_slots) >= len(p_analysis.post_battle_ready_slots):
                                    img, origin, analysis = p_img2, p_origin2, p_analysis2
                        break

            # Capture post-battle level-up indicator BEFORE dismissing Continue!
            if (
                self.cfg.auto_train_enabled
                and self.cfg.train_trigger_mode in ("post_battle", "any")
                and analysis.post_battle_ready_slots
            ):
                hits = analysis.post_battle_ready_slots
                if (
                    hits != [-1]
                    and len(self.cfg.post_battle_ready_regions) == len(self.cfg.train_slot_points)
                    and len(self.cfg.train_slot_points) > 0
                ):
                    self._pending_train_slots = list(hits)
                    slot_desc = ", ".join(f"#{i + 1}" for i in hits)
                    self._pending_train_reason = f"post-battle ready on slot(s) {slot_desc}"
                else:
                    self._pending_train_slots = None
                    self._pending_train_reason = "post-battle ready badge detected"
                self._need_battle_before_train = False
                self._log(f"Queued Auto-Train: {self._pending_train_reason}.", "SUCCESS")

            pt = self._resolve_ui_point(analysis, "continue", self.cfg.continue_btn)
            if pt:
                self._click_rel(pt[0], pt[1], origin, "Continue")
                self.stats.popups_dismissed += 1
                self._emit_stats()
                self._sleep(self.cfg.popup_delay)
                return True
        if analysis.has_other_popup:
            nm = analysis.template_scores.get("new_miscrit_close")
            if nm and nm.found:
                self._log("Detected New Miscrit / discovery popup. Clicking close.", "INFO")
                self._click_rel(nm.x, nm.y, origin, "New Miscrit Close")
                self.stats.popups_dismissed += 1
                self._emit_stats()
                self._sleep(self.cfg.popup_delay)
                return True
            pt = self._resolve_ui_point(analysis, "popup_ok", self.cfg.dismiss_popup_btn)
            if pt:
                self._click_rel(pt[0], pt[1], origin, "Popup OK")
                self.stats.popups_dismissed += 1
                self._emit_stats()
                self._sleep(self.cfg.popup_delay)
                return True
        return False

    def _pick_next_spot(self) -> Tuple[int, float]:
        """Return (spot_index, wait_seconds_until_ready)."""
        now = time.time()
        n = len(self.cfg.search_spots)
        best_idx = self._next_spot_idx % n
        best_wait = float("inf")
        for offset in range(n):
            idx = (self._next_spot_idx + offset) % n
            elapsed = now - self._spot_last_used[idx]
            wait = max(0.0, self.cfg.search_cooldown - elapsed)
            if wait == 0.0:
                self._next_spot_idx = (idx + 1) % n
                return idx, 0.0
            if wait < best_wait:
                best_wait = wait
                best_idx = idx
        self._next_spot_idx = (best_idx + 1) % n
        return best_idx, best_wait

    def _run_loop(self) -> None:
        self._log("Bot started. Press F7 to pause/resume, F8 to stop.", "INFO")
        self._set_state("RUNNING")

        win = self._refresh_window()
        if win:
            self._log(
                f"Target window: '{win.title}' client=({win.left}, {win.top}) size={win.width}x{win.height} | "
                f"mode={'BACKGROUND (PrintWindow + PostMessage)' if self.cfg.background_mode else 'FOREGROUND'}",
                "INFO",
            )
            if self.cfg.focus_window_on_start and not self.cfg.background_mode and not self.dry_run:
                focused = focus_window(win.hwnd)
                self._log(f"Focus window result: {focused}", "INFO")
                if not self._sleep(0.35):
                    self._finish()
                    return
        elif self.cfg.window_title.strip():
            self._log(f"Target window '{self.cfg.window_title}' not found at start.", "WARN")

        try:
            while not self._stop_event.is_set():
                if not self._wait_if_paused():
                    break

                # Check catch limit
                if self.cfg.stop_after_catches > 0 and self.stats.caught >= self.cfg.stop_after_catches:
                    self._log(
                        f"Reached catch goal ({self.stats.caught}/{self.cfg.stop_after_catches}). Stopping.",
                        "SUCCESS",
                    )
                    if self.cfg.sound_alerts:
                        play_alert("caught")
                    break

                img, origin = self._grab()
                if img is None:
                    if not self._sleep(1.5):
                        break
                    continue

                analysis = analyze_screen(img, self.cfg)

                # 1) Dismiss any lingering Continue / reward / OK popup
                if self._dismiss_popups(img, origin, analysis):
                    continue

                # 2) If already in battle, handle encounter immediately
                if analysis.in_battle:
                    self._handle_battle(img, origin, analysis)
                    continue

                # 3) Optional player HP safety check between battles
                if (
                    self.cfg.heal_below_hp_pct > 0
                    and analysis.player_hp_pct is not None
                    and analysis.player_hp_pct < self.cfg.heal_below_hp_pct
                ):
                    if self.cfg.heal_btn:
                        self._log(
                            f"Player HP low ({analysis.player_hp_pct:.0f}%). Clicking Heal.",
                            "WARN",
                        )
                        self._click_rel(self.cfg.heal_btn[0], self.cfg.heal_btn[1], origin, "Heal")
                        if not self._sleep(self.cfg.popup_delay):
                            break
                        continue
                    else:
                        if self.cfg.sound_alerts:
                            play_alert("warn")
                        self.pause(
                            f"Player HP low ({analysis.player_hp_pct:.0f}%) and no Heal button configured."
                        )
                        continue

                # 3.5) Auto-Train low-level teammates on overworld when ready (Platinum-safe)
                if self._should_run_auto_train(analysis):
                    self._run_auto_train(img, origin, analysis)
                    continue

                # 4) Overworld: locate search target visually (if search_object.png exists) or use search_spots
                use_visual_search = self.cfg.has_template(self.cfg.template_search_object)
                if use_visual_search:
                    elapsed = time.time() - self._spot_last_used[0]
                    wait_s = max(0.0, self.cfg.search_cooldown - elapsed)
                    if wait_s > 0.0:
                        self._set_state(f"COOLDOWN ({wait_s:.1f}s)")
                        if not self._sleep(min(wait_s, 0.5)):
                            break
                        continue
                    so_match = analysis.template_scores.get("search_object")
                    if not so_match or not so_match.found:
                        self._overworld_blocked_ticks += 1
                        score_txt = f"{so_match.score:.2f}" if so_match else "n/a"
                        # After ~2 ticks without search_object.png, check for an unexpected popup
                        # (e.g. "New Miscrit!" / Miscripedia / reward dialog after catching a new species).
                        if self._overworld_blocked_ticks >= 2:
                            ocr_btn = find_continue_button_ocr(img)
                            if ocr_btn and ocr_btn.found:
                                self._log(
                                    f"Overworld blocked — dismissing popup button ({ocr_btn.name}) at ({ocr_btn.x}, {ocr_btn.y}).",
                                    "INFO",
                                )
                                self._click_rel(ocr_btn.x, ocr_btn.y, origin, f"Popup ({ocr_btn.name})")
                                self.stats.popups_dismissed += 1
                                self._emit_stats()
                                self._overworld_blocked_ticks = 0
                                self._overworld_blocked_alerted = False
                                if not self._sleep(self.cfg.popup_delay):
                                    break
                                continue
                        if self._overworld_blocked_ticks >= 8 and not self._overworld_blocked_alerted:
                            self._overworld_blocked_alerted = True
                            self._save_snapshot(img, "overworld_blocked")
                            if self.cfg.sound_alerts:
                                play_alert("warn")
                            self._log(
                                "Overworld still blocked by an unknown dialog (saved captures/*_overworld_blocked.png). "
                                "Capture it as new_miscrit_close.png or close it manually.",
                                "WARN",
                            )
                        else:
                            self._log(
                                f"search_object.png not visible (score={score_txt}); skipping click so character doesn't walk.",
                                "WARN",
                            )
                        if not self._sleep(1.5):
                            break
                        continue
                    self._overworld_blocked_ticks = 0
                    self._overworld_blocked_alerted = False
                    spot_idx = 0
                    spot = [so_match.x, so_match.y]
                    self._log(
                        f"Matched {so_match.name} at ({so_match.x}, {so_match.y}) score={so_match.score:.2f}",
                        "INFO",
                    )
                else:
                    spot_idx, wait_s = self._pick_next_spot()
                    if wait_s > 0.0:
                        self._set_state(f"COOLDOWN ({wait_s:.1f}s)")
                        if not self._sleep(min(wait_s, 0.5)):
                            break
                        continue
                    spot = self.cfg.search_spots[spot_idx]

                self._set_state(f"SEARCHING #{spot_idx + 1}")
                # Use slightly longer hover + hold so overworld "Search for Miscrit" hitboxes register reliably.
                self._click_rel(
                    spot[0],
                    spot[1],
                    origin,
                    f"Search Spot {spot_idx + 1}",
                    hover_delay=0.18,
                    hold_delay=0.12,
                )
                self._spot_last_used[spot_idx] = time.time()
                self.stats.searches += 1
                self._emit_stats()

                # Save a single rolling debug image showing exactly where we clicked
                if not self.dry_run:
                    try:
                        dbg = img.copy()
                        cx, cy = int(spot[0]), int(spot[1])
                        cv2.drawMarker(dbg, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
                        cv2.circle(dbg, (cx, cy), 12, (0, 255, 255), 2)
                        cv2.imwrite(os.path.join(CAPTURES_DIR, "last_search_click.png"), dbg)
                    except Exception:
                        pass

                if not self._sleep(self.cfg.post_click_delay):
                    break

                # Wait for either an encounter or a popup
                self._set_state("WAITING_ENCOUNTER")
                wait_deadline = time.time() + self.cfg.encounter_wait_timeout
                entered_battle = False
                last_scores_str = ""
                while time.time() < wait_deadline:
                    if self._stop_event.is_set() or not self._wait_if_paused():
                        break
                    poll_img, poll_origin = self._grab()
                    if poll_img is None:
                        break
                    poll_analysis = analyze_screen(poll_img, self.cfg)
                    last_scores_str = ", ".join(
                        f"{k}={r.score:.2f}" for k, r in poll_analysis.template_scores.items()
                    )
                    if self._dismiss_popups(poll_img, poll_origin, poll_analysis):
                        break
                    if poll_analysis.in_battle:
                        entered_battle = True
                        self._handle_battle(poll_img, poll_origin, poll_analysis)
                        break
                    if not self._sleep(self.cfg.poll_interval):
                        break

                if not entered_battle and not self._stop_event.is_set():
                    extra = f" | scores: {last_scores_str}" if last_scores_str else ""
                    self._log(
                        f"No encounter on spot #{spot_idx + 1} (search #{self.stats.searches}){extra}",
                        "INFO",
                    )

        except pyautogui.FailSafeException:
            self._log("Emergency stops triggered (mouse moved to top-left corner).", "WARN")
        except Exception as exc:
            self._log(f"Unexpected bot error: {exc}", "ERROR")
            self.stats.errors += 1
            self._emit_stats()
            if self.cfg.sound_alerts:
                play_alert("warn")
        finally:
            self._finish()

    def _finish(self) -> None:
        self._set_state("IDLE")
        self._log("Bot stopped.", "INFO")

    def _wait_for_battle_ready(self, timeout: float = 5.5) -> Tuple[Optional[np.ndarray], Tuple[int, int], Optional[ScreenAnalysis]]:
        """Wait until the battle intro slide-in finishes and buttons/nameplate are settled."""
        has_cap_tpl = self.cfg.has_template(self.cfg.template_capture)
        deadline = time.time() + timeout
        last_img: Optional[np.ndarray] = None
        last_origin: Tuple[int, int] = (0, 0)
        last_analysis: Optional[ScreenAnalysis] = None
        stable_since: Optional[float] = None
        prev_name = ""

        while time.time() < deadline:
            if self._stop_event.is_set() or not self._wait_if_paused():
                return None, (0, 0), None
            img, origin = self._grab()
            if img is None:
                return None, (0, 0), None
            analysis = analyze_screen(img, self.cfg)
            last_img, last_origin, last_analysis = img, origin, analysis
            if not analysis.in_battle or analysis.has_keep_popup or analysis.has_continue_popup:
                return img, origin, analysis

            cap_match = analysis.template_scores.get("capture")
            cap_ready = (not has_cap_tpl) or bool(cap_match and cap_match.found)
            turn_ready = cap_ready and analysis.is_your_turn
            cur_name = analysis.enemy_name_cleaned

            if turn_ready:
                if stable_since is None:
                    stable_since = time.time()
                    prev_name = cur_name
                elif cur_name != prev_name:
                    stable_since = time.time()
                    prev_name = cur_name
                elif time.time() - stable_since >= 0.35:
                    return img, origin, analysis
            else:
                stable_since = None
                prev_name = cur_name

            if not self._sleep(0.25):
                return None, (0, 0), None

        return last_img, last_origin, last_analysis

    def _wait_for_turn_after_attack(self, timeout: float = 10.0) -> Tuple[Optional[np.ndarray], Tuple[int, int], Optional[ScreenAnalysis]]:
        """Wait for an attack animation + enemy turn to finish using ability-button brightness + Capture! visibility."""
        saw_busy = False
        anim_start = time.time()
        deadline = anim_start + timeout
        last_img: Optional[np.ndarray] = None
        last_origin: Tuple[int, int] = (0, 0)
        last_analysis: Optional[ScreenAnalysis] = None

        while time.time() < deadline:
            if not self._sleep(0.25):
                return None, (0, 0), None
            img, origin = self._grab()
            if img is None:
                return None, (0, 0), None
            analysis = analyze_screen(img, self.cfg)
            last_img, last_origin, last_analysis = img, origin, analysis
            if not analysis.in_battle or analysis.has_keep_popup or analysis.has_continue_popup:
                return img, origin, analysis

            if not analysis.is_your_turn:
                saw_busy = True
            elif saw_busy and (time.time() - anim_start >= 1.2):
                # Short settle so HP bar & Catch % finish animating to new values
                self._sleep(0.35)
                img2, origin2 = self._grab()
                if img2 is not None:
                    return img2, origin2, analyze_screen(img2, self.cfg)
                return img, origin, analysis
            elif not saw_busy and (time.time() - anim_start >= max(3.5, self.cfg.turn_delay)):
                return img, origin, analysis

        return last_img, last_origin, last_analysis

    def _handle_battle(self, img: np.ndarray, origin: Tuple[int, int], analysis: ScreenAnalysis) -> None:
        # Wait for the battle intro slide-in to finish so nameplate, HP, and Catch % are accurate!
        self._set_state("WAITING_TURN")
        ready_img, ready_origin, ready_analysis = self._wait_for_battle_ready(timeout=5.5)
        if ready_img is not None and ready_analysis is not None:
            img, origin, analysis = ready_img, ready_origin, ready_analysis
        if not analysis.in_battle:
            self._dismiss_popups(img, origin, analysis)
            return

        self.stats.encounters += 1
        self._battles_since_train += 1
        self._need_battle_before_train = False
        self._overworld_blocked_ticks = 0
        self._overworld_blocked_alerted = False
        self._emit_stats()
        enemy_label = analysis.enemy_name_cleaned or "(unreadable)"
        if analysis.enemy_hp_cur is not None and analysis.enemy_hp_max is not None:
            hp_str = f"{analysis.enemy_hp_cur}/{analysis.enemy_hp_max} ({analysis.enemy_hp_pct:.0f}%)"
        elif analysis.enemy_hp_pct is not None:
            hp_str = f"{analysis.enemy_hp_pct:.0f}%"
        else:
            hp_str = "n/a"
        catch_str = f" | Catch: {analysis.catch_chance_pct:.0f}%" if analysis.catch_chance_pct is not None else ""
        rating_str = f" | Rating: {analysis.enemy_rating}" if analysis.enemy_rating else ""
        self._log(
            f"Encounter #{self.stats.encounters}: {enemy_label}{rating_str} | HP: {hp_str}{catch_str} | {analysis.battle_reason}",
            "INFO",
        )

        # Safeguard: if OCR couldn't read name and no template matched, pause rather than fleeing a rare!
        if (
            not analysis.is_target
            and not self.cfg.catch_all
            and not analysis.enemy_name_cleaned
            and self.cfg.pause_on_unreadable_name
            and self.cfg.enemy_name_region is not None
        ):
            self._save_snapshot(img, "unreadable")
            if self.cfg.sound_alerts:
                play_alert("warn")
            self.pause("Enemy name was unreadable. Check enemy and resume (F7) or stop (F8).")
            return

        if analysis.is_target:
            self.stats.targets_found += 1
            self._emit_stats()
            self._log(f"TARGET FOUND! {analysis.target_match_reason}", "SUCCESS")
            self._save_snapshot(img, "target", enemy_label)
            if self.cfg.sound_alerts:
                play_alert("target")
            self._catch_target(enemy_label)
        elif self.cfg.non_target_action == "defeat":
            self._defeat_enemy(enemy_label)
        else:
            self._flee_enemy(enemy_label)

    def _catch_target(self, enemy_label: str) -> None:
        # Phase 1: Smart EV / KO-risk weakening loop using live HP, actual damage dealt, and Catch %
        weak_hits = 0
        damage_history_pct: List[float] = []
        obs_history: List[Tuple[float, float]] = []

        if self.cfg.use_weak_attack and self.cfg.weak_attack_btn and self.cfg.max_weak_attacks > 0:
            while not self._stop_event.is_set():
                if not self._wait_if_paused():
                    return
                img, origin = self._grab()
                if img is None:
                    return
                analysis = analyze_screen(img, self.cfg)
                if analysis.has_keep_popup or analysis.has_continue_popup or not analysis.in_battle:
                    self._dismiss_popups(img, origin, analysis)
                    self._log(f"Battle ended while weakening {enemy_label}.", "WARN")
                    return

                # Only act when it is actually our turn (never click dimmed/locked buttons!).
                if not analysis.is_your_turn:
                    ready_img, ready_origin, ready_analysis = self._wait_for_battle_ready(timeout=5.5)
                    if ready_img is None or ready_analysis is None:
                        return
                    img, origin, analysis = ready_img, ready_origin, ready_analysis
                    if analysis.has_keep_popup or analysis.has_continue_popup or not analysis.in_battle:
                        self._dismiss_popups(img, origin, analysis)
                        self._log(f"Battle ended while waiting for turn on {enemy_label}.", "WARN")
                        return

                hp_pct = analysis.enemy_hp_pct
                catch_pct = analysis.catch_chance_pct
                if hp_pct is not None and catch_pct is not None:
                    if not obs_history or abs(obs_history[-1][0] - hp_pct) >= 1.5 or abs(obs_history[-1][1] - catch_pct) >= 1.0:
                        obs_history.append((hp_pct, catch_pct))

                decision = decide_capture_action(
                    hp_pct=hp_pct,
                    catch_pct=catch_pct,
                    damage_history_pct=damage_history_pct,
                    obs_history=obs_history,
                    weak_hits_used=weak_hits,
                    max_weak_attacks=self.cfg.max_weak_attacks,
                    target_capture_chance=self.cfg.target_capture_chance,
                    damage_safety_multiplier=self.cfg.damage_safety_multiplier,
                    hp_floor_pct=self.cfg.hp_floor_pct,
                    weak_attack_est_damage_pct=self.cfg.weak_attack_est_damage_pct,
                    fallback_hp_threshold=self.cfg.capture_hp_threshold,
                    player_hp_pct=analysis.player_hp_pct,
                )

                hp_disp = (
                    f"{analysis.enemy_hp_cur}/{analysis.enemy_hp_max} ({hp_pct:.0f}%)"
                    if analysis.enemy_hp_cur is not None and analysis.enemy_hp_max is not None and hp_pct is not None
                    else (f"{hp_pct:.0f}%" if hp_pct is not None else "?")
                )
                c_disp = f"{catch_pct:.0f}%" if catch_pct is not None else "?"

                if decision.action == "CAPTURE":
                    self._log(f"CAPTURE NOW [{hp_disp}, Catch {c_disp}] — {decision.reason}", "SUCCESS")
                    break

                prev_hp_pct = hp_pct
                weak_hits += 1
                self._set_state(f"WEAKENING ({weak_hits}/{self.cfg.max_weak_attacks})")
                self._log(
                    f"Weak attack {weak_hits}/{self.cfg.max_weak_attacks} [{hp_disp}, Catch {c_disp}] — {decision.reason}",
                    "INFO",
                )
                self._click_rel(self.cfg.weak_attack_btn[0], self.cfg.weak_attack_btn[1], origin, "Weak Attack")

                # Wait for the real turn cycle (animation + enemy attack) so we never spam disabled buttons!
                after_img, after_origin, after_analysis = self._wait_for_turn_after_attack(timeout=9.0)
                if after_img is None or after_analysis is None:
                    return
                if after_analysis.has_keep_popup or after_analysis.has_continue_popup or not after_analysis.in_battle:
                    self._dismiss_popups(after_img, after_origin, after_analysis)
                    self._log(f"Battle ended after weak attack on {enemy_label}.", "WARN")
                    return

                if prev_hp_pct is not None and after_analysis.enemy_hp_pct is not None:
                    dmg = prev_hp_pct - after_analysis.enemy_hp_pct
                    if dmg > 0.5:
                        damage_history_pct.append(dmg)
                        self._log(
                            f"Weak attack landed: -{dmg:.1f}% HP "
                            f"(observed hits: {', '.join(f'{d:.0f}%' for d in damage_history_pct)})",
                            "INFO",
                        )
                    else:
                        self._log(
                            f"Enemy HP did not drop ({prev_hp_pct:.0f}% -> {after_analysis.enemy_hp_pct:.0f}%); "
                            "miss/block/buff or animation still settling.",
                            "WARN",
                        )

        # Phase 2: Attempt capture — default is 1 FREE attempt ONLY (never waste Platinum on recaptures!)
        max_tries = self.cfg.max_capture_attempts if self.cfg.on_capture_fail == "retry" else 1
        for attempt in range(1, max(1, max_tries) + 1):
            if self._stop_event.is_set() or not self._wait_if_paused():
                return
            img, origin = self._grab()
            if img is None:
                return
            analysis = analyze_screen(img, self.cfg)

            if analysis.has_keep_popup or analysis.has_continue_popup or analysis.has_other_popup:
                self._save_snapshot(img, "caught", enemy_label)
                self.stats.caught += 1
                self._emit_stats()
                self._log(f"CAUGHT {enemy_label}! (Total caught: {self.stats.caught})", "SUCCESS")
                if self.cfg.sound_alerts:
                    play_alert("caught")
                self._dismiss_popups(img, origin, analysis)
                return

            if not analysis.in_battle:
                self._save_snapshot(img, "battle_end", enemy_label)
                self.stats.caught += 1
                self._emit_stats()
                self._log(f"Battle ended after capture attempt for {enemy_label} (total: {self.stats.caught}).", "SUCCESS")
                if self.cfg.sound_alerts:
                    play_alert("caught")
                return

            cap_pt = self._resolve_ui_point(analysis, "capture", self.cfg.capture_btn)
            if not cap_pt:
                self.pause("Capture button not found on screen.")
                return

            label_try = "free capture" if attempt == 1 else f"recapture {attempt}/{max_tries} (PLAT!)"
            c_txt = f" at {analysis.catch_chance_pct:.0f}%" if analysis.catch_chance_pct is not None else ""
            self._set_state(f"CAPTURING ({attempt}/{max_tries})")
            self._log(f"Attempting {label_try} for {enemy_label}{c_txt}...", "INFO")
            self._click_rel(cap_pt[0], cap_pt[1], origin, "Capture")

            if not self._sleep(self.cfg.post_click_delay):
                return

            # Optional secondary capture confirm popup (only click if template actually matches)
            confirm_img, confirm_origin = self._grab()
            if confirm_img is not None:
                confirm_analysis = analyze_screen(confirm_img, self.cfg)
                cc_match = confirm_analysis.template_scores.get("capture_confirm")
                if cc_match and cc_match.found:
                    self._click_rel(cc_match.x, cc_match.y, confirm_origin, "Capture Confirm")

            # Wait up to capture_anim_delay + 5.5s polling for Captured!/Keep/Continue or battle exit
            has_cap_tpl = self.cfg.has_template(self.cfg.template_capture)
            anim_deadline = time.time() + max(self.cfg.capture_anim_delay + 4.0, 8.0)
            saw_cap_hidden = False
            while time.time() < anim_deadline:
                if not self._sleep(0.35):
                    return
                after_img, after_origin = self._grab()
                if after_img is None:
                    continue
                after_analysis = analyze_screen(after_img, self.cfg)
                if after_analysis.has_keep_popup or after_analysis.has_continue_popup or not after_analysis.in_battle:
                    self._save_snapshot(after_img, "caught", enemy_label)
                    self.stats.caught += 1
                    self._emit_stats()
                    self._log(f"CAUGHT {enemy_label}! (Total caught: {self.stats.caught})", "SUCCESS")
                    if self.cfg.sound_alerts:
                        play_alert("caught")
                    self._dismiss_popups(after_img, after_origin, after_analysis)
                    return

                cap_m = after_analysis.template_scores.get("capture")
                cap_vis = bool(cap_m and cap_m.found)
                if has_cap_tpl and not cap_vis:
                    saw_cap_hidden = True
                elif has_cap_tpl and saw_cap_hidden and cap_vis:
                    # Capture animation ended and we're still in battle -> capture failed!
                    break

            self._log(f"Free capture attempt for {enemy_label} did not succeed.", "WARN")

        # Handle failed capture according to Platinum-safety policy
        if self.cfg.on_capture_fail == "flee":
            self._log(f"Capture failed for {enemy_label}; fleeing (0 Plats spent).", "WARN")
            self._flee_enemy(enemy_label)
            return

        fail_img, _ = self._grab()
        if fail_img is not None:
            self._save_snapshot(fail_img, "capture_failed", enemy_label)
        if self.cfg.sound_alerts:
            play_alert("warn")
        if self.cfg.on_capture_fail == "retry":
            self.pause(f"Still in battle with {enemy_label} after {max_tries} capture attempts.")
        else:
            self.pause(
                f"Free capture failed for {enemy_label}. Paused so NO Platinum is spent! "
                "Decide manually, then resume (F7) or stop (F8)."
            )

    def _flee_enemy(self, enemy_label: str) -> None:
        self._set_state("FLEEING")
        has_flee_tpl = self.cfg.has_template(self.cfg.template_flee)
        has_flee_confirm_tpl = self.cfg.has_template(self.cfg.template_flee_confirm)

        for attempt in range(1, self.cfg.max_flee_attempts + 1):
            if self._stop_event.is_set() or not self._wait_if_paused():
                return
            img, origin = self._grab()
            if img is None:
                return
            analysis = analyze_screen(img, self.cfg)
            if analysis.has_continue_popup or analysis.has_other_popup:
                self._dismiss_popups(img, origin, analysis)
                self.stats.fled += 1
                self._emit_stats()
                return
            if not analysis.in_battle:
                self.stats.fled += 1
                self._emit_stats()
                self._log(f"Fled from {enemy_label}.", "INFO")
                return

            # If the Flee confirmation popup is already visible, click Yes and wait for battle exit!
            if analysis.has_flee_confirm:
                fc_match = analysis.template_scores.get("flee_confirm")
                fc_pt = (fc_match.x, fc_match.y) if (fc_match and fc_match.found) else self.cfg.flee_confirm_btn
                if fc_pt:
                    self._log(f"Confirming flee for {enemy_label}...", "INFO")
                    self._click_rel(fc_pt[0], fc_pt[1], origin, "Flee Confirm (Yes)")
                    if self._wait_for_battle_exit(timeout=4.5):
                        self.stats.fled += 1
                        self._emit_stats()
                        self._log(f"Fled from {enemy_label}.", "INFO")
                        return
                    continue

            # Ensure it is actually our turn before clicking Flee (avoids wasted clicks during animations).
            if not analysis.is_your_turn:
                ready_img, ready_origin, ready_analysis = self._wait_for_battle_ready(timeout=3.5)
                if ready_img is not None and ready_analysis is not None:
                    img, origin, analysis = ready_img, ready_origin, ready_analysis
                if not analysis.in_battle:
                    self._dismiss_popups(img, origin, analysis)
                    self.stats.fled += 1
                    self._emit_stats()
                    self._log(f"Fled from {enemy_label}.", "INFO")
                    return

            # Never click flee_btn blindly when flee_btn.png exists — prevents clicking the overworld!
            flee_match = analysis.template_scores.get("flee")
            if has_flee_tpl:
                if not flee_match or not flee_match.found:
                    self._log("Flee icon not visible right now; waiting before retrying...", "INFO")
                    if not self._sleep(0.6):
                        return
                    continue
                flee_pt = (flee_match.x, flee_match.y)
            else:
                flee_pt = self._resolve_ui_point(analysis, "flee", self.cfg.flee_btn)

            if not flee_pt:
                self.pause("Flee button not found on screen.")
                return

            self._log(f"Fleeing {enemy_label} (attempt {attempt}/{self.cfg.max_flee_attempts})...", "INFO")
            self._click_rel(flee_pt[0], flee_pt[1], origin, "Flee")

            # Poll for the Flee confirmation popup (or battle already closing)
            confirm_deadline = time.time() + 2.2
            clicked_confirm = False
            while time.time() < confirm_deadline:
                if self._stop_event.is_set() or not self._wait_if_paused():
                    return
                if not self._sleep(0.28):
                    return
                conf_img, conf_origin = self._grab()
                if conf_img is None:
                    break
                conf_analysis = analyze_screen(conf_img, self.cfg)
                if not conf_analysis.in_battle:
                    self.stats.fled += 1
                    self._emit_stats()
                    self._log(f"Fled from {enemy_label}.", "INFO")
                    return
                if conf_analysis.has_flee_confirm:
                    fc_m = conf_analysis.template_scores.get("flee_confirm")
                    self._log(f"Clicking Flee Confirm (Yes) for {enemy_label}...", "INFO")
                    self._click_rel(fc_m.x, fc_m.y, conf_origin, "Flee Confirm (Yes)")
                    clicked_confirm = True
                    break

            # Fallback to calibrated point ONLY if no flee_confirm.png template exists
            if not clicked_confirm and not has_flee_confirm_tpl and self.cfg.flee_confirm_btn is not None:
                c_img, c_origin = self._grab()
                if c_img is not None:
                    c_analysis = analyze_screen(c_img, self.cfg)
                    if c_analysis.in_battle:
                        self._log(f"Clicking calibrated Flee Confirm (Yes) for {enemy_label}...", "INFO")
                        self._click_rel(
                            self.cfg.flee_confirm_btn[0],
                            self.cfg.flee_confirm_btn[1],
                            c_origin,
                            "Flee Confirm (Yes)",
                        )
                        clicked_confirm = True

            # Wait up to 4.5s for battle fade-out after confirming flee so we NEVER misclick the overworld!
            if clicked_confirm:
                if self._wait_for_battle_exit(timeout=4.5):
                    self.stats.fled += 1
                    self._emit_stats()
                    self._log(f"Fled from {enemy_label}.", "INFO")
                    return

        self.pause(f"Could not flee from {enemy_label} after {self.cfg.max_flee_attempts} attempts.")

    def _wait_for_battle_exit(self, timeout: float = 4.5) -> bool:
        """Poll until the battle screen disappears (with a short settle delay after exit)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._stop_event.is_set() or not self._wait_if_paused():
                return False
            img, origin = self._grab()
            if img is None:
                if not self._sleep(0.3):
                    return False
                continue
            analysis = analyze_screen(img, self.cfg)
            if analysis.has_continue_popup or analysis.has_other_popup:
                self._dismiss_popups(img, origin, analysis)
                continue
            if not analysis.in_battle:
                # Let overworld finish settling before next search click
                self._sleep(0.8)
                return True
            if not self._sleep(0.3):
                return False
        return False

    def _defeat_enemy(self, enemy_label: str) -> None:
        if not self.cfg.main_attack_btn:
            self.pause("Main Attack button not set for Defeat mode.")
            return
        import difflib

        self._set_state("DEFEATING")
        current_label = enemy_label
        turns_on_current = 0
        max_turns = max(1, self.cfg.max_defeat_turns)

        while turns_on_current < max_turns:
            if self._stop_event.is_set() or not self._wait_if_paused():
                return
            img, origin = self._grab()
            if img is None:
                return
            analysis = analyze_screen(img, self.cfg)
            if analysis.has_continue_popup or analysis.has_other_popup:
                self._dismiss_popups(img, origin, analysis)
                self.stats.defeated += 1
                self._emit_stats()
                self._log(f"Defeated {current_label}.", "INFO")
                return
            if not analysis.in_battle:
                self.stats.defeated += 1
                self._emit_stats()
                self._log(f"Defeated {current_label}.", "INFO")
                return

            # Only inspect/attack when it is genuinely our turn (buttons brightly lit / your_turn.png matched)!
            if not analysis.is_your_turn:
                self._set_state("WAITING_TURN")
                ready_img, ready_origin, ready_analysis = self._wait_for_battle_ready(timeout=5.5)
                if ready_img is None or ready_analysis is None:
                    return
                img, origin, analysis = ready_img, ready_origin, ready_analysis
                if analysis.has_continue_popup or analysis.has_other_popup:
                    self._dismiss_popups(img, origin, analysis)
                    self.stats.defeated += 1
                    self._emit_stats()
                    self._log(f"Defeated {current_label}.", "INFO")
                    return
                if not analysis.in_battle:
                    self.stats.defeated += 1
                    self._emit_stats()
                    self._log(f"Defeated {current_label}.", "INFO")
                    return
                if not analysis.is_your_turn:
                    self._log(f"Waiting for turn on {current_label} (buttons still dimmed)...", "INFO")
                    if not self._sleep(0.5):
                        return
                    continue

            # Multi-enemy battle guard: re-check target & enemy name EVERY turn in case a 2nd/3rd
            # wild Miscrit swapped in after the previous one fainted (e.g. Budillo -> Lavarilla)!
            new_name = analysis.enemy_name_cleaned
            name_changed = False
            if new_name and current_label and current_label != "(unreadable)":
                sim = difflib.SequenceMatcher(
                    None, new_name.lower().replace(" ", ""), current_label.lower().replace(" ", "")
                ).ratio()
                if sim < 0.65:
                    name_changed = True

            if name_changed:
                # Wait briefly so the new enemy's nameplate/HP/Catch % settle, then re-analyze once.
                if not self._sleep(0.35):
                    return
                settle_img, settle_origin = self._grab()
                if settle_img is not None:
                    settle_analysis = analyze_screen(settle_img, self.cfg)
                    if settle_analysis.in_battle:
                        img, origin, analysis = settle_img, settle_origin, settle_analysis
                        new_name = analysis.enemy_name_cleaned or new_name

            if analysis.is_target:
                target_label = analysis.enemy_name_cleaned or new_name or current_label
                self.stats.targets_found += 1
                self._emit_stats()
                self._log(
                    f"TARGET APPEARED MID-BATTLE! {analysis.target_match_reason}",
                    "SUCCESS",
                )
                self._save_snapshot(img, "target", target_label)
                if self.cfg.sound_alerts:
                    play_alert("target")
                self._catch_target(target_label)
                return

            if name_changed and new_name:
                self.stats.encounters += 1
                self._emit_stats()
                hp_str = (
                    f"{analysis.enemy_hp_cur}/{analysis.enemy_hp_max} ({analysis.enemy_hp_pct:.0f}%)"
                    if (analysis.enemy_hp_cur is not None and analysis.enemy_hp_max is not None)
                    else (f"{analysis.enemy_hp_pct:.0f}%" if analysis.enemy_hp_pct is not None else "n/a")
                )
                catch_str = f" | Catch: {analysis.catch_chance_pct:.0f}%" if analysis.catch_chance_pct is not None else ""
                rating_str = f" | Rating: {analysis.enemy_rating}" if analysis.enemy_rating else ""
                self._log(
                    f"Defeated {current_label}. Next enemy in battle: {new_name}{rating_str} | HP: {hp_str}{catch_str}",
                    "INFO",
                )
                current_label = new_name
                turns_on_current = 0
            elif (
                not new_name
                and not self.cfg.catch_all
                and self.cfg.pause_on_unreadable_name
                and self.cfg.enemy_name_region is not None
            ):
                # Re-check once so a brief slide-in animation doesn't cause a false pause.
                if not self._sleep(0.4):
                    return
                re_img, _ = self._grab()
                if re_img is not None:
                    re_analysis = analyze_screen(re_img, self.cfg)
                    if re_analysis.in_battle and re_analysis.is_target:
                        t_label = re_analysis.enemy_name_cleaned or "(target)"
                        self.stats.targets_found += 1
                        self._emit_stats()
                        self._log(f"TARGET APPEARED MID-BATTLE! {re_analysis.target_match_reason}", "SUCCESS")
                        self._save_snapshot(re_img, "target", t_label)
                        if self.cfg.sound_alerts:
                            play_alert("target")
                        self._catch_target(t_label)
                        return
                    if re_analysis.in_battle and not re_analysis.enemy_name_cleaned:
                        self._save_snapshot(re_img, "unreadable")
                        if self.cfg.sound_alerts:
                            play_alert("warn")
                        self.pause(
                            "New enemy name became unreadable mid-battle. Check screen before attacking (F7/F8)."
                        )
                        return

            turns_on_current += 1
            self._set_state("DEFEATING")
            self._log(f"Attacking {current_label} (turn {turns_on_current}/{max_turns})...", "INFO")
            self._click_rel(self.cfg.main_attack_btn[0], self.cfg.main_attack_btn[1], origin, "Main Attack")

            # Wait for the real turn cycle (dim -> brighten back up) instead of blind sleep!
            after_img, after_origin, after_analysis = self._wait_for_turn_after_attack(timeout=10.0)
            if after_img is None or after_analysis is None:
                return
            if after_analysis.has_continue_popup or after_analysis.has_other_popup:
                self._dismiss_popups(after_img, after_origin, after_analysis)
                self.stats.defeated += 1
                self._emit_stats()
                self._log(f"Defeated {current_label}.", "INFO")
                return
            if not after_analysis.in_battle:
                self.stats.defeated += 1
                self._emit_stats()
                self._log(f"Defeated {current_label}.", "INFO")
                return

        self.pause(f"Reached max defeat turns ({max_turns}) against {current_label}.")

    # ------------------------------------------------------------------ Auto-Train (Teammates)
    def _should_run_auto_train(self, analysis: ScreenAnalysis) -> bool:
        if not self.cfg.auto_train_enabled:
            return False
        if not self.cfg.has_template(self.cfg.template_train_action):
            return False
        if not self.cfg.train_slot_points:
            return False
        # Never reopen Train twice in a row on the overworld without a battle in between.
        if self._need_battle_before_train and not self._pending_train_reason:
            return False

        mode = self.cfg.train_trigger_mode
        if self._pending_train_reason and mode in ("post_battle", "any"):
            return True
        if mode in ("hud_button", "any") and analysis.has_train_ready:
            return True
        if (
            mode in ("periodic", "any")
            and self.cfg.auto_train_every_n_battles > 0
            and self._battles_since_train >= self.cfg.auto_train_every_n_battles
        ):
            return True
        return False

    def _find_train_popup_button(self, img: np.ndarray, analysis: ScreenAnalysis) -> Optional[Tuple[int, int, str]]:
        """Return (x, y, label) for any safe dismiss button on level-up / evolution / new-move popups."""
        for key, label in (
            ("train_ok", "Train OK"),
            ("train_move_ok", "New Move Continue"),
            ("continue", "Continue"),
        ):
            m = analysis.template_scores.get(key)
            if m and m.found:
                return (m.x, m.y, label)
        # Fallback: OCR exact 'Continue'/'OK' on neutral light-blue popup buttons
        ocr_btn = find_continue_button_ocr(img)
        if ocr_btn and ocr_btn.found:
            return (ocr_btn.x, ocr_btn.y, f"Train Popup ({ocr_btn.name})")
        return None

    def _drain_train_popups(
        self,
        slot_idx: int,
        has_close_tpl: bool,
        initial_wait: float = 2.6,
        total_timeout: float = 16.0,
    ) -> Tuple[bool, bool]:
        """Dismiss chained popups after training (Level-Up -> Stats -> Evolution -> New Move).

        Returns (ok_to_continue, saw_any_popup). Resets timeout after every popup clicked so
        multi-popup chains (e.g. evolution + new move) never exit midway!
        """
        saw_popup = False
        last_activity = time.time()
        hard_deadline = time.time() + max(total_timeout, 12.0)

        while time.time() < hard_deadline:
            if not self._sleep(0.35):
                return False, saw_popup
            p_img, p_origin = self._grab()
            if p_img is None:
                continue
            p_analysis = analyze_screen(p_img, self.cfg)
            btn = self._find_train_popup_button(p_img, p_analysis)
            if btn:
                bx, by, b_label = btn
                saw_popup = True
                self._click_rel(bx, by, p_origin, b_label)
                # Give follow-up popups (like New Ability after Level-Up Continue) time to animate in
                last_activity = time.time()
                hard_deadline = max(hard_deadline, time.time() + 8.0)
                if not self._sleep(0.85):
                    return False, saw_popup
                continue

            p_close = p_analysis.template_scores.get("train_close")
            p_action = p_analysis.template_scores.get("train_action")
            idle_for = time.time() - last_activity

            # If Train modal X disappeared and no known popup button matches, pause safely!
            if has_close_tpl and (not p_close or not p_close.found):
                if idle_for >= 2.2:
                    self._save_snapshot(p_img, "train_popup", f"slot{slot_idx}")
                    if self.cfg.sound_alerts:
                        play_alert("warn")
                    self.pause(
                        f"Unknown popup appeared while training slot #{slot_idx}. "
                        "Inspect/dismiss manually, then resume (F7)."
                    )
                    return False, saw_popup
                continue

            # Quiet wait: after clicking Continue, wait 2.4s to be 100% sure no New Move popup follows!
            needed_quiet = 2.4 if saw_popup else initial_wait
            if idle_for >= needed_quiet:
                # If TRAIN NOW is color-verified visible (un-dimmed) again, safe to proceed
                if p_action and p_action.found:
                    return True, saw_popup
                return True, saw_popup

        return True, saw_popup

    def _run_auto_train(self, img: np.ndarray, origin: Tuple[int, int], analysis: ScreenAnalysis) -> None:
        """Open Train screen, level up every ready trainee (free button ONLY), dismiss popups, close modal."""
        reason = self._pending_train_reason or (
            "train_ready.png matched (color-verified)" if analysis.has_train_ready else "periodic battle interval"
        )
        specific_slots = self._pending_train_slots
        self._pending_train_reason = ""
        self._pending_train_slots = None
        self._battles_since_train = 0
        # Gate: don't reopen Train again until another battle completes!
        self._need_battle_before_train = True

        open_pt = self._resolve_ui_point(analysis, "train_ready", self.cfg.train_btn)
        if not open_pt:
            self._log("Auto-Train triggered, but Train button point/template is not set.", "WARN")
            return

        self._set_state("AUTO_TRAINING")
        self._log(f"Auto-Train started ({reason}). Opening Train screen...", "INFO")
        self._click_rel(open_pt[0], open_pt[1], origin, "Train (HUD)")

        has_close_tpl = self.cfg.has_template(self.cfg.template_train_close)
        if has_close_tpl:
            deadline = time.time() + 3.0
            opened = False
            while time.time() < deadline:
                if not self._sleep(0.25):
                    return
                chk_img, _ = self._grab()
                if chk_img is None:
                    continue
                chk = analyze_screen(chk_img, self.cfg)
                cm = chk.template_scores.get("train_close")
                if cm and cm.found:
                    opened = True
                    break
            if not opened:
                self._log("Train screen did not open (train_close.png not visible); skipping safely.", "WARN")
                return
        else:
            if not self._sleep(1.0):
                return

        if specific_slots:
            slot_indices = [i for i in specific_slots if 0 <= i < len(self.cfg.train_slot_points)]
        else:
            slot_indices = list(range(len(self.cfg.train_slot_points)))

        trained_this_visit = 0
        for zero_idx in slot_indices:
            slot_idx = zero_idx + 1
            slot_pt = self.cfg.train_slot_points[zero_idx]
            if self._stop_event.is_set() or not self._wait_if_paused():
                return
            s_img, s_origin = self._grab()
            if s_img is None:
                break
            self._log(f"Auto-Train: checking trainee slot #{slot_idx}...", "INFO")
            self._click_rel(slot_pt[0], slot_pt[1], s_origin, f"Train Slot {slot_idx}")
            if not self._sleep(0.65):
                return

            for lvl_step in range(1, max(1, self.cfg.max_trains_per_slot) + 1):
                if self._stop_event.is_set() or not self._wait_if_paused():
                    return
                t_img, t_origin = self._grab()
                if t_img is None:
                    break
                t_analysis = analyze_screen(t_img, self.cfg)

                # Dismiss any open level-up / evolution / new-move popup first
                btn = self._find_train_popup_button(t_img, t_analysis)
                if btn:
                    bx, by, b_label = btn
                    self._click_rel(bx, by, t_origin, b_label)
                    if not self._sleep(1.0):
                        return
                    continue

                # ONLY click un-dimmed free TRAIN NOW via color-verified template match (Platinum-safe!)
                ta = t_analysis.template_scores.get("train_action")
                if not ta or not ta.found:
                    if ta and "color diff" in ta.name:
                        self._log(f"Slot #{slot_idx}: TRAIN NOW is dimmed/disabled ({ta.name}).", "INFO")
                    else:
                        self._log(f"Slot #{slot_idx}: no free level-up ready.", "INFO")
                    break

                self._log(f"Slot #{slot_idx}: training level-up #{lvl_step} (score={ta.score:.2f})...", "SUCCESS")
                self._click_rel(ta.x, ta.y, t_origin, "Train Action (free)")

                ok, saw_popup = self._drain_train_popups(slot_idx=slot_idx, has_close_tpl=has_close_tpl)
                if not ok:
                    return

                # Verify clicking TRAIN NOW actually changed state (either showed a popup or hid/dimmed TRAIN NOW)
                chk_img, _ = self._grab()
                chk_ta = analyze_screen(chk_img, self.cfg).template_scores.get("train_action") if chk_img is not None else None
                if not saw_popup and chk_ta and chk_ta.found:
                    if chk_img is not None:
                        self._save_snapshot(chk_img, "train_blocked", f"slot{slot_idx}")
                    if self.cfg.sound_alerts:
                        play_alert("warn")
                    self.pause(
                        f"Clicking TRAIN NOW on slot #{slot_idx} showed no known popup and TRAIN NOW is still active. "
                        "Inspect screen (e.g. capture train_move_ok.png for a New Move popup), then resume (F7)."
                    )
                    return

                trained_this_visit += 1
                self.stats.trained += 1
                self._emit_stats()

        # Close Train screen cleanly and verify it actually closed!
        closed_ok = not has_close_tpl
        for _ in range(3):
            c_img, c_origin = self._grab()
            if c_img is None:
                break
            c_analysis = analyze_screen(c_img, self.cfg)
            # Drain any late popup before clicking X
            btn = self._find_train_popup_button(c_img, c_analysis)
            if btn:
                self._click_rel(btn[0], btn[1], c_origin, btn[2])
                if not self._sleep(1.0):
                    return
                continue
            cm = c_analysis.template_scores.get("train_close")
            if has_close_tpl and (not cm or not cm.found):
                closed_ok = True
                break
            close_pt = (cm.x, cm.y) if (cm and cm.found) else self.cfg.train_close_btn
            if not close_pt:
                self._log("Auto-Train finished, but no Close ('X') button configured.", "WARN")
                break
            self._click_rel(close_pt[0], close_pt[1], c_origin, "Train Close")
            if not self._sleep(1.0):
                return
            if not has_close_tpl:
                closed_ok = True
                break

        if not closed_ok:
            if self.cfg.sound_alerts:
                play_alert("warn")
            self.pause("Could not close the Train screen (a popup may still be open). Close it manually, then resume (F7).")
            return

        self._log(f"Auto-Train complete ({trained_this_visit} level-up(s) completed). Resuming hunt.", "SUCCESS")
