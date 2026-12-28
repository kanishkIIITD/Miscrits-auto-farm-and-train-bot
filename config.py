"""Configuration schema, defaults, and JSON persistence for the Miscrits bot."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot_config.json")
TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
TARGET_TEMPLATES_DIR = os.path.join(TEMPLATES_DIR, "targets")
CAPTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")


Point = List[int]   # [x, y] relative to game window client origin (or screen if full-screen)
Region = List[int]  # [x, y, w, h] relative to game window client origin


def ensure_dirs() -> None:
    for d in (TEMPLATES_DIR, TARGET_TEMPLATES_DIR, CAPTURES_DIR):
        os.makedirs(d, exist_ok=True)


@dataclass
class BotConfig:
    # Target window
    window_title: str = "Miscrits"

    # Click points (window-relative [x, y])
    search_spots: List[Point] = field(default_factory=list)
    weak_attack_btn: Optional[Point] = None
    main_attack_btn: Optional[Point] = None
    capture_btn: Optional[Point] = None
    capture_confirm_btn: Optional[Point] = None
    flee_btn: Optional[Point] = None
    flee_confirm_btn: Optional[Point] = None
    keep_btn: Optional[Point] = None
    continue_btn: Optional[Point] = None
    heal_btn: Optional[Point] = None
    dismiss_popup_btn: Optional[Point] = None
    train_btn: Optional[Point] = None
    train_close_btn: Optional[Point] = None
    train_slot_points: List[Point] = field(default_factory=list)

    # Inspection regions (window-relative [x, y, w, h])
    enemy_name_region: Optional[Region] = None
    enemy_hp_region: Optional[Region] = None
    enemy_rating_region: Optional[Region] = None  # Optional; auto-derived from enemy_name_region when unset
    player_hp_region: Optional[Region] = None
    catch_chance_region: Optional[Region] = None
    battle_indicator_region: Optional[Region] = None
    post_battle_ready_regions: List[Region] = field(default_factory=list)  # 1 whole box OR per-slot boxes on Continue popup

    # Optional UI template filenames (inside templates/)
    template_battle: str = "battle_indicator.png"
    template_continue: str = "continue_btn.png"
    template_capture: str = "capture_btn.png"
    template_capture_confirm: str = "capture_confirm.png"
    template_flee: str = "flee_btn.png"
    template_flee_confirm: str = "flee_confirm.png"
    template_keep: str = "keep_btn.png"
    template_popup_ok: str = "popup_ok.png"
    template_new_miscrit_close: str = "new_miscrit_close.png"
    template_your_turn: str = "your_turn.png"
    template_search_object: str = "search_object.png"
    template_train_ready: str = "train_ready.png"
    template_post_battle_ready: str = "post_battle_ready.png"
    template_train_action: str = "train_action.png"
    template_train_ok: str = "train_ok.png"
    template_train_move_ok: str = "train_move_ok.png"
    template_train_close: str = "train_close.png"
    template_match_threshold: float = 0.80
    target_template_threshold: float = 0.82
    search_object_threshold: float = 0.62
    train_ready_threshold: float = 0.88
    train_ready_max_color_diff: float = 15.0  # Rejects non-glowing Train button (diff ~31.7 vs glowing ~0-10)
    train_action_max_color_diff: float = 25.0  # Rejects dimmed TRAIN NOW behind modal (diff ~76) or disabled (~53)

    # Target rules
    target_names: List[str] = field(default_factory=list)
    catch_all: bool = False
    catch_high_rating: bool = False         # Opt-in: also catch any wild Miscrit with rating >= min_catch_rating
    min_catch_rating: str = "A"             # "B", "B+", "A", "A+", "S", or "S+"
    ocr_fuzzy_threshold: float = 0.72
    non_target_action: str = "flee"  # "flee" or "defeat"
    pause_on_unreadable_name: bool = True

    # Combat & smart capture settings
    use_weak_attack: bool = True
    capture_hp_threshold: float = 25.0      # Fallback HP % floor when Catch % badge is unreadable
    target_capture_chance: float = 90.0     # Stop weakening and capture once Catch % >= this
    damage_safety_multiplier: float = 1.45  # Variance + crit multiplier applied to peak observed dmg
    hp_floor_pct: float = 5.0               # Minimum HP % buffer to avoid accidental KO
    weak_attack_est_damage_pct: float = 22.0  # Conservative dmg % estimate before first hit lands
    max_weak_attacks: int = 10
    on_capture_fail: str = "pause"          # "pause" (0 Plats), "flee" (0 Plats), or "retry" (uses Plats)
    max_capture_attempts: int = 1           # Only used when on_capture_fail == "retry"
    max_flee_attempts: int = 4
    max_defeat_turns: int = 12
    heal_below_hp_pct: float = 0.0  # 0 disables auto-heal check; >0 triggers heal_btn or pause

    # Auto-Train (trains low-level teammates on overworld; Platinum-safe, opt-in)
    auto_train_enabled: bool = False
    train_trigger_mode: str = "post_battle"  # "post_battle" (recommended), "hud_button", "periodic", or "any"
    auto_train_every_n_battles: int = 0      # Used by "periodic" or "any"
    max_trains_per_slot: int = 5             # Handles multiple queued level-ups per Miscrit

    # Timings (seconds)
    search_cooldown: float = 20.0
    encounter_wait_timeout: float = 8.0
    post_click_delay: float = 0.45
    turn_delay: float = 2.6
    capture_anim_delay: float = 3.2
    popup_delay: float = 1.0
    poll_interval: float = 0.25

    # Stop / notification options
    stop_after_catches: int = 0  # 0 = run until stopped manually
    sound_alerts: bool = True
    save_capture_screenshots: bool = True
    focus_window_on_start: bool = True
    background_mode: bool = False

    # Optional HSV / OCR tuning
    ocr_invert: bool = False
    ocr_psm: int = 7

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "BotConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def template_path(self, filename: str) -> str:
        return os.path.join(TEMPLATES_DIR, filename)

    def has_template(self, filename: str) -> bool:
        return bool(filename) and os.path.isfile(self.template_path(filename))

    def list_target_templates(self) -> List[str]:
        if not os.path.isdir(TARGET_TEMPLATES_DIR):
            return []
        exts = (".png", ".jpg", ".jpeg", ".bmp")
        return sorted(
            os.path.join(TARGET_TEMPLATES_DIR, f)
            for f in os.listdir(TARGET_TEMPLATES_DIR)
            if f.lower().endswith(exts)
        )

    def validate_for_run(self) -> List[str]:
        """Return a list of human-readable issues that prevent starting the bot."""
        issues: List[str] = []
        if not self.search_spots and not self.has_template(self.template_search_object):
            issues.append(
                "Add at least one Search Spot, OR capture templates/search_object.png."
            )
        if not self.capture_btn and not self.has_template(self.template_capture):
            issues.append("Set Capture Button point or capture templates/capture_btn.png.")
        if self.non_target_action == "flee":
            if not self.flee_btn and not self.has_template(self.template_flee):
                issues.append("Set Flee Button point (or capture templates/flee_btn.png) for fleeing non-targets.")
        elif self.non_target_action == "defeat":
            if not self.main_attack_btn:
                issues.append("Set Main Attack Button point to defeat non-targets.")
        if not self.catch_all and not self.catch_high_rating and not self.target_names and not self.list_target_templates():
            issues.append("Add target Miscrit name(s), add target template image(s), enable 'Catch rating >=', or enable 'Catch All'.")
        if self.catch_high_rating and not self.enemy_rating_region and not self.enemy_name_region:
            issues.append("Catch High Rating is enabled: set Enemy Name Region (auto-locates badge) or Enemy Rating Badge Region.")
        if self.use_weak_attack and not self.weak_attack_btn:
            issues.append("Weak Attack is enabled, but Weak Attack Button point is not set.")
        if not self.catch_all and not self.catch_high_rating and not self.enemy_name_region and not self.list_target_templates():
            issues.append("Set Enemy Name OCR Region (or add target template images) so the bot knows what spawned.")
        if (
            not self.battle_indicator_region
            and not self.has_template(self.template_battle)
            and not self.enemy_hp_region
            and not self.has_template(self.template_flee)
            and not self.has_template(self.template_capture)
        ):
            issues.append(
                "Add a way to detect battle state: capture templates/battle_indicator.png, "
                "templates/flee_btn.png, templates/capture_btn.png, or set Enemy HP Bar Region."
            )
        if self.auto_train_enabled:
            if not self.train_btn and not self.has_template(self.template_train_ready):
                issues.append("Auto-Train is enabled: set Train Button point (or capture templates/train_ready.png).")
            if not self.train_slot_points:
                issues.append("Auto-Train is enabled: add at least one Trainee Slot point inside the Train screen.")
            if not self.has_template(self.template_train_action):
                issues.append(
                    "Auto-Train is enabled: capture templates/train_action.png (free Train/Level-Up button — "
                    "required so the bot never clicks Platinum/Rebonus buttons)."
                )
            if not self.train_close_btn and not self.has_template(self.template_train_close):
                issues.append("Auto-Train is enabled: set Train Close ('X') point or capture templates/train_close.png.")
            has_pb = self.has_template(self.template_post_battle_ready)
            has_hud = self.has_template(self.template_train_ready)
            has_per = self.auto_train_every_n_battles > 0
            if self.train_trigger_mode == "post_battle" and not has_pb:
                issues.append(
                    "Auto-Train mode is 'Post-Battle Continue': capture templates/post_battle_ready.png "
                    "(or switch trigger mode)."
                )
            elif self.train_trigger_mode == "hud_button" and not has_hud:
                issues.append("Auto-Train mode is 'HUD Train Button': capture templates/train_ready.png.")
            elif self.train_trigger_mode == "periodic" and not has_per:
                issues.append("Auto-Train mode is 'Periodic': set 'Check Train every N battles' > 0.")
            elif not (has_pb or has_hud or has_per):
                issues.append(
                    "Auto-Train is enabled: capture templates/post_battle_ready.png, templates/train_ready.png, "
                    "OR set 'Check Train every N battles' > 0."
                )
        return issues


def load_config(path: str = CONFIG_PATH) -> BotConfig:
    ensure_dirs()
    if not os.path.isfile(path):
        return BotConfig()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return BotConfig()
        return BotConfig.from_dict(data)
    except Exception:
        return BotConfig()


def save_config(cfg: BotConfig, path: str = CONFIG_PATH) -> None:
    ensure_dirs()
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
    os.replace(tmp_path, path)


def format_point(pt: Optional[Point]) -> str:
    if not pt or len(pt) != 2:
        return "Not set"
    return f"({pt[0]}, {pt[1]})"


def format_region(reg: Optional[Region]) -> str:
    if not reg or len(reg) != 4:
        return "Not set"
    return f"x={reg[0]}, y={reg[1]}, w={reg[2]}, h={reg[3]}"
