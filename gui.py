"""Tkinter control panel GUI for the Miscrits visual hunt-and-catch bot."""

from __future__ import annotations

import os
import queue
import time
import tkinter as tk
from datetime import datetime
from tkinter import messagebox, simpledialog, ttk
from typing import Callable, List, Optional, Tuple

import cv2
from PIL import Image, ImageTk

from bot import LOG_PATH, BotStats, MiscritsBot
from config import (
    CAPTURES_DIR,
    TARGET_TEMPLATES_DIR,
    TEMPLATES_DIR,
    BotConfig,
    ensure_dirs,
    format_point,
    format_region,
    load_config,
    save_config,
)
from overlays import PointPickerOverlay, RegionPickerOverlay
from vision import analyze_screen, annotate_preview
from win_utils import (
    VK_F7,
    VK_F8,
    WindowInfo,
    capture_window,
    click_window_background,
    find_window_by_title,
    is_key_down,
    list_windows,
)

# Color palette (clean dark slate + teal accent)
BG = "#11161f"
PANEL = "#1a2230"
CARD = "#212b3d"
BORDER = "#2f3d56"
TEXT = "#e6edf5"
MUTED = "#94a3b8"
ACCENT = "#2dd4bf"
ACCENT_DARK = "#14b8a6"
DANGER = "#ef4444"
WARN = "#f59e0b"
SUCCESS = "#22c55e"


class MiscritsBotGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Miscrits Hunt & Catch Bot")
        self.root.geometry("920x720")
        self.root.minsize(820, 640)
        self.root.configure(bg=BG)

        ensure_dirs()
        self.cfg: BotConfig = load_config()
        self.ui_queue: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        self._last_f7 = False
        self._last_f8 = False
        self._preview_tk: Optional[ImageTk.PhotoImage] = None

        self.bot = MiscritsBot(
            self.cfg,
            on_log=lambda lvl, msg: self.ui_queue.put(("log", (lvl, msg))),
            on_state=lambda st: self.ui_queue.put(("state", st)),
            on_stats=lambda s: self.ui_queue.put(("stats", s)),
        )

        self._configure_styles()
        self._init_vars()
        self._build_layout()
        self._refresh_windows()
        self._refresh_calibration_labels()
        self._refresh_target_templates_label()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_ui_queue)
        self.root.after(60, self._poll_hotkeys)
        self._append_log("INFO", "Ready. Select your Miscrits window, calibrate UI spots, and press Start.")

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, fieldbackground=CARD, font=("Segoe UI", 9))
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 8))
        style.configure("Header.TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 14, "bold"))
        style.configure("SubHeader.TLabel", background=PANEL, foreground=ACCENT, font=("Segoe UI", 10, "bold"))
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(14, 7), font=("Segoe UI", 9, "bold"))
        style.map(
            "TNotebook.Tab",
            background=[("selected", CARD)],
            foreground=[("selected", ACCENT)],
        )
        style.configure("TButton", background=CARD, foreground=TEXT, borderwidth=1, padding=(9, 5))
        style.map("TButton", background=[("active", BORDER)])
        style.configure("Accent.TButton", background=ACCENT_DARK, foreground="#042f2e", font=("Segoe UI", 9, "bold"), padding=(12, 6))
        style.map("Accent.TButton", background=[("active", ACCENT)])
        style.configure("Danger.TButton", background=DANGER, foreground="white", font=("Segoe UI", 9, "bold"), padding=(12, 6))
        style.map("Danger.TButton", background=[("active", "#f87171")])
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT)
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("TRadiobutton", background=PANEL, foreground=TEXT)
        style.map("TRadiobutton", background=[("active", PANEL)])
        style.configure("TEntry", fieldbackground=CARD, foreground=TEXT, insertcolor=TEXT)
        style.configure("TSpinbox", fieldbackground=CARD, foreground=TEXT, insertcolor=TEXT)
        style.configure("TCombobox", fieldbackground=CARD, foreground=TEXT, background=CARD)
        self.root.option_add("*TCombobox*Listbox.background", CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)

    def _init_vars(self) -> None:
        self.var_window = tk.StringVar(value=self.cfg.window_title)
        self.var_dry_run = tk.BooleanVar(value=False)
        self.var_bg_mode = tk.BooleanVar(value=self.cfg.background_mode)
        self.var_catch_all = tk.BooleanVar(value=self.cfg.catch_all)
        self.var_catch_high_rating = tk.BooleanVar(value=self.cfg.catch_high_rating)
        self.var_min_catch_rating = tk.StringVar(value=self.cfg.min_catch_rating)
        self.var_non_target = tk.StringVar(value=self.cfg.non_target_action)
        self.var_use_weak = tk.BooleanVar(value=self.cfg.use_weak_attack)
        self.var_pause_unreadable = tk.BooleanVar(value=self.cfg.pause_on_unreadable_name)
        self.var_sound = tk.BooleanVar(value=self.cfg.sound_alerts)
        self.var_screenshots = tk.BooleanVar(value=self.cfg.save_capture_screenshots)
        self.var_focus_start = tk.BooleanVar(value=self.cfg.focus_window_on_start)
        self.var_ocr_invert = tk.BooleanVar(value=self.cfg.ocr_invert)

        self.var_cooldown = tk.DoubleVar(value=self.cfg.search_cooldown)
        self.var_enc_timeout = tk.DoubleVar(value=self.cfg.encounter_wait_timeout)
        self.var_post_click = tk.DoubleVar(value=self.cfg.post_click_delay)
        self.var_turn_delay = tk.DoubleVar(value=self.cfg.turn_delay)
        self.var_cap_delay = tk.DoubleVar(value=self.cfg.capture_anim_delay)
        self.var_popup_delay = tk.DoubleVar(value=self.cfg.popup_delay)
        self.var_cap_hp = tk.DoubleVar(value=self.cfg.capture_hp_threshold)
        self.var_target_catch = tk.DoubleVar(value=self.cfg.target_capture_chance)
        self.var_dmg_mult = tk.DoubleVar(value=self.cfg.damage_safety_multiplier)
        self.var_hp_floor = tk.DoubleVar(value=self.cfg.hp_floor_pct)
        self.var_weak_est_dmg = tk.DoubleVar(value=self.cfg.weak_attack_est_damage_pct)
        self.var_on_cap_fail = tk.StringVar(value=self.cfg.on_capture_fail)
        self.var_max_weak = tk.IntVar(value=self.cfg.max_weak_attacks)
        self.var_max_cap = tk.IntVar(value=self.cfg.max_capture_attempts)
        self.var_max_flee = tk.IntVar(value=self.cfg.max_flee_attempts)
        self.var_max_defeat = tk.IntVar(value=self.cfg.max_defeat_turns)
        self.var_fuzzy = tk.DoubleVar(value=self.cfg.ocr_fuzzy_threshold)
        self.var_tpl_thresh = tk.DoubleVar(value=self.cfg.template_match_threshold)
        self.var_target_tpl_thresh = tk.DoubleVar(value=self.cfg.target_template_threshold)
        self.var_search_obj_thresh = tk.DoubleVar(value=self.cfg.search_object_threshold)
        self.var_heal_hp = tk.DoubleVar(value=self.cfg.heal_below_hp_pct)
        self.var_stop_after = tk.IntVar(value=self.cfg.stop_after_catches)
        self.var_ocr_psm = tk.IntVar(value=self.cfg.ocr_psm)
        self.var_auto_train = tk.BooleanVar(value=self.cfg.auto_train_enabled)
        self.var_train_mode = tk.StringVar(value=self.cfg.train_trigger_mode)
        self.var_train_every_n = tk.IntVar(value=self.cfg.auto_train_every_n_battles)
        self.var_max_trains_slot = tk.IntVar(value=self.cfg.max_trains_per_slot)
        self.var_train_ready_thresh = tk.DoubleVar(value=self.cfg.train_ready_threshold)
        self.var_train_color_diff = tk.DoubleVar(value=self.cfg.train_ready_max_color_diff)

        self.var_state = tk.StringVar(value="IDLE")
        self.var_stats_line = tk.StringVar(
            value="Searches: 0  |  Encounters: 0  |  Targets: 0  |  Caught: 0  |  Fled: 0  |  Defeated: 0  |  Trained: 0  |  Uptime: 00:00"
        )

    def _build_layout(self) -> None:
        # Top header
        header = ttk.Frame(self.root, padding=(14, 10, 14, 6))
        header.pack(fill=tk.X)
        ttk.Label(header, text="Miscrits Hunt & Catch Bot", style="Header.TLabel").pack(side=tk.LEFT)
        self.lbl_state_badge = tk.Label(
            header,
            textvariable=self.var_state,
            bg=CARD,
            fg=ACCENT,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=4,
            relief=tk.FLAT,
        )
        self.lbl_state_badge.pack(side=tk.RIGHT)
        ttk.Label(
            header,
            text="Hotkeys: F7 Pause/Resume  •  F8 Stop",
            foreground=MUTED,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT, padx=(0, 14))

        # Tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))

        self.tab_hunt = ttk.Frame(self.notebook, style="Panel.TFrame", padding=12)
        self.tab_cal = ttk.Frame(self.notebook, style="Panel.TFrame", padding=12)
        self.tab_settings = ttk.Frame(self.notebook, style="Panel.TFrame", padding=12)
        self.tab_vision = ttk.Frame(self.notebook, style="Panel.TFrame", padding=12)

        self.notebook.add(self.tab_hunt, text="  Hunt & Control  ")
        self.notebook.add(self.tab_cal, text="  Calibrate UI  ")
        self.notebook.add(self.tab_settings, text="  Settings  ")
        self.notebook.add(self.tab_vision, text="  Vision Test  ")

        self._build_hunt_tab()
        self._build_calibration_tab()
        self._build_settings_tab()
        self._build_vision_tab()

    # ------------------------------------------------------------------ Tab 1: Hunt & Control
    def _build_hunt_tab(self) -> None:
        # Window selection row
        win_row = ttk.Frame(self.tab_hunt, style="Panel.TFrame")
        win_row.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(win_row, text="Game Window:", style="Panel.TLabel").pack(side=tk.LEFT)
        self.combo_window = ttk.Combobox(win_row, textvariable=self.var_window, width=38)
        self.combo_window.pack(side=tk.LEFT, padx=(8, 6))
        ttk.Button(win_row, text="Refresh", command=self._refresh_windows).pack(side=tk.LEFT)
        ttk.Checkbutton(win_row, text="Dry-Run", variable=self.var_dry_run).pack(side=tk.RIGHT)
        ttk.Checkbutton(
            win_row,
            text="Background Mode (no cursor move)",
            variable=self.var_bg_mode,
        ).pack(side=tk.RIGHT, padx=(0, 12))

        # Target rules card
        target_frame = tk.Frame(self.tab_hunt, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=8)
        target_frame.pack(fill=tk.X, pady=(0, 10))

        top_t = tk.Frame(target_frame, bg=CARD)
        top_t.pack(fill=tk.X)
        tk.Label(top_t, text="Target Miscrit Names (one per line or comma-separated):", bg=CARD, fg=ACCENT, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        tk.Checkbutton(
            top_t,
            text="Catch ALL wild Miscrits",
            variable=self.var_catch_all,
            bg=CARD,
            fg=TEXT,
            selectcolor=PANEL,
            activebackground=CARD,
            activeforeground=TEXT,
        ).pack(side=tk.RIGHT)

        self.txt_targets = tk.Text(target_frame, height=4, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief=tk.FLAT, font=("Segoe UI", 9))
        self.txt_targets.pack(fill=tk.X, pady=(6, 6))
        if self.cfg.target_names:
            self.txt_targets.insert("1.0", "\n".join(self.cfg.target_names))

        action_row = tk.Frame(target_frame, bg=CARD)
        action_row.pack(fill=tk.X)
        tk.Label(action_row, text="If NOT a target:", bg=CARD, fg=MUTED).pack(side=tk.LEFT)
        tk.Radiobutton(
            action_row, text="Flee (fastest for rare hunting)", variable=self.var_non_target, value="flee",
            bg=CARD, fg=TEXT, selectcolor=PANEL, activebackground=CARD, activeforeground=TEXT,
        ).pack(side=tk.LEFT, padx=(10, 12))
        tk.Radiobutton(
            action_row, text="Defeat (XP / Gold)", variable=self.var_non_target, value="defeat",
            bg=CARD, fg=TEXT, selectcolor=PANEL, activebackground=CARD, activeforeground=TEXT,
        ).pack(side=tk.LEFT)
        self.lbl_target_tpl_count = tk.Label(action_row, text="", bg=CARD, fg=MUTED, font=("Segoe UI", 8))
        self.lbl_target_tpl_count.pack(side=tk.RIGHT)

        rating_row = tk.Frame(target_frame, bg=CARD)
        rating_row.pack(fill=tk.X, pady=(6, 0))
        tk.Checkbutton(
            rating_row,
            text="Also catch any non-target with rating ≥",
            variable=self.var_catch_high_rating,
            bg=CARD,
            fg=TEXT,
            selectcolor=PANEL,
            activebackground=CARD,
            activeforeground=TEXT,
        ).pack(side=tk.LEFT)
        ttk.Combobox(
            rating_row,
            textvariable=self.var_min_catch_rating,
            values=("B", "B+", "A", "A+", "S", "S+"),
            state="readonly",
            width=5,
        ).pack(side=tk.LEFT, padx=(6, 8))
        tk.Label(
            rating_row,
            text="(e.g. A catches A, A+, S, S+; auto-detects badge from Enemy Name)",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT)

        # Control buttons
        ctrl = ttk.Frame(self.tab_hunt, style="Panel.TFrame")
        ctrl.pack(fill=tk.X, pady=(0, 8))
        self.btn_start = ttk.Button(ctrl, text="▶  Start Bot", style="Accent.TButton", command=self._start_bot)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_pause = ttk.Button(ctrl, text="⏸  Pause / Resume (F7)", command=self._pause_bot)
        self.btn_pause.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_stop = ttk.Button(ctrl, text="■  Stop (F8)", style="Danger.TButton", command=self._stop_bot)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(ctrl, text="Save Config", command=self._save_from_ui).pack(side=tk.RIGHT)
        ttk.Button(ctrl, text="Open Log", command=self._open_log_file).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(ctrl, text="Open Captures", command=lambda: self._open_folder(CAPTURES_DIR)).pack(side=tk.RIGHT, padx=(0, 6))

        # Stats strip
        stats_bar = tk.Frame(self.tab_hunt, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=6)
        stats_bar.pack(fill=tk.X, pady=(0, 8))
        tk.Label(stats_bar, textvariable=self.var_stats_line, bg=CARD, fg=TEXT, font=("Consolas", 9)).pack(anchor=tk.W)

        # Log viewer
        log_frame = tk.Frame(self.tab_hunt, bg=PANEL)
        log_frame.pack(fill=tk.BOTH, expand=True)
        tk.Label(log_frame, text="Activity Log", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor=tk.W, pady=(0, 3))

        self.txt_log = tk.Text(
            log_frame,
            bg="#0c1018",
            fg=TEXT,
            font=("Consolas", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
            wrap=tk.WORD,
        )
        scroll = ttk.Scrollbar(log_frame, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.txt_log.tag_configure("INFO", foreground="#cbd5e1")
        self.txt_log.tag_configure("WARN", foreground="#fbbf24")
        self.txt_log.tag_configure("ERROR", foreground="#f87171")
        self.txt_log.tag_configure("SUCCESS", foreground="#4ade80")

    # ------------------------------------------------------------------ Tab 2: Calibrate UI
    def _build_calibration_tab(self) -> None:
        # Scrollable canvas inside tab so all buttons remain easy to reach
        canvas = tk.Canvas(self.tab_cal, bg=PANEL, highlightthickness=0)
        vsb = ttk.Scrollbar(self.tab_cal, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas, style="Panel.TFrame")
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor=tk.NW, width=855)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(
            inner,
            text="Keep the Miscrits window visible (not minimized) before clicking Pick / Capture. This window hides briefly during selection.",
            style="Muted.TLabel",
            wraplength=820,
        ).pack(anchor=tk.W, pady=(0, 8))

        self.cal_labels: dict[str, tk.Label] = {}

        # Section A: Search spots
        sec_spots = self._make_section(inner, "1. Search Spots (Overworld Map Objects)")
        row_sp = tk.Frame(sec_spots, bg=CARD)
        row_sp.pack(fill=tk.X, pady=2)
        tk.Label(row_sp, text="Spots configured:", bg=CARD, fg=TEXT, width=20, anchor=tk.W).pack(side=tk.LEFT)
        self.lbl_spots = tk.Label(row_sp, text="", bg=CARD, fg=ACCENT, anchor=tk.W, wraplength=400, justify=tk.LEFT)
        self.lbl_spots.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row_sp, text="+ Add Spot", command=self._add_search_spot).pack(side=tk.LEFT, padx=(6, 4))
        ttk.Button(row_sp, text="Test Click #1", command=self._test_click_spot1).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(row_sp, text="Clear", command=self._clear_search_spots).pack(side=tk.LEFT)

        # Section B: Click Points
        sec_pts = self._make_section(inner, "2. Battle & UI Click Points")
        point_defs = [
            ("weak_attack_btn", "Weak Attack Button", "Click a low-damage move used to weaken rare Miscrits"),
            ("main_attack_btn", "Main Attack Button", "Click your strong move (only used in Defeat mode)"),
            ("capture_btn", "Capture Button / Book", "Click the Capture / Miscrit Book icon in battle"),
            ("capture_confirm_btn", "Capture Confirm (opt.)", "Optional second click if a popup opens when capturing"),
            ("flee_btn", "Flee / Run Button", "Click the Flee / Run icon in battle"),
            ("flee_confirm_btn", "Flee Confirm ('Yes')", "Click the 'Yes' button on the 'Are you sure you want to flee?' popup"),
            ("keep_btn", "Keep Button (Captured!)", "Click the green 'Keep' button on the 'Captured!' popup"),
            ("continue_btn", "Continue Button", "Click the Continue/Close button on the post-battle popup"),
            ("dismiss_popup_btn", "Popup OK / Close (opt.)", "Click OK on 'Nothing found' / loot popups (NOT Release dialog!)"),
            ("heal_btn", "Heal Button (opt.)", "Optional heal button if Player HP drops below threshold"),
        ]
        for attr, title, prompt in point_defs:
            self._add_point_row(sec_pts, attr, title, prompt)

        # Section C: Inspection Regions
        sec_reg = self._make_section(inner, "3. Screen Reading Regions (Drag a Rectangle)")
        region_defs = [
            ("enemy_name_region", "Enemy Name (OCR)", "Drag tightly around the wild Miscrit's name text"),
            ("enemy_hp_region", "Enemy HP Bar", "Drag tightly inside the wild Miscrit's colored HP bar"),
            ("enemy_rating_region", "Enemy Rating Badge (opt.)", "Drag tightly around the A/A+/S/S+ badge on portrait corner (auto-located from Enemy Name if unset)"),
            ("catch_chance_region", "Catch Chance % (opt.)", "Drag tightly around the 'XX%' pill right below Capture! (optional — auto-detected if unset)"),
            ("player_hp_region", "Player HP Bar (opt.)", "Drag tightly inside your Miscrit's colored HP bar"),
            ("battle_indicator_region", "Battle Check Area (opt.)", "Optional box where battle_indicator.png appears"),
        ]
        for attr, title, prompt in region_defs:
            self._add_region_row(sec_reg, attr, title, prompt)

        # Section D: Template Images
        sec_tpl = self._make_section(inner, "4. Visual Templates (Drag a Tight Crop Around Buttons / Sprites)")
        tpl_defs = [
            ("template_search_object", "search_object.png", "Recommended! Crop the searchable object (bush/crate/barrel) so bot tracks it even if camera moves"),
            ("template_battle", "battle_indicator.png", "Optional: crop ONLY a small unique icon (NOT the whole screen!)"),
            ("template_capture", "capture_btn.png", "Crop ONLY the orange 'Capture!' bar (exclude the % underneath!)"),
            ("template_capture_confirm", "capture_confirm.png", "Optional: crop a pre-capture confirm button (NOT the Captured! screen)"),
            ("template_flee", "flee_btn.png", "Crop ONLY the small Flee / Run icon"),
            ("template_flee_confirm", "flee_confirm.png", "Crop ONLY the 'Yes' button on the Flee confirmation popup"),
            ("template_your_turn", "your_turn.png", "Optional: crop 'It's your turn!' in battle (button brightness check also active)"),
            ("template_keep", "keep_btn.png", "Crop ONLY the green 'Keep' button on the 'Captured!' popup"),
            ("template_continue", "continue_btn.png", "Crop ONLY the Continue button on the post-battle popup"),
            ("template_new_miscrit_close", "new_miscrit_close.png", "Optional: crop OK / Continue / X on the 'New Miscrit!' popup after catching a new species"),
            ("template_popup_ok", "popup_ok.png", "Optional: crop OK/Close on loot popups (NOT the Release dialog!)"),
        ]
        for attr, fname, prompt in tpl_defs:
            self._add_template_row(sec_tpl, attr, fname, prompt)

        tgt_row = tk.Frame(sec_tpl, bg=CARD)
        tgt_row.pack(fill=tk.X, pady=(8, 2))
        tk.Label(tgt_row, text="Target Miscrit Images:", bg=CARD, fg=ACCENT, font=("Segoe UI", 9, "bold"), width=24, anchor=tk.W).pack(side=tk.LEFT)
        self.lbl_target_tpl_list = tk.Label(tgt_row, text="", bg=CARD, fg=MUTED, anchor=tk.W, wraplength=350, justify=tk.LEFT)
        self.lbl_target_tpl_list.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(tgt_row, text="+ Capture Target", command=self._capture_target_template).pack(side=tk.LEFT, padx=(6, 4))
        ttk.Button(tgt_row, text="Open Folder", command=lambda: self._open_folder(TARGET_TEMPLATES_DIR)).pack(side=tk.LEFT)

        # Section E: Auto-Train Teammates
        sec_train = self._make_section(inner, "5. Auto-Train Teammates (Optional — Platinum-Safe)")
        tk.Checkbutton(
            sec_train,
            text="Enable Auto-Train on Overworld (only clicks free train_action.png template, never Platinum/Rebonus)",
            variable=self.var_auto_train,
            bg=CARD,
            fg=TEXT,
            selectcolor=PANEL,
            activebackground=CARD,
            activeforeground=TEXT,
        ).pack(anchor=tk.W, pady=(0, 4))

        mode_row = tk.Frame(sec_train, bg=CARD)
        mode_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(mode_row, text="Detect Ready Via:", bg=CARD, fg=MUTED).pack(side=tk.LEFT, padx=(0, 8))
        for m_lbl, m_val in [
            ("Post-Battle Continue (Recommended)", "post_battle"),
            ("HUD Train Button (Color-checked)", "hud_button"),
            ("Every N Battles", "periodic"),
            ("Any", "any"),
        ]:
            tk.Radiobutton(
                mode_row, text=m_lbl, variable=self.var_train_mode, value=m_val,
                bg=CARD, fg=TEXT, selectcolor=PANEL, activebackground=CARD, activeforeground=TEXT,
            ).pack(side=tk.LEFT, padx=(0, 10))

        row_pb = tk.Frame(sec_train, bg=CARD)
        row_pb.pack(fill=tk.X, pady=2)
        tk.Label(row_pb, text="Post-Battle Check Area(s):", bg=CARD, fg=TEXT, width=24, anchor=tk.W).pack(side=tk.LEFT)
        self.lbl_pb_regions = tk.Label(row_pb, text="", bg=CARD, fg=ACCENT, anchor=tk.W, wraplength=380, justify=tk.LEFT)
        self.lbl_pb_regions.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row_pb, text="+ Add Region", command=self._add_pb_region).pack(side=tk.LEFT, padx=(6, 4))
        ttk.Button(row_pb, text="Clear", command=self._clear_pb_regions).pack(side=tk.LEFT)

        self._add_point_row(sec_train, "train_btn", "Train Button (Top HUD)", "Click the blue 'Train' button next to 'My Miscrits'")
        row_ts = tk.Frame(sec_train, bg=CARD)
        row_ts.pack(fill=tk.X, pady=2)
        tk.Label(row_ts, text="Trainee Slots (in Train UI):", bg=CARD, fg=TEXT, width=24, anchor=tk.W).pack(side=tk.LEFT)
        self.lbl_train_slots = tk.Label(row_ts, text="", bg=CARD, fg=ACCENT, anchor=tk.W, wraplength=380, justify=tk.LEFT)
        self.lbl_train_slots.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row_ts, text="+ Add Slot", command=self._add_train_slot).pack(side=tk.LEFT, padx=(6, 4))
        ttk.Button(row_ts, text="Clear", command=self._clear_train_slots).pack(side=tk.LEFT)
        self._add_point_row(sec_train, "train_close_btn", "Train Close ('X') Button", "Click the 'X' close button on the Train screen")

        train_tpl_defs = [
            ("template_post_battle_ready", "post_battle_ready.png", "Recommended: crop the static Ready/Level-Up badge on the Continue popup"),
            ("template_train_ready", "train_ready.png", "Optional (color-checked): crop the glowing 'Train' button when ready"),
            ("template_train_action", "train_action.png", "REQUIRED: crop ONLY the free Train/Level-Up button (NOT Platinum/Rebonus!)"),
            ("template_train_ok", "train_ok.png", "Crop OK / Continue button on the Level-Up stats popup"),
            ("template_train_move_ok", "train_move_ok.png", "Optional: crop Continue on the New Ability / Evolution popup (OCR fallback also active)"),
            ("template_train_close", "train_close.png", "Optional: crop the 'X' close button on the Train modal"),
        ]
        for attr, fname, prompt in train_tpl_defs:
            self._add_template_row(sec_train, attr, fname, prompt)

    def _make_section(self, parent: ttk.Frame, title: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=8)
        outer.pack(fill=tk.X, pady=(0, 10))
        tk.Label(outer, text=title, bg=CARD, fg=ACCENT, font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(0, 6))
        return outer

    def _add_point_row(self, parent: tk.Frame, attr: str, title: str, prompt: str) -> None:
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill=tk.X, pady=2)
        tk.Label(row, text=title, bg=CARD, fg=TEXT, width=24, anchor=tk.W).pack(side=tk.LEFT)
        lbl = tk.Label(row, text="", bg=CARD, fg=MUTED, font=("Consolas", 8), width=24, anchor=tk.W)
        lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.cal_labels[attr] = lbl
        ttk.Button(row, text="Pick Point", command=lambda a=attr, p=prompt: self._pick_point(a, p)).pack(side=tk.LEFT, padx=(4, 4))
        ttk.Button(row, text="Clear", command=lambda a=attr: self._clear_attr(a)).pack(side=tk.LEFT)

    def _add_region_row(self, parent: tk.Frame, attr: str, title: str, prompt: str) -> None:
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill=tk.X, pady=2)
        tk.Label(row, text=title, bg=CARD, fg=TEXT, width=24, anchor=tk.W).pack(side=tk.LEFT)
        lbl = tk.Label(row, text="", bg=CARD, fg=MUTED, font=("Consolas", 8), width=24, anchor=tk.W)
        lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.cal_labels[attr] = lbl
        ttk.Button(row, text="Drag Region", command=lambda a=attr, p=prompt: self._pick_region(a, p)).pack(side=tk.LEFT, padx=(4, 4))
        ttk.Button(row, text="Clear", command=lambda a=attr: self._clear_attr(a)).pack(side=tk.LEFT)

    def _add_template_row(self, parent: tk.Frame, attr: str, fname: str, prompt: str) -> None:
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill=tk.X, pady=2)
        tk.Label(row, text=fname, bg=CARD, fg=TEXT, width=24, anchor=tk.W).pack(side=tk.LEFT)
        lbl = tk.Label(row, text="", bg=CARD, fg=MUTED, font=("Segoe UI", 8), width=24, anchor=tk.W)
        lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.cal_labels[f"tpl:{attr}"] = lbl
        ttk.Button(row, text="Capture Crop", command=lambda f=fname, p=prompt: self._capture_ui_template(f, p)).pack(side=tk.LEFT, padx=(4, 4))
        ttk.Button(row, text="Delete", command=lambda f=fname: self._delete_ui_template(f)).pack(side=tk.LEFT)

    # ------------------------------------------------------------------ Tab 3: Settings
    def _build_settings_tab(self) -> None:
        # Keep Save Settings / Open Templates Folder pinned at the bottom so they are always visible.
        btn_row = ttk.Frame(self.tab_settings, style="Panel.TFrame")
        btn_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        ttk.Button(btn_row, text="Save Settings", style="Accent.TButton", command=self._save_from_ui).pack(side=tk.LEFT)
        ttk.Button(btn_row, text="Open Templates Folder", command=lambda: self._open_folder(TEMPLATES_DIR)).pack(side=tk.LEFT, padx=(8, 0))

        scroll_host = ttk.Frame(self.tab_settings, style="Panel.TFrame")
        scroll_host.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(scroll_host, bg=PANEL, highlightthickness=0)
        vsb = ttk.Scrollbar(scroll_host, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas, style="Panel.TFrame")
        win_id = canvas.create_window((0, 0), window=inner, anchor=tk.NW)

        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        def _on_mousewheel(event: tk.Event) -> None:
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_wheel(_e: tk.Event) -> None:
            canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def _unbind_wheel(_e: tk.Event) -> None:
            canvas.unbind_all("<MouseWheel>")

        canvas.bind("<Enter>", _bind_wheel)
        canvas.bind("<Leave>", _unbind_wheel)

        grid = tk.Frame(inner, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=12)
        grid.pack(fill=tk.X, pady=(0, 10))

        fields = [
            ("Search cooldown (sec):", self.var_cooldown, 1.0, 120.0, 1.0),
            ("Encounter wait timeout (sec):", self.var_enc_timeout, 1.0, 20.0, 0.5),
            ("Post-click delay (sec):", self.var_post_click, 0.1, 5.0, 0.1),
            ("Attack turn delay (sec):", self.var_turn_delay, 0.5, 10.0, 0.2),
            ("Capture animation delay (sec):", self.var_cap_delay, 0.5, 10.0, 0.2),
            ("Popup dismiss delay (sec):", self.var_popup_delay, 0.2, 6.0, 0.2),
            ("Target catch chance (%):", self.var_target_catch, 20.0, 100.0, 5.0),
            ("Damage safety multiplier:", self.var_dmg_mult, 1.0, 2.5, 0.05),
            ("Weak attack est. dmg (% HP):", self.var_weak_est_dmg, 2.0, 60.0, 2.0),
            ("HP survival floor (%):", self.var_hp_floor, 0.0, 30.0, 1.0),
            ("Fallback capture HP (%):", self.var_cap_hp, 1.0, 100.0, 5.0),
            ("Max weak attacks:", self.var_max_weak, 0, 25, 1),
            ("Max capture tries (Retry only):", self.var_max_cap, 1, 10, 1),
            ("Max flee attempts:", self.var_max_flee, 1, 15, 1),
            ("Max defeat turns:", self.var_max_defeat, 1, 40, 1),
            ("OCR fuzzy match threshold:", self.var_fuzzy, 0.4, 1.0, 0.02),
            ("UI template match threshold:", self.var_tpl_thresh, 0.5, 0.99, 0.02),
            ("Target template threshold:", self.var_target_tpl_thresh, 0.5, 0.99, 0.02),
            ("Search object threshold:", self.var_search_obj_thresh, 0.4, 0.95, 0.02),
            ("Heal below Player HP % (0=off):", self.var_heal_hp, 0.0, 95.0, 5.0),
            ("Stop after catching N (0=inf):", self.var_stop_after, 0, 999, 1),
            ("Check Train every N battles (0=badge):", self.var_train_every_n, 0, 50, 1),
            ("Max level-ups per slot:", self.var_max_trains_slot, 1, 20, 1),
            ("Train-ready badge threshold:", self.var_train_ready_thresh, 0.7, 0.99, 0.01),
            ("Train-ready max color diff:", self.var_train_color_diff, 3.0, 50.0, 1.0),
            ("Tesseract OCR PSM (7=line):", self.var_ocr_psm, 6, 13, 1),
        ]

        for i, (label, var, lo, hi, step) in enumerate(fields):
            r = i // 2
            c = (i % 2) * 2
            tk.Label(grid, text=label, bg=CARD, fg=TEXT, anchor=tk.W).grid(row=r, column=c, sticky="w", padx=(0, 8), pady=4)
            ttk.Spinbox(grid, textvariable=var, from_=lo, to=hi, increment=step, width=10).grid(
                row=r, column=c + 1, sticky="w", padx=(0, 24), pady=4
            )

        fail_row = tk.Frame(grid, bg=CARD)
        fail_row.grid(row=(len(fields) + 1) // 2, column=0, columnspan=4, sticky="w", pady=(8, 2))
        tk.Label(fail_row, text="If free capture fails:", bg=CARD, fg=ACCENT, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 8))
        for label, val in [
            ("Pause & Alert (0 Plats)", "pause"),
            ("Flee (0 Plats)", "flee"),
            ("Retry (costs Plats!)", "retry"),
        ]:
            tk.Radiobutton(
                fail_row, text=label, variable=self.var_on_cap_fail, value=val,
                bg=CARD, fg=TEXT, selectcolor=PANEL, activebackground=CARD, activeforeground=TEXT,
            ).pack(side=tk.LEFT, padx=(0, 12))

        opts = tk.Frame(inner, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
        opts.pack(fill=tk.X, pady=(0, 6))
        checks = [
            ("Use Weak Attack before capturing", self.var_use_weak),
            ("Pause & alert if enemy name is unreadable (prevents fleeing a rare!)", self.var_pause_unreadable),
            ("Play sound alerts on target found / caught / pause", self.var_sound),
            ("Save screenshots of targets & catches in captures/", self.var_screenshots),
            ("Background Mode: capture covered window & send clicks without moving cursor (do not minimize)", self.var_bg_mode),
            ("Bring game window to front on Start (Foreground mode only)", self.var_focus_start),
            ("Force invert OCR image (use if auto-invert struggles with dark text)", self.var_ocr_invert),
        ]
        for text, var in checks:
            tk.Checkbutton(
                opts, text=text, variable=var,
                bg=CARD, fg=TEXT, selectcolor=PANEL, activebackground=CARD, activeforeground=TEXT,
            ).pack(anchor=tk.W, pady=2)

    # ------------------------------------------------------------------ Tab 4: Vision Test
    def _build_vision_tab(self) -> None:
        top = ttk.Frame(self.tab_vision, style="Panel.TFrame")
        top.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(top, text="Capture & Analyze Current Screen", style="Accent.TButton", command=self._run_vision_test).pack(side=tk.LEFT)
        ttk.Label(
            top,
            text="Shows exactly what the bot sees: OCR name, HP %, battle detection, and template matches.",
            style="Muted.TLabel",
        ).pack(side=tk.LEFT, padx=(12, 0))

        self.txt_vision = tk.Text(
            self.tab_vision, height=8, bg="#0c1018", fg=TEXT, font=("Consolas", 9), relief=tk.FLAT, state=tk.DISABLED
        )
        self.txt_vision.pack(fill=tk.X, pady=(0, 8))

        preview_box = tk.Frame(self.tab_vision, bg="#0c1018", highlightbackground=BORDER, highlightthickness=1)
        preview_box.pack(fill=tk.BOTH, expand=True)
        self.lbl_preview = tk.Label(preview_box, text="Click 'Capture & Analyze Current Screen' to inspect.", bg="#0c1018", fg=MUTED)
        self.lbl_preview.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------ Helpers
    def _get_selected_window(self) -> Optional[WindowInfo]:
        title = self.var_window.get().strip()
        if not title:
            return None
        return find_window_by_title(title)

    def _refresh_windows(self) -> None:
        wins = list_windows()
        titles = [w.title for w in wins]
        self.combo_window["values"] = titles
        # Auto-select Miscrits window if open
        current = self.var_window.get().strip().lower()
        for t in titles:
            if "miscrits" in t.lower():
                if not current or "miscrits" not in current:
                    self.var_window.set(t)
                return

    def _parse_targets(self) -> List[str]:
        raw = self.txt_targets.get("1.0", tk.END)
        parts = []
        for line in raw.splitlines():
            for piece in line.split(","):
                name = piece.strip()
                if name:
                    parts.append(name)
        return parts

    def _sync_ui_to_config(self) -> BotConfig:
        self.cfg.window_title = self.var_window.get().strip()
        self.cfg.target_names = self._parse_targets()
        self.cfg.catch_all = bool(self.var_catch_all.get())
        self.cfg.catch_high_rating = bool(self.var_catch_high_rating.get())
        self.cfg.min_catch_rating = self.var_min_catch_rating.get().strip().upper() or "A"
        self.cfg.non_target_action = self.var_non_target.get()
        self.cfg.use_weak_attack = bool(self.var_use_weak.get())
        self.cfg.pause_on_unreadable_name = bool(self.var_pause_unreadable.get())
        self.cfg.sound_alerts = bool(self.var_sound.get())
        self.cfg.save_capture_screenshots = bool(self.var_screenshots.get())
        self.cfg.focus_window_on_start = bool(self.var_focus_start.get())
        self.cfg.background_mode = bool(self.var_bg_mode.get())
        self.cfg.ocr_invert = bool(self.var_ocr_invert.get())

        self.cfg.search_cooldown = float(self.var_cooldown.get())
        self.cfg.encounter_wait_timeout = float(self.var_enc_timeout.get())
        self.cfg.post_click_delay = float(self.var_post_click.get())
        self.cfg.turn_delay = float(self.var_turn_delay.get())
        self.cfg.capture_anim_delay = float(self.var_cap_delay.get())
        self.cfg.popup_delay = float(self.var_popup_delay.get())
        self.cfg.capture_hp_threshold = float(self.var_cap_hp.get())
        self.cfg.target_capture_chance = float(self.var_target_catch.get())
        self.cfg.damage_safety_multiplier = float(self.var_dmg_mult.get())
        self.cfg.hp_floor_pct = float(self.var_hp_floor.get())
        self.cfg.weak_attack_est_damage_pct = float(self.var_weak_est_dmg.get())
        self.cfg.on_capture_fail = self.var_on_cap_fail.get()
        self.cfg.max_weak_attacks = int(self.var_max_weak.get())
        self.cfg.max_capture_attempts = int(self.var_max_cap.get())
        self.cfg.max_flee_attempts = int(self.var_max_flee.get())
        self.cfg.max_defeat_turns = int(self.var_max_defeat.get())
        self.cfg.ocr_fuzzy_threshold = float(self.var_fuzzy.get())
        self.cfg.template_match_threshold = float(self.var_tpl_thresh.get())
        self.cfg.target_template_threshold = float(self.var_target_tpl_thresh.get())
        self.cfg.search_object_threshold = float(self.var_search_obj_thresh.get())
        self.cfg.heal_below_hp_pct = float(self.var_heal_hp.get())
        self.cfg.stop_after_catches = int(self.var_stop_after.get())
        self.cfg.ocr_psm = int(self.var_ocr_psm.get())
        self.cfg.auto_train_enabled = bool(self.var_auto_train.get())
        self.cfg.train_trigger_mode = self.var_train_mode.get()
        self.cfg.auto_train_every_n_battles = int(self.var_train_every_n.get())
        self.cfg.max_trains_per_slot = int(self.var_max_trains_slot.get())
        self.cfg.train_ready_threshold = float(self.var_train_ready_thresh.get())
        self.cfg.train_ready_max_color_diff = float(self.var_train_color_diff.get())
        return self.cfg

    def _save_from_ui(self) -> None:
        self._sync_ui_to_config()
        save_config(self.cfg)
        self._append_log("INFO", "Saved configuration to bot_config.json.")

    def _refresh_calibration_labels(self) -> None:
        if self.cfg.search_spots:
            self.lbl_spots.configure(
                text=", ".join(f"#{i+1} {format_point(p)}" for i, p in enumerate(self.cfg.search_spots)),
                fg=ACCENT,
            )
        else:
            self.lbl_spots.configure(text="None set", fg=WARN)

        if self.cfg.train_slot_points:
            self.lbl_train_slots.configure(
                text=", ".join(f"#{i+1} {format_point(p)}" for i, p in enumerate(self.cfg.train_slot_points)),
                fg=ACCENT,
            )
        else:
            self.lbl_train_slots.configure(text="None set", fg=MUTED)

        if self.cfg.post_battle_ready_regions:
            self.lbl_pb_regions.configure(
                text=f"{len(self.cfg.post_battle_ready_regions)} region(s): "
                + ", ".join(f"#{i+1}({r[2]}x{r[3]})" for i, r in enumerate(self.cfg.post_battle_ready_regions)),
                fg=ACCENT,
            )
        else:
            self.lbl_pb_regions.configure(text="Full popup (add 1 whole box or 1 per slot)", fg=MUTED)

        for attr, lbl in self.cal_labels.items():
            if attr.startswith("tpl:"):
                cfg_attr = attr.split(":", 1)[1]
                fname = getattr(self.cfg, cfg_attr)
                if self.cfg.has_template(fname):
                    tpl_img = cv2.imread(self.cfg.template_path(fname))
                    if tpl_img is not None and (tpl_img.shape[0] > 350 or tpl_img.shape[1] > 350):
                        lbl.configure(text=f"Too large ({tpl_img.shape[1]}x{tpl_img.shape[0]}) — re-crop!", fg=WARN)
                    else:
                        sz = f" ({tpl_img.shape[1]}x{tpl_img.shape[0]})" if tpl_img is not None else ""
                        lbl.configure(text=f"Captured ✓{sz}", fg=SUCCESS)
                else:
                    lbl.configure(text="Not captured", fg=MUTED)
            else:
                val = getattr(self.cfg, attr)
                if attr.endswith("_region"):
                    lbl.configure(text=format_region(val), fg=ACCENT if val else MUTED)
                else:
                    lbl.configure(text=format_point(val), fg=ACCENT if val else MUTED)

    def _refresh_target_templates_label(self) -> None:
        paths = self.cfg.list_target_templates()
        names = [os.path.basename(p) for p in paths]
        if names:
            self.lbl_target_tpl_list.configure(text=", ".join(names), fg=ACCENT)
            self.lbl_target_tpl_count.configure(text=f"Target templates: {len(names)}")
        else:
            self.lbl_target_tpl_list.configure(text="None (using OCR names or Catch All)", fg=MUTED)
            self.lbl_target_tpl_count.configure(text="Target templates: 0")

    def _with_hidden_gui(self, action: Callable[[], None]) -> None:
        self.root.withdraw()
        self.root.update()
        self.root.after(220, lambda: self._run_overlay_action(action))

    def _run_overlay_action(self, action: Callable[[], None]) -> None:
        try:
            action()
        finally:
            self.root.after(50, self._maybe_restore_gui)

    def _maybe_restore_gui(self) -> None:
        # Keep hidden while an overlay child window is active; restore once closed
        has_overlay = any(isinstance(w, (PointPickerOverlay, RegionPickerOverlay)) for w in self.root.winfo_children())
        if has_overlay:
            self.root.after(120, self._maybe_restore_gui)
        else:
            self.root.deiconify()
            self.root.lift()

    def _add_search_spot(self) -> None:
        win = self._get_selected_window()

        def _launch() -> None:
            def _picked(x: int, y: int) -> None:
                self.cfg.search_spots.append([x, y])
                save_config(self.cfg)
                self._refresh_calibration_labels()
                self._append_log("INFO", f"Added Search Spot #{len(self.cfg.search_spots)} at ({x}, {y}).")

            PointPickerOverlay(self.root, "Click the map object to search", win, _picked)

        self._with_hidden_gui(_launch)

    def _clear_search_spots(self) -> None:
        self.cfg.search_spots.clear()
        save_config(self.cfg)
        self._refresh_calibration_labels()

    def _add_train_slot(self) -> None:
        win = self._get_selected_window()

        def _launch() -> None:
            def _picked(x: int, y: int) -> None:
                self.cfg.train_slot_points.append([x, y])
                save_config(self.cfg)
                self._refresh_calibration_labels()
                self._append_log("INFO", f"Added Trainee Slot #{len(self.cfg.train_slot_points)} at ({x}, {y}).")

            PointPickerOverlay(self.root, "Click a low-level trainee slot inside the Train screen", win, _picked)

        self._with_hidden_gui(_launch)

    def _clear_train_slots(self) -> None:
        self.cfg.train_slot_points.clear()
        save_config(self.cfg)
        self._refresh_calibration_labels()

    def _add_pb_region(self) -> None:
        win = self._get_selected_window()

        def _launch() -> None:
            def _picked(reg: Tuple[int, int, int, int], _crop: object) -> None:
                self.cfg.post_battle_ready_regions.append(list(reg))
                save_config(self.cfg)
                self._refresh_calibration_labels()
                self._append_log(
                    "INFO",
                    f"Added Post-Battle Check Region #{len(self.cfg.post_battle_ready_regions)} = {format_region(list(reg))}.",
                )

            RegionPickerOverlay(
                self.root,
                "Drag 1 whole area around all trainees OR 1 box around a single trainee row on the Continue popup",
                win,
                _picked,
            )

        self._with_hidden_gui(_launch)

    def _clear_pb_regions(self) -> None:
        self.cfg.post_battle_ready_regions.clear()
        save_config(self.cfg)
        self._refresh_calibration_labels()

    def _test_click_spot1(self) -> None:
        win = self._get_selected_window()
        if self.cfg.window_title.strip() and win is None:
            messagebox.showwarning("Window Not Found", f"Could not find '{self.cfg.window_title}'.")
            return
        use_bg = bool(self.var_bg_mode.get()) and win is not None
        spot = self.cfg.search_spots[0] if self.cfg.search_spots else None
        click_label = "Search Spot #1"

        # When search_object.png is configured, test clicking the LIVE template match
        # (which tracks the scrolling camera and matches what the bot actually clicks!).
        if self.cfg.has_template(self.cfg.template_search_object):
            img = None
            if use_bg:
                img, _ = capture_window(win, background=True)
            else:
                self.root.withdraw()
                self.root.update()
                time.sleep(0.18)
                try:
                    img, _ = capture_window(win, background=False)
                finally:
                    self.root.deiconify()
                    self.root.lift()
            if img is not None:
                cfg = self._sync_ui_to_config()
                analysis = analyze_screen(img, cfg)
                so = analysis.template_scores.get("search_object")
                if so and so.found:
                    spot = [so.x, so.y]
                    click_label = f"{so.name} (score={so.score:.2f})"
                else:
                    score_txt = f"{so.score:.2f}" if so else "n/a"
                    self._append_log(
                        "WARN",
                        f"search_object.png not matched on live screen (best={score_txt}); "
                        f"cannot test template click (avoiding stale fixed spot).",
                    )
                    messagebox.showwarning(
                        "Search Object Not Found",
                        f"search_object.png was not found (best score {score_txt}).\n"
                        "Check Vision Test to see why before clicking.",
                    )
                    return

        if spot is None:
            messagebox.showinfo("No Search Spot", "Add a Search Spot or capture search_object.png first.")
            return

        if use_bg and win is not None:
            ok = click_window_background(win.hwnd, spot[0], spot[1], hover_delay=0.18, hold_delay=0.12)
            self._append_log(
                "INFO" if ok else "WARN",
                f"[BG] Test clicked {click_label} rel=({spot[0]}, {spot[1]}) hwnd={win.hwnd} ok={ok}.",
            )
            return
        import pyautogui
        from win_utils import focus_window
        ox = win.left if win else 0
        oy = win.top if win else 0
        sx, sy = int(ox + spot[0]), int(oy + spot[1])
        self.root.withdraw()
        self.root.update()
        time.sleep(0.2)
        try:
            if win:
                focus_window(win.hwnd)
                time.sleep(0.25)
            pyautogui.moveTo(sx, sy, duration=0.15)
            time.sleep(0.18)
            pyautogui.mouseDown(sx, sy, button="left")
            time.sleep(0.12)
            pyautogui.mouseUp(sx, sy, button="left")
            self._append_log("INFO", f"Test clicked {click_label} rel=({spot[0]}, {spot[1]}) screen=({sx}, {sy}).")
        finally:
            time.sleep(0.25)
            self.root.deiconify()
            self.root.lift()

    def _pick_point(self, attr: str, prompt: str) -> None:
        win = self._get_selected_window()

        def _launch() -> None:
            def _picked(x: int, y: int) -> None:
                setattr(self.cfg, attr, [x, y])
                save_config(self.cfg)
                self._refresh_calibration_labels()
                self._append_log("INFO", f"Set {attr} = ({x}, {y}).")

            PointPickerOverlay(self.root, prompt, win, _picked)

        self._with_hidden_gui(_launch)

    def _pick_region(self, attr: str, prompt: str) -> None:
        win = self._get_selected_window()

        def _launch() -> None:
            def _picked(reg: Tuple[int, int, int, int], _crop: object) -> None:
                setattr(self.cfg, attr, list(reg))
                save_config(self.cfg)
                self._refresh_calibration_labels()
                self._append_log("INFO", f"Set {attr} = {format_region(list(reg))}.")

            RegionPickerOverlay(self.root, prompt, win, _picked)

        self._with_hidden_gui(_launch)

    def _clear_attr(self, attr: str) -> None:
        setattr(self.cfg, attr, None)
        save_config(self.cfg)
        self._refresh_calibration_labels()

    def _capture_ui_template(self, fname: str, prompt: str) -> None:
        win = self._get_selected_window()

        def _launch() -> None:
            def _picked(_reg: Tuple[int, int, int, int], crop: object) -> None:
                ensure_dirs()
                out_path = os.path.join(TEMPLATES_DIR, fname)
                cv2.imwrite(out_path, crop)  # type: ignore[arg-type]
                self._refresh_calibration_labels()
                self._append_log("SUCCESS", f"Saved template templates/{fname}.")

            RegionPickerOverlay(self.root, prompt, win, _picked)

        self._with_hidden_gui(_launch)

    def _delete_ui_template(self, fname: str) -> None:
        path = os.path.join(TEMPLATES_DIR, fname)
        if os.path.isfile(path):
            os.remove(path)
            self._refresh_calibration_labels()
            self._append_log("INFO", f"Deleted template templates/{fname}.")

    def _capture_target_template(self) -> None:
        name = simpledialog.askstring("Target Template Name", "Enter Miscrit name for this template (e.g. woolly):", parent=self.root)
        if not name:
            return
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip().lower()).strip("_")
        if not safe:
            return
        win = self._get_selected_window()

        def _launch() -> None:
            def _picked(_reg: Tuple[int, int, int, int], crop: object) -> None:
                ensure_dirs()
                out_path = os.path.join(TARGET_TEMPLATES_DIR, f"{safe}.png")
                cv2.imwrite(out_path, crop)  # type: ignore[arg-type]
                self._refresh_target_templates_label()
                self._append_log("SUCCESS", f"Saved target template templates/targets/{safe}.png.")

            RegionPickerOverlay(self.root, f"Drag tightly around '{safe}' sprite or nameplate", win, _picked)

        self._with_hidden_gui(_launch)

    def _run_vision_test(self) -> None:
        cfg = self._sync_ui_to_config()
        win = self._get_selected_window()
        if cfg.window_title.strip() and win is None:
            messagebox.showwarning("Window Not Found", f"Could not find a visible window matching '{cfg.window_title}'.")
            return
        if cfg.background_mode and win is not None:
            img, _origin = capture_window(win, background=True)
            if img is None:
                messagebox.showwarning(
                    "Background Capture Failed",
                    "Could not capture Miscrits in the background. Make sure it is NOT minimized to the taskbar.",
                )
                return
        else:
            self.root.withdraw()
            self.root.update()
            time.sleep(0.18)
            try:
                img, _origin = capture_window(win, background=False)
            finally:
                self.root.deiconify()
                self.root.lift()
            if img is None:
                messagebox.showwarning("Capture Failed", "Could not capture the target window.")
                return

        analysis = analyze_screen(img, cfg)
        hp_line = "Not set"
        if analysis.enemy_hp_cur is not None and analysis.enemy_hp_max is not None:
            hp_line = f"{analysis.enemy_hp_cur}/{analysis.enemy_hp_max} ({analysis.enemy_hp_pct:.1f}%)"
        elif analysis.enemy_hp_pct is not None:
            hp_line = f"{analysis.enemy_hp_pct:.1f}% (bar)"
        lines = [
            f"Window: {win.title if win else 'Primary Screen'} ({img.shape[1]}x{img.shape[0]})",
            f"In Battle: {analysis.in_battle} ({analysis.battle_reason})  |  Your Turn Ready: {analysis.is_your_turn}",
            f"Enemy Name OCR (raw): '{analysis.enemy_name}'  |  (cleaned): '{analysis.enemy_name_cleaned}'  |  Rating: {analysis.enemy_rating or 'Not detected'}",
            f"Enemy HP: {hp_line}  |  Catch Chance: {f'{analysis.catch_chance_pct:.0f}%' if analysis.catch_chance_pct is not None else 'Not visible'}",
            f"Player HP: {f'{analysis.player_hp_pct:.1f}%' if analysis.player_hp_pct is not None else 'Not set'}",
            f"Is Target: {analysis.is_target} ({analysis.target_match_reason})",
        ]
        if analysis.template_scores:
            scores = ", ".join(
                f"{k}={r.score:.2f}{'*' if r.found else ''}" for k, r in analysis.template_scores.items()
            )
            lines.append(f"Template Scores (*=matched): {scores}")
        else:
            lines.append("Template Scores: (no UI template images saved yet)")

        self.txt_vision.configure(state=tk.NORMAL)
        self.txt_vision.delete("1.0", tk.END)
        self.txt_vision.insert("1.0", "\n".join(lines))
        self.txt_vision.configure(state=tk.DISABLED)

        annotated = annotate_preview(img, cfg, analysis)
        rgb = annotated[:, :, ::-1]
        pil = Image.fromarray(rgb)
        max_w = max(480, self.lbl_preview.winfo_width() - 12)
        max_h = max(260, self.lbl_preview.winfo_height() - 12)
        pil.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        self._preview_tk = ImageTk.PhotoImage(pil)
        self.lbl_preview.configure(image=self._preview_tk, text="")

    def _start_bot(self) -> None:
        if self.bot.is_running:
            return
        cfg = self._sync_ui_to_config()
        save_config(cfg)
        self.bot.dry_run = bool(self.var_dry_run.get())
        issues = cfg.validate_for_run()
        if issues:
            messagebox.showwarning("Calibration Incomplete", "Fix these items before starting:\n\n• " + "\n• ".join(issues))
            return
        ok = self.bot.start(cfg)
        if ok:
            self.btn_start.configure(state=tk.DISABLED)

    def _pause_bot(self) -> None:
        if self.bot.is_running:
            self.bot.toggle_pause()

    def _stop_bot(self) -> None:
        if self.bot.is_running:
            self.bot.stop()

    def _open_folder(self, path: str) -> None:
        ensure_dirs()
        try:
            os.startfile(path)  # type: ignore[attr-defined]
        except Exception as exc:
            self._append_log("ERROR", f"Could not open folder: {exc}")

    def _open_log_file(self) -> None:
        if not os.path.isfile(LOG_PATH):
            messagebox.showinfo("No Log Yet", "Run the bot once and bot.log will be created here.")
            return
        try:
            os.startfile(LOG_PATH)  # type: ignore[attr-defined]
        except Exception as exc:
            self._append_log("ERROR", f"Could not open log file: {exc}")

    def _append_log(self, level: str, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, f"[{ts}] [{level}] {msg}\n", level)
        self.txt_log.see(tk.END)
        # Keep log bounded
        if int(self.txt_log.index("end-1c").split(".")[0]) > 500:
            self.txt_log.delete("1.0", "100.0")
        self.txt_log.configure(state=tk.DISABLED)

    def _poll_ui_queue(self) -> None:
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                lvl, msg = payload  # type: ignore[misc]
                self._append_log(lvl, msg)
            elif kind == "state":
                st = str(payload)
                self.var_state.set(st)
                if st == "IDLE":
                    self.btn_start.configure(state=tk.NORMAL)
                    self.lbl_state_badge.configure(fg=ACCENT)
                elif st == "PAUSED":
                    self.lbl_state_badge.configure(fg=WARN)
                elif "TARGET" in st or "CAPTURING" in st:
                    self.lbl_state_badge.configure(fg=SUCCESS)
                else:
                    self.lbl_state_badge.configure(fg=ACCENT)
            elif kind == "stats":
                s: BotStats = payload  # type: ignore[assignment]
                mins, secs = divmod(int(s.uptime_seconds), 60)
                hrs, mins = divmod(mins, 60)
                up = f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"
                self.var_stats_line.set(
                    f"Searches: {s.searches}  |  Encounters: {s.encounters}  |  Targets: {s.targets_found}  |  "
                    f"Caught: {s.caught}  |  Fled: {s.fled}  |  Defeated: {s.defeated}  |  Trained: {s.trained}  |  Uptime: {up}"
                )
        # Update uptime smoothly while running
        if self.bot.is_running:
            s = self.bot.stats
            mins, secs = divmod(int(s.uptime_seconds), 60)
            hrs, mins = divmod(mins, 60)
            up = f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"
            self.var_stats_line.set(
                f"Searches: {s.searches}  |  Encounters: {s.encounters}  |  Targets: {s.targets_found}  |  "
                f"Caught: {s.caught}  |  Fled: {s.fled}  |  Defeated: {s.defeated}  |  Trained: {s.trained}  |  Uptime: {up}"
            )
        self.root.after(120, self._poll_ui_queue)

    def _poll_hotkeys(self) -> None:
        f7 = is_key_down(VK_F7)
        f8 = is_key_down(VK_F8)
        if f7 and not self._last_f7 and self.bot.is_running:
            self.bot.toggle_pause()
        if f8 and not self._last_f8 and self.bot.is_running:
            self.bot.stop()
        self._last_f7 = f7
        self._last_f8 = f8
        self.root.after(60, self._poll_hotkeys)

    def _on_close(self) -> None:
        if self.bot.is_running:
            self.bot.stop()
        try:
            self._sync_ui_to_config()
            save_config(self.cfg)
        except Exception:
            pass
        self.root.destroy()


def launch_gui() -> None:
    root = tk.Tk()
    MiscritsBotGUI(root)
    root.mainloop()
