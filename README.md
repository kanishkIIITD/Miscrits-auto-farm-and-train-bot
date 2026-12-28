# Miscrits Hunt & Catch Bot

A screen-based desktop automation GUI for **Miscrits: World of Creatures** (Steam, Windows). It searches map objects, identifies wild encounters, weakens and captures rare targets using live HP + catch-chance math, flees or defeats non-targets, runs **completely in the background** without moving your mouse cursor, and automatically trains low-level teammates.

Built purely on **screenshots, OpenCV template matching, Tesseract OCR, and Win32 window messages**—no memory reading, packet tampering, or code injection.

> **Disclaimer:** Automating online games typically violates their Terms of Service and can risk account penalties or bans. This project is shared for educational/automation reference—use at your own discretion.

---

## Features

- **Background Mode (Godot `Engine` Compatible):**
  - Captures Miscrits behind other windows via Win32 `PrintWindow` (`PW_CLIENTONLY | PW_RENDERFULLCONTENT`) and sends clicks via `PostMessage` (`WM_MOUSEMOVE` / `WM_LBUTTONDOWN` / `WM_LBUTTONUP`) so your cursor stays free and the game never steals focus.
  - Leave Miscrits **open behind** your other windows (do **not** minimize to the taskbar).
- **Drift-Proof Object Search:**
  - Tracks your searchable map object visually (`templates/search_object.png`) even if the camera moves.
  - Uses automatic **core**, **lower-body**, **left/right edge**, and **base** sub-crops (reconstructing the full-template center) so searching keeps working when your character stands in front of the object or when templates include drifting smoke/glow.
  - Also supports fixed multi-spot coordinate cycling with per-spot cooldown tracking.
- **Smart Encounter Detection, Variant Safety & OCR:**
  - Waits until the battle intro slide-in finishes and your ability buttons brighten (`mean HSV V >= 175`) before reading the enemy name, HP, rating, or clicking—preventing wasted clicks on dimmed/locked buttons.
  - Re-checks the enemy name, rating, and target rules **every turn** in multi-enemy battles so a target appearing in slot 2+ is caught instead of defeated.
  - Matches **target template images** (`templates/targets/*.png`) first, then **Tesseract 5 OCR** (~2x clean grayscale) with variant-safe fuzzy matching (so base species like `Lavarilla` don't false-match `Light Lavarilla`).
  - **Opt-In High-Rating Auto-Catch:** Reads the enemy's rating badge (`B`, `B+`, `A`, `A+`, `S`, `S+`, etc.) from the bottom-left portrait corner (auto-located from `Enemy Name` or calibrated via `Enemy Rating Badge`) and captures any non-target meeting your chosen minimum rating (e.g. `≥ A` catches `A`, `A+`, `S`, `S+`).
  - Pauses and alerts if an enemy name is unreadable during a hunt so you never accidentally flee from a rare or legendary spawn.
- **EV & KO-Risk Smart Capture (Platinum-Safe):**
  - Reads exact `cur/max` HP (cross-checked against HSV bar fill %) and the live **`XX%`** catch-chance pill directly below `Capture!` (or from an optional calibrated region).
  - Tracks real damage dropped by each Weak Attack in the current battle and applies a configurable variance/crit safety multiplier:
    - Stops swinging immediately once `HP <= max(peak_dmg * safety_mult, mean + 2.5 * std) + hp_floor` (prevents accidental KOs on crits or super-effective hits).
    - Compares `EV(capture now)` vs `EV(attack once more)` using the observed catch-% gain per HP% lost.
  - **Defaults to 1 free capture attempt only** (`On free capture fail: Pause & Alert`), so the bot **never** accidentally spends Platinum on recaptures. You can also opt into `Flee (0 Plats)` or `Retry (costs Plats!)`.
- **Safe Flee & Defeat Handling:**
  - Confirms Miscrits' flee dialog (`flee_confirm.png` → `Yes`) and polls until battle fully exits before returning to search—avoiding accidental overworld clicks that walk your character away.
  - Supports **Defeat** mode for XP/Gold grinding alongside **Flee** mode for fast rare hunting.
- **Auto-Train Teammates (Opt-In, Platinum-Safe):**
  - Recommended **Post-Battle `Continue` trigger**: waits briefly for the XP bar animation to finish, then checks the static `READY TO TRAIN` indicator (`post_battle_ready.png`) inside either **1 whole region** (checks all trainee slots) or **per-slot regions** (only opens the exact slot(s) that leveled up).
  - Also supports color-verified `train_ready.png` HUD button detection and periodic `Every N Battles` checks, gated so it never reopens `Train` twice without a battle in between.
  - Clicks **only** color-verified, un-dimmed `train_action.png` (`TRAIN NOW`)—never blind coordinates, preventing accidental Platinum/Rebonus clicks or dimmed-button loops behind modals.
  - Drains chained popups (`Level-Up → Stats → Evolution → New Ability → Continue`) using `train_ok.png`, `train_move_ok.png`, `continue_btn.png`, and a strict OCR fallback (`Continue` / `OK` / `Awesome` / `Close` on light blue-gray bevel buttons).
- **GUI & Diagnostics:**
  - 4-tab dark-themed Tkinter app (`Hunt & Control`, `Calibrate UI`, `Settings`, `Vision Test`) with scrollable tabs and a pinned **Save Settings** bar.
  - One-click fullscreen calibration overlays, **Dry-Run** mode, **Test Click #1** (uses live `search_object.png` match when configured), live **Vision Test** annotated previews, sound alerts, timestamped screenshots in `captures/`, and rolling logs in `bot.log`.

---

## Requirements

- **Windows 10 / 11** (uses `pywin32`, `PrintWindow`, `PostMessage`, and `GetAsyncKeyState`)
- **Python 3.10+** (tested on Python 3.11)
- **Tesseract OCR** installed for Windows
  - Default install path detected automatically: `C:\Program Files\Tesseract-OCR\tesseract.exe`
  - Download installer (UB Mannheim builds) or install via winget:
    ```powershell
    winget install --id UB-Mannheim.TesseractOCR
    ```

### Python Dependencies

Install from [requirements.txt](requirements.txt):

```powershell
pip install -r requirements.txt
```

Packages: `numpy`, `opencv-python`, `pillow`, `PyAutoGUI`, `pytesseract`, `pywin32`.

---

## Quick Start

1. Open **Miscrits: World of Creatures** on Steam (keep it windowed or borderless fullscreen, **do not minimize**).
2. Double-click [run.bat](run.bat) or run:
   ```powershell
   python main.py
   ```
3. In **Hunt & Control**:
   - Click **Refresh** and select the `Miscrits` window.
   - Enter target Miscrit names (one per line or comma-separated), or check **Catch ALL wild Miscrits**.
   - Choose non-target action: **Flee** (fast rare hunting) or **Defeat** (XP/Gold grinding).
   - Check **Background Mode (no cursor move)** if you want to keep working in other apps.
4. Calibrate once in **Calibrate UI** (see below).
5. Verify in **Vision Test** → **Capture & Analyze Current Screen**, test once with **Dry-Run**, then uncheck Dry-Run and click **Start Bot**.

> **Note:** Coordinates and image crops are tied to your window size and in-game UI zoom scale. If you resize the game or change UI scale, re-calibrate those spots/templates. Close the bot before editing `bot_config.json` manually (the GUI saves on close).

---

## One-Time Calibration Guide

All coordinates are stored **relative to the game window's client area**, so dragging the window around won't break calibration.

### 1. Overworld Search
- Stand next to a distinct searchable object (bush, barrel, crate, water stream, etc.).
- Recommended: capture **`search_object.png`** (tight crop of the object itself, avoiding your character).
- Optional/fallback: click **+ Add Spot** to record fixed search spot(s) (click **Test Click #1** to verify Background Mode clicks register).

### 2. Battle UI (During a Wild Encounter)
- **Click points:** `Weak Attack Button` *(prefer a gentle, predictable chip move)*, `Main Attack Button` *(Defeat mode)*, `Capture Button / Book`, `Flee / Run Button`, `Flee Confirm ('Yes')`, `Keep Button (Captured!)`, `Continue Button`.
- **Drag regions:**
  - `Enemy Name (OCR)` — tightly around the enemy name (no portrait or level badge needed).
  - `Enemy HP Bar` — tightly inside the enemy HP bar (reads both `cur/max` and bar fill %).
  - `Catch Chance % (opt.)` — auto-detected right under the orange `Capture!` bar if left unset.
  - `Player HP Bar (opt.)` — enables low-HP capture/heal safety checks.
- **Templates** *(crop small, tight icons—never the full screen)*:
  - `capture_btn.png` — **only** the orange `Capture!` bar (exclude the `%` pill underneath).
  - `flee_btn.png` — the small Flee / Run icon.
  - `flee_confirm.png` — **only** the `Yes` button on the flee confirmation dialog.
  - `keep_btn.png` — **only** the green `Keep` button on the `Captured!` screen.
  - `continue_btn.png` — the `Continue` button on the post-battle summary screen.
  - *(Optional)* `your_turn.png` — the `It's your turn!` banner in battle (button-brightness detection is also active automatically).
  - *(Optional)* `new_miscrit_close.png` — OK / Continue / `X` on the `New Miscrit!` discovery popup after catching a new species (OCR `Continue`/`OK` fallback is also active automatically).
  - *(Optional)* **+ Capture Target** to save exact sprite/nameplate crops in `templates/targets/`.

> **Safety tip:** Do **not** capture the Release confirmation dialog (`Yes` / `No`) as `popup_ok.png`.

### 3. Auto-Train Teammates *(Optional)*
Open **Calibrate UI → 5. Auto-Train Teammates** when a trainee is ready to level up:
1. Pick **`Detect Ready Via`**: **Post-Battle Continue (Recommended)**.
2. On the post-battle `Continue` popup:
   - Capture **`post_battle_ready.png`** (the `READY TO TRAIN` XP bar text/badge).
   - Add **Post-Battle Check Area(s)**: either **1 whole box** covering all trainees, **or** 1 box per trainee slot (same order as `Trainee Slots` so only ready slots are opened).
3. Set **`Train Button (Top HUD)`**, open the Train screen, add each **`Trainee Slot`**, and set **`Train Close ('X') Button`** (+ optional `train_close.png`).
4. Capture **`train_action.png`** *(required — crop only the free `TRAIN NOW` button, never Platinum/Rebonus)*.
5. Capture **`train_ok.png`** (`Continue` on the Level-Up stats popup) and optionally **`train_move_ok.png`** (`Continue` on the New Ability / Evolution popup; OCR fallback also handles this automatically).
6. Check **Enable Auto-Train on Overworld** and click **Save Config**.

---

## Key Settings

| Setting | Default | Purpose |
| --- | --- | --- |
| `Target catch chance (%)` | `90` | Captures immediately once displayed catch `%` reaches this |
| `Damage safety multiplier` | `1.45` | Variance/crit buffer on peak observed Weak Attack damage |
| `Weak attack est. dmg (% HP)` | `22` | Initial damage estimate used only before the first hit lands |
| `HP survival floor (%)` | `5` | Extra survival HP buffer to avoid accidental KOs |
| `Max weak attacks` | `10` | Upper cap on chip attacks per encounter |
| `If free capture fails` | `Pause & Alert (0 Plats)` | Prevents spending Platinum automatically on recaptures |
| `Search cooldown (sec)` | `20` | Wait between searches on the same spot (`20` base / `10` Searcher trait) |
| `Search object threshold` | `0.62` | Match threshold for `search_object.png` (and occluded sub-crops) |
| `Train-ready max color diff` | `15` | Separates glowing `Train` button from regular blue button |
| `Stop after catching N` | `0` | `0` runs until manually stopped |

---

## Controls & Hotkeys

| Action | Control |
| --- | --- |
| Pause / Resume bot | `F7` |
| Stop bot immediately | `F8` |
| Emergency abort (Foreground mode) | Move mouse to top-left corner `(0, 0)` |
| Inspect logs & screenshots | **Open Log** (`bot.log`) / **Open Captures** (`captures/`) |

---

## Troubleshooting

- **Bot pauses with `Background capture returned empty`:** Miscrits is minimized to the taskbar. Restore it and leave it open behind other windows.
- **Wrong names or `Catch ?` in logs:** Check **Vision Test** while standing on a settled battle turn (`Your Turn Ready: True`). Verify `Enemy Name (OCR)` covers the name without clipping the first letter, and `capture_btn.png` crops only the orange `Capture!` bar.
- **Character walks away from the search spot:** Capture `templates/search_object.png` so the bot never clicks empty sand if the camera shifts, and make sure `flee_confirm.png` matches the `Yes` button cleanly.
- **Auto-Train won't trigger or pauses on a popup:** Check `bot.log` for `Queued Auto-Train` or `captures/*_train_blocked_*.png`. If a New Ability popup uses a button OCR doesn't read, capture it as `templates/train_move_ok.png`.
- **Clicks don't register at all:** Ensure Miscrits isn't running as Administrator while the bot runs non-elevated (Windows UIPI blocks cross-elevation input).

---

## Project Structure

```text
main.py           # Entrypoint (enables Windows per-monitor DPI awareness first)
gui.py            # 4-tab Tkinter control panel
bot.py            # Threaded state machine (search, battle, smart capture, flee, auto-train)
vision.py         # Template matching, color checks, OCR, HP/catch-% reading, EV/KO-risk math
overlays.py       # Fullscreen point/region/template calibration overlays
config.py         # Config dataclass, validation, and JSON persistence (bot_config.json)
win_utils.py      # Window lookup, PrintWindow capture, PostMessage clicks, hotkeys, alerts
requirements.txt  # Python dependencies
run.bat           # Windows double-click launcher
```

Runtime files (`bot_config.json`, `bot.log`, `templates/`, and `captures/`) are generated locally and listed in [.gitignore](.gitignore) because coordinates and image crops are specific to your display and UI zoom level.
