"""Computer vision helpers: template matching, OCR name recognition, and HP bar reading."""

from __future__ import annotations

import difflib
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract
    # Ensure default Windows Tesseract path works even if PATH isn't refreshed.
    if not os.path.isfile(pytesseract.pytesseract.tesseract_cmd):
        for candidate in (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ):
            if os.path.isfile(candidate):
                pytesseract.pytesseract.tesseract_cmd = candidate
                break
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

from config import BotConfig, Region


@dataclass
class MatchResult:
    name: str
    score: float
    x: int       # center x in image coordinates
    y: int       # center y in image coordinates
    w: int
    h: int
    found: bool


@dataclass
class ScreenAnalysis:
    in_battle: bool
    battle_reason: str
    enemy_name: str
    enemy_name_cleaned: str
    enemy_rating: Optional[str]
    enemy_hp_pct: Optional[float]
    enemy_hp_cur: Optional[int]
    enemy_hp_max: Optional[int]
    player_hp_pct: Optional[float]
    catch_chance_pct: Optional[float]
    is_your_turn: bool
    is_target: bool
    target_match_reason: str
    template_scores: Dict[str, MatchResult]
    has_continue_popup: bool
    has_keep_popup: bool
    has_flee_confirm: bool
    has_other_popup: bool
    has_train_ready: bool
    post_battle_ready_slots: List[int]  # 0-based indices of matched post_battle_ready_regions (or [-1] if whole/unscoped)


@dataclass
class CaptureDecision:
    action: str          # "CAPTURE" or "WEAK_ATTACK"
    reason: str
    ev_now: Optional[float] = None
    ev_attack: Optional[float] = None
    p_ko: float = 0.0
    d_mean_pct: Optional[float] = None
    d_safe_pct: Optional[float] = None
    projected_catch_pct: Optional[float] = None


def crop_region(img: np.ndarray, region: Optional[Region]) -> Optional[np.ndarray]:
    if img is None or region is None or len(region) != 4:
        return None
    x, y, w, h = region
    ih, iw = img.shape[:2]
    x1 = max(0, min(iw, int(x)))
    y1 = max(0, min(ih, int(y)))
    x2 = max(0, min(iw, int(x + w)))
    y2 = max(0, min(ih, int(y + h)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return img[y1:y2, x1:x2]


def load_template(path: str) -> Optional[np.ndarray]:
    if not path or not os.path.isfile(path):
        return None
    tpl = cv2.imread(path, cv2.IMREAD_COLOR)
    return tpl


def match_template(
    img: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.80,
    search_region: Optional[Region] = None,
    name: str = "",
    grayscale: bool = False,
) -> MatchResult:
    """Find template in img (optionally restricted to search_region) using normalized cross-correlation."""
    offset_x, offset_y = 0, 0
    haystack = img
    if search_region is not None:
        cropped = crop_region(img, search_region)
        if cropped is not None:
            haystack = cropped
            offset_x, offset_y = int(search_region[0]), int(search_region[1])

    th, tw = template.shape[:2]
    hh, hw = haystack.shape[:2]
    if th > hh or tw > hw or th < 2 or tw < 2:
        return MatchResult(name=name, score=0.0, x=0, y=0, w=tw, h=th, found=False)

    if grayscale:
        h_mat = cv2.cvtColor(haystack, cv2.COLOR_BGR2GRAY)
        t_mat = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    else:
        h_mat = haystack
        t_mat = template

    res = cv2.matchTemplate(h_mat, t_mat, cv2.TM_CCOEFF_NORMED)
    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
    score = float(max_val)
    cx = offset_x + int(max_loc[0] + tw // 2)
    cy = offset_y + int(max_loc[1] + th // 2)
    return MatchResult(name=name, score=score, x=cx, y=cy, w=tw, h=th, found=score >= threshold)


def _trim_nameplate_crop(bgr_crop: np.ndarray) -> np.ndarray:
    """Trim dark outer portrait borders or right-side level badge if accidentally included."""
    h, w = bgr_crop.shape[:2]
    if w < 24 or h < 8:
        return bgr_crop
    g0 = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    # Only trim dark border columns when the crop interior itself is bright (Miscrits nameplate style).
    if float(np.percentile(g0, 85)) < 160.0:
        return bgr_crop
    left = 0
    while left < min(14, w - 20) and float(np.median(g0[:, left])) < 130.0:
        left += 1
    right = w
    while right > max(left + 20, w - 14) and float(np.median(g0[:, right - 1])) < 130.0:
        right -= 1
    sub = bgr_crop[:, left:right]
    # If the dark level badge (e.g. "31") sits on the right side, drop it before OCR.
    g_sub = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    col_p90 = np.percentile(g_sub, 90, axis=0)
    dark_cols = np.where(col_p90 < 150)[0]
    if len(dark_cols) > 0 and dark_cols[0] > sub.shape[1] * 0.55:
        sub = sub[:, : int(dark_cols[0])]
    return sub if sub.shape[1] >= 12 else bgr_crop


def _pad_with_edge_median(gray: np.ndarray, pad: int = 16) -> np.ndarray:
    edges = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=int(np.median(edges)))


def preprocess_for_ocr(bgr_crop: np.ndarray, invert: bool = False, scale_override: Optional[int] = None) -> np.ndarray:
    """Upscale and binarize a nameplate crop targeting ~34-42px text height for Tesseract 5."""
    trimmed = _trim_nameplate_crop(bgr_crop)
    h, w = trimmed.shape[:2]
    if scale_override is not None:
        scale = scale_override
    elif h <= 13:
        scale = 3
    elif h <= 28:
        scale = 2
    else:
        scale = 1
    resized = cv2.resize(trimmed, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if invert:
        thresh = cv2.bitwise_not(thresh)
    elif float(np.mean(thresh)) < 110.0:
        thresh = cv2.bitwise_not(thresh)
    return cv2.copyMakeBorder(thresh, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)


def clean_ocr_name(raw_text: str) -> str:
    """Normalize OCR output for matching Miscrit names."""
    text = raw_text.replace("\n", " ").replace("\r", " ")
    # Keep letters, digits, spaces, apostrophes, hyphens
    text = re.sub(r"[^A-Za-z0-9\s'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Strip trailing level markers like "Lv 12" or "Lvl. 5"
    text = re.sub(r"\b(?:lv|lvl|level)\s*\d+\b", "", text, flags=re.IGNORECASE).strip()
    return text


def read_text_ocr(img: np.ndarray, region: Optional[Region], invert: bool = False, psm: int = 7) -> str:
    """Read text from a region using Tesseract 5 LSTM.

    Tries clean ~2x upscaled grayscale first (preserves anti-aliased Miscrits fonts like
    'Hippoke' and 'Echino' far better than heavy upscaling + Otsu), falling back to Otsu
    binarization and 3x grayscale only when empty.
    """
    if not HAS_TESSERACT or region is None:
        return ""
    crop = crop_region(img, region)
    if crop is None:
        return ""
    trimmed = _trim_nameplate_crop(crop)
    h, w = trimmed.shape[:2]
    scale = 3 if h <= 13 else (2 if h <= 28 else 1)
    wl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'- "
    config = f"--oem 3 --psm {int(psm)} -c tessedit_char_whitelist={wl}"
    try:
        # Pass 1: clean upscaled grayscale (auto-inverts dark backgrounds)
        up = cv2.resize(trimmed, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        if invert or float(np.median(gray)) < 110.0:
            gray = cv2.bitwise_not(gray)
        text = pytesseract.image_to_string(Image.fromarray(_pad_with_edge_median(gray, 16)), config=config).strip()
        if clean_ocr_name(text):
            return text

        # Pass 2: Otsu binarized at optimal ~2x scale
        proc = preprocess_for_ocr(crop, invert=invert, scale_override=scale)
        text = pytesseract.image_to_string(Image.fromarray(proc), config=config).strip()
        if clean_ocr_name(text):
            return text

        # Pass 3: slightly higher scale grayscale fallback
        up3 = cv2.resize(trimmed, (w * (scale + 1), h * (scale + 1)), interpolation=cv2.INTER_CUBIC)
        gray3 = cv2.cvtColor(up3, cv2.COLOR_BGR2GRAY)
        if invert or float(np.median(gray3)) < 110.0:
            gray3 = cv2.bitwise_not(gray3)
        return pytesseract.image_to_string(Image.fromarray(_pad_with_edge_median(gray3, 16)), config=config).strip()
    except Exception:
        return ""


_VARIANT_PREFIXES = (
    "light", "dark", "blighted", "alpha", "shadow", "golden",
    "shiny", "void", "elder", "prime", "mega", "mini",
)


def _split_variant_prefix(name_nospace: str) -> Tuple[str, str]:
    """Split a known Miscrit variant prefix (e.g. 'light', 'dark') from a spaceless lowercase name."""
    for prefix in _VARIANT_PREFIXES:
        if name_nospace.startswith(prefix) and len(name_nospace) > len(prefix) + 2:
            return prefix, name_nospace[len(prefix):]
    return "", name_nospace


def fuzzy_match_target(
    cleaned_name: str,
    target_names: List[str],
    threshold: float = 0.72,
) -> Tuple[bool, str, float]:
    """Compare OCR name against target names list using variant-safe SequenceMatcher.

    Prevents base species from false-matching variants (e.g. 'Lavarilla' != 'Light Lavarilla',
    'Dark Flue' != 'Light Flue', 'Light Flue' != 'Flue') while still tolerating OCR typos
    like 'LightLavarilla', 'Lght Lavarilla', or 'Aquanon'.
    """
    if not cleaned_name or not target_names:
        return False, "", 0.0
    cand = cleaned_name.lower().strip()
    cand_nospace = cand.replace(" ", "")
    cand_words = cand.split()
    c_pref, _c_base = _split_variant_prefix(cand_nospace)
    best_name = ""
    best_score = 0.0
    for target in target_names:
        t = target.strip().lower()
        if not t:
            continue
        t_nospace = t.replace(" ", "")
        t_pref, _t_base = _split_variant_prefix(t_nospace)
        if t_pref != c_pref:
            if bool(t_pref) != bool(c_pref):
                # Allow minor OCR typos in the prefix (e.g. 'Lght Lavarilla') only when lengths are close.
                if abs(len(cand_nospace) - len(t_nospace)) > 2:
                    continue
                if t_pref and not cand_nospace.startswith(t_pref[0]):
                    continue
                if c_pref and not t_nospace.startswith(c_pref[0]):
                    continue
            elif difflib.SequenceMatcher(None, c_pref, t_pref).ratio() < 0.75:
                continue
        if t == cand or t_nospace == cand_nospace:
            return True, target.strip(), 1.0
        ratio = max(
            difflib.SequenceMatcher(None, cand, t).ratio(),
            difflib.SequenceMatcher(None, cand_nospace, t_nospace).ratio(),
        )
        # Also compare against sliding word slices for multi-word OCR noise
        t_words = max(1, len(t.split()))
        if len(cand_words) > t_words:
            for i in range(len(cand_words) - t_words + 1):
                sub = " ".join(cand_words[i : i + t_words])
                sub_ratio = difflib.SequenceMatcher(None, sub, t).ratio()
                if sub_ratio > ratio:
                    ratio = sub_ratio
        if ratio > best_score:
            best_score = ratio
            best_name = target.strip()
    return best_score >= threshold, best_name, best_score


def estimate_hp_percent(img: np.ndarray, region: Optional[Region]) -> Optional[float]:
    """Estimate HP bar fill percentage (0-100) from a cropped horizontal health bar region.

    Detects colored (saturated green, yellow, orange, or red) pixels across each column
    so it works across standard Miscrits HP bar color transitions without fragile RGB hardcoding.
    """
    crop = crop_region(img, region)
    if crop is None:
        return None
    h, w = crop.shape[:2]
    if w < 10 or h < 3:
        return None

    # Use the upper-middle band to ignore borders and bottom-right overlaid HP text (e.g. "137/137").
    if h >= 12:
        band = crop[max(1, h // 5) : max(3, int(h * 0.52)), :]
    elif h >= 8:
        margin = max(1, h // 5)
        band = crop[margin : h - margin, :]
    else:
        band = crop

    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Filled HP pixels are colorful (high saturation & reasonable brightness).
    # Covers green (30..90), yellow/orange (10..30), and red (0..10 or 165..180).
    is_hp_hue = (
        ((hue >= 30) & (hue <= 90))       # green / lime
        | ((hue >= 10) & (hue < 30))      # yellow / orange
        | (hue < 10) | (hue >= 165)       # red
    )
    filled_mask = is_hp_hue & (sat >= 75) & (val >= 75)

    # A column counts as filled if >= 25% of its vertical band pixels match the HP color mask.
    col_fraction = np.mean(filled_mask, axis=0)
    filled_cols = col_fraction >= 0.25

    if not np.any(filled_cols):
        return 0.0

    # Measure rightmost filled column from the left edge (handles partial glare/text over bar).
    indices = np.where(filled_cols)[0]
    rightmost = int(indices[-1]) + 1
    pct = (rightmost / float(w)) * 100.0
    return float(max(0.0, min(100.0, pct)))


RATING_ORDER = ("F", "D", "D+", "C", "C+", "B", "B+", "A", "A+", "S", "S+")
_RATING_RANK = {r: i for i, r in enumerate(RATING_ORDER)}


def rating_meets_min(rating: Optional[str], min_rating: str = "A") -> bool:
    """Return True if a detected Miscrit rating badge meets or exceeds min_rating."""
    if not rating:
        return False
    r_idx = _RATING_RANK.get(rating.strip().upper())
    m_idx = _RATING_RANK.get(min_rating.strip().upper(), _RATING_RANK["A"])
    if r_idx is None:
        return False
    return r_idx >= m_idx


def resolve_enemy_rating_region(
    rating_region: Optional[Region],
    name_region: Optional[Region],
) -> Optional[Region]:
    """Return explicit enemy_rating_region or auto-derive it relative to enemy_name_region."""
    if rating_region and len(rating_region) == 4:
        return [int(v) for v in rating_region]
    if name_region and len(name_region) == 4:
        nx, ny, _nw, _nh = [int(v) for v in name_region]
        # Bottom-left corner of the enemy portrait relative to enemy_name_region on Miscrits UI
        return [max(0, nx - 81), max(0, ny + 57), 36, 21]
    return None


def read_enemy_rating(
    img: np.ndarray,
    rating_region: Optional[Region] = None,
    name_region: Optional[Region] = None,
) -> Optional[str]:
    """Read the wild Miscrit's rating badge ('S+', 'S', 'A+', 'A', 'B+', 'B', 'C+', 'C', 'D+', 'D').

    Uses Miscrits' signature dark-outlined colored badge letters on the bottom-left of the
    enemy portrait (Red=A, Orange=S, Green=B, Purple/Magenta=C, Olive-Yellow=D) and detects
    the matching-color '+' sign on the lower-right side.
    """
    reg = resolve_enemy_rating_region(rating_region, name_region)
    crop = crop_region(img, reg)
    if crop is None:
        return None
    h, w = crop.shape[:2]
    if w < 18 or h < 10:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lw = max(12, int(w * 0.56))
    lh_hsv = hsv[:, :lw]
    gray_l = cv2.cvtColor(crop[:, :lw], cv2.COLOR_BGR2GRAY)
    near_dark = cv2.dilate((gray_l < 85).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    letter_mask = (lh_hsv[:, :, 1] >= 120) & (lh_hsv[:, :, 2] >= 120) & near_dark

    H = lh_hsv[:, :, 0]
    counts = {
        "A": int((letter_mask & ((H <= 6) | (H >= 168))).sum()),       # Red
        "S": int((letter_mask & (H >= 7) & (H <= 21)).sum()),         # Orange
        "D": int((letter_mask & (H >= 22) & (H <= 40)).sum()),        # Olive / yellow
        "B": int((letter_mask & (H >= 42) & (H <= 85)).sum()),        # Green
        "C": int((letter_mask & (H >= 130) & (H <= 167)).sum()),      # Purple / magenta
    }
    best_letter, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    if best_cnt < 30:
        return None

    # Check lower-right half for the matching-color '+' sign (excluding main letter right edge).
    r_start = max(1, min(w - 4, lw - 2))
    r_hsv = hsv[:, r_start:]
    r_gray = cv2.cvtColor(crop[:, r_start:], cv2.COLOR_BGR2GRAY)
    r_dark = cv2.dilate((r_gray < 85).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    r_sat = (r_hsv[:, :, 1] >= 120) & (r_hsv[:, :, 2] >= 120) & r_dark
    rH = r_hsv[:, :, 0]
    color_pred = {
        "A": (rH <= 6) | (rH >= 168),
        "S": (rH >= 7) & (rH <= 21),
        "D": (rH >= 22) & (rH <= 40),
        "B": (rH >= 42) & (rH <= 85),
        "C": (rH >= 130) & (rH <= 167),
    }[best_letter]
    plus_lower = int((r_sat & color_pred)[int(h * 0.42) :, :].sum())
    return f"{best_letter}+" if plus_lower >= 16 else best_letter


def check_target_templates(img: np.ndarray, cfg: BotConfig) -> Tuple[bool, str, float]:
    """Check all template images in templates/targets/ against the captured frame."""
    best_name = ""
    best_score = 0.0
    for path in cfg.list_target_templates():
        tpl = load_template(path)
        if tpl is None:
            continue
        label = os.path.splitext(os.path.basename(path))[0]
        res = match_template(img, tpl, threshold=cfg.target_template_threshold, name=label)
        if res.score > best_score:
            best_score = res.score
            best_name = label
        if res.found:
            return True, label, res.score
    return False, best_name, best_score


def match_search_object(
    img: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.62,
    name: str = "search_object.png",
) -> MatchResult:
    """Match a searchable map object even with partial character overlap or drifting smoke/glow.

    Tries:
      1. Full template (highest confidence when clearly visible).
      2. Inner core & lower body crops (handles character standing beside/above it).
      3. Left/right side crops (handles character standing directly in front of the center
         of the object right after a search/battle — e.g. lava pit center occluded by legs!).
         Side slices use a stricter floor (max(threshold, 0.76)) and detail check (std >= 20)
         to prevent false positives on terrain.
      4. Base sub-crops for tall templates (>=80x80) containing animated smoke/steam/glow.
    """
    best = match_template(img, template, threshold=threshold, name=name)
    if best.found and best.score >= max(threshold, 0.78):
        return best

    th, tw = template.shape[:2]
    if th >= 24 and tw >= 24:
        # (y1, y2, x1, x2, label, min_std, min_dim, eff_threshold, rebuild_x, rebuild_y)
        # Rebuilding the full-template center is critical when a side slice (e.g. :left_edge)
        # matches beside the character — otherwise the click lands on empty grass outside the
        # object's hitbox and falls through to ground-walk!
        subcrops = [
            (int(th * 0.28), int(th * 0.88), int(tw * 0.22), int(tw * 0.78), f"{name}:core", 0.0, 12, threshold, True, True),
            (int(th * 0.42), int(th * 0.96), int(tw * 0.14), int(tw * 0.86), f"{name}:lower", 0.0, 12, threshold, True, True),
        ]
        # Side slices: critical when the player character stands directly in front of the middle.
        if tw >= 70 and th >= 32:
            side_thresh = max(threshold, 0.76)
            subcrops.extend([
                (0, th, 0, int(tw * 0.42), f"{name}:left", 20.0, 28, side_thresh, True, True),
                (0, th, int(tw * 0.58), tw, f"{name}:right", 20.0, 28, side_thresh, True, True),
                (int(th * 0.10), int(th * 0.95), 0, int(tw * 0.35), f"{name}:left_edge", 20.0, 28, side_thresh, True, True),
                (int(th * 0.10), int(th * 0.95), int(tw * 0.65), tw, f"{name}:right_edge", 20.0, 28, side_thresh, True, True),
            ])
        # Base slices for tall templates (>=80x80) that include drifting smoke/steam above a solid base:
        # rebuild X to the center of the solid base, but keep Y inside the solid base (not up in the smoke).
        if th >= 80 and tw >= 80:
            subcrops.extend([
                (int(th * 0.72), int(th * 0.98), int(tw * 0.18), int(tw * 0.78), f"{name}:base", 18.0, 24, threshold, False, False),
                (int(th * 0.68), int(th * 0.98), int(tw * 0.10), int(tw * 0.60), f"{name}:base_left", 18.0, 24, threshold, True, False),
                (int(th * 0.68), int(th * 0.98), int(tw * 0.35), int(tw * 0.88), f"{name}:base_right", 18.0, 24, threshold, True, False),
            ])
        for y1, y2, x1, x2, label, min_std, min_dim, eff_thresh, rebuild_x, rebuild_y in subcrops:
            sub = template[y1:y2, x1:x2]
            if sub.shape[0] < min_dim or sub.shape[1] < min_dim:
                continue
            if min_std > 0.0 and float(np.std(sub)) < min_std:
                continue
            res = match_template(img, sub, threshold=eff_thresh, name=label)
            if rebuild_x or rebuild_y:
                sub_cx = (x1 + x2) / 2.0
                sub_cy = (y1 + y2) / 2.0
                cx = int(round(res.x + (tw / 2.0 - sub_cx))) if rebuild_x else res.x
                cy = int(round(res.y + (th / 2.0 - sub_cy))) if rebuild_y else res.y
                # Keep coordinates inside image bounds
                cx = max(0, min(img.shape[1] - 1, cx))
                cy = max(0, min(img.shape[0] - 1, cy))
                res = MatchResult(
                    name=res.name,
                    score=res.score,
                    x=cx,
                    y=cy,
                    w=tw if rebuild_x else res.w,
                    h=th if rebuild_y else res.h,
                    found=res.found,
                )
            if (res.found and not best.found) or (res.found == best.found and res.score > best.score):
                best = res
    return best


def read_enemy_hp(
    img: np.ndarray,
    region: Optional[Region],
) -> Tuple[Optional[float], Optional[int], Optional[int]]:
    """Read enemy HP as (hp_pct, hp_cur, hp_max).

    Uses black-outlined white 'cur/max' OCR on the right side of the HP bar (cross-checked
    against HSV bar fill %) so exact damage per Weak Attack can be tracked reliably.
    """
    bar_pct = estimate_hp_percent(img, region)
    if not HAS_TESSERACT or region is None:
        return bar_pct, None, None
    bar = crop_region(img, region)
    if bar is None:
        return bar_pct, None, None
    h, w = bar.shape[:2]
    if w < 30 or h < 10:
        return bar_pct, None, None

    try:
        sub_x = int(w * 0.40)
        gray = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)
        sub = gray[:, sub_x:]
        bgr_sub = bar[:, sub_x:]
        sat_sub = cv2.cvtColor(bgr_sub, cv2.COLOR_BGR2HSV)[:, :, 1]
        row_bright = np.sum((sub > 195) & (sat_sub < 60), axis=1)
        row_dark = np.sum(sub < 85, axis=1)
        text_rows = np.where((row_bright >= 4) & (row_dark >= 6))[0]
        if len(text_rows) >= 5:
            y1 = max(0, int(text_rows[0]) - 2)
            y2 = min(sub.shape[0], int(text_rows[-1]) + 3)
            crop = sub[y1:y2, :]
            sat_crop = sat_sub[y1:y2, :]
            near_dark = cv2.dilate((crop < 90).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            white_glyph = (crop > 180) & (sat_crop < 65) & near_dark
            bin_img = np.where(white_glyph, 0, 255).astype(np.uint8)
            cols = np.where(np.sum(bin_img == 0, axis=0) > 0)[0]
            if len(cols) >= 6:
                c1, c2 = max(0, int(cols[0]) - 2), min(bin_img.shape[1], int(cols[-1]) + 3)
                bin_trim = bin_img[:, c1:c2]
                scale = 3 if bin_trim.shape[0] < 16 else 2
                up = cv2.resize(
                    bin_trim,
                    (bin_trim.shape[1] * scale, bin_trim.shape[0] * scale),
                    interpolation=cv2.INTER_NEAREST,
                )
                pad = cv2.copyMakeBorder(up, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
                ocr_cfg = "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789/"
                candidates = [pytesseract.image_to_string(Image.fromarray(pad), config=ocr_cfg).strip()]
                # Grayscale fallback on the same trimmed strip
                g_trim = crop[:, c1:c2]
                g_up = cv2.resize(
                    g_trim,
                    (g_trim.shape[1] * scale, g_trim.shape[0] * scale),
                    interpolation=cv2.INTER_CUBIC,
                )
                g_pad = cv2.copyMakeBorder(
                    g_up, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=int(np.median(g_trim))
                )
                candidates.append(pytesseract.image_to_string(Image.fromarray(g_pad), config=ocr_cfg).strip())

                for txt in candidates:
                    m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
                    if not m:
                        continue
                    cur, mx = int(m.group(1)), int(m.group(2))
                    if 0 <= cur <= mx and mx > 0:
                        ocr_pct = (cur / float(mx)) * 100.0
                        # Cross-check against HSV bar % (allow wider margin near 100% due to '+' icon/text)
                        if bar_pct is None or abs(ocr_pct - bar_pct) <= 22.0 or (ocr_pct >= 90.0 and bar_pct >= 75.0):
                            return ocr_pct, cur, mx
    except Exception:
        pass
    return bar_pct, None, None


def _ocr_percent_pill(pill: np.ndarray) -> Optional[float]:
    if pill is None or pill.size == 0 or pill.shape[1] < 14 or pill.shape[0] < 8:
        return None
    try:
        pgray = cv2.cvtColor(pill, cv2.COLOR_BGR2GRAY)
        dark_rows = np.where(np.mean(pgray, axis=1) < 130)[0]
        if len(dark_rows) >= 6:
            pgray = pgray[int(dark_rows[0]) : int(dark_rows[-1]) + 1, :]
        scale = 3 if pgray.shape[0] < 24 else 2
        up = cv2.resize(pgray, (pgray.shape[1] * scale, pgray.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
        _, inv = cv2.threshold(up, 165, 255, cv2.THRESH_BINARY_INV)
        pad = cv2.copyMakeBorder(inv, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
        txt = pytesseract.image_to_string(
            Image.fromarray(pad),
            config="--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789%",
        ).strip()
        m = re.search(r"(\d{1,3})\s*%?", txt)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 100:
                return float(val)
    except Exception:
        pass
    return None


def read_capture_chance(
    img: np.ndarray,
    capture_match: Optional[MatchResult],
    explicit_region: Optional[Region] = None,
) -> Optional[float]:
    """Read the displayed catch chance percentage (e.g. '37%').

    Uses explicit_region if calibrated; otherwise locates the orange 'Capture!' bar via HSV
    around capture_match and reads the dark-brown % pill immediately underneath it (works
    whether templates/capture_btn.png includes the % pill or not, at any zoom scale).
    """
    if not HAS_TESSERACT:
        return None
    if explicit_region is not None:
        return _ocr_percent_pill(crop_region(img, explicit_region))
    if capture_match is None or not capture_match.found:
        return None
    ih, iw = img.shape[:2]
    cx, cy, cw, ch = capture_match.x, capture_match.y, capture_match.w, capture_match.h
    sx1, sx2 = max(0, int(cx - cw * 0.65)), min(iw, int(cx + cw * 0.65))
    sy1, sy2 = max(0, int(cy - ch * 0.80)), min(ih, int(cy + ch * 1.10))
    zone = img[sy1:sy2, sx1:sx2]
    if zone.size == 0:
        return None
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
    orange = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 140)
    orange_rows = np.where(np.sum(orange, axis=1) >= max(20, zone.shape[1] * 0.25))[0]
    if len(orange_rows) < 10:
        return None
    oy1, oy2 = int(orange_rows[0]), int(orange_rows[-1])
    oh = oy2 - oy1
    ox_cols = np.where(np.sum(orange[oy1 : oy2 + 1, :], axis=0) >= max(5, oh * 0.35))[0]
    if len(ox_cols) < 20:
        return None
    ox1, ox2 = int(ox_cols[0]), int(ox_cols[-1])
    ow = ox2 - ox1
    px1 = max(0, ox1 + int(ow * 0.16))
    px2 = min(zone.shape[1], ox2 - int(ow * 0.16))
    py1 = min(zone.shape[0] - 1, oy2 + 2)
    py2 = min(zone.shape[0], oy2 + int(oh * 0.82))
    return _ocr_percent_pill(zone[py1:py2, px1:px2])


def check_attack_button_ready(img: np.ndarray, btn_point: Optional[List[int]]) -> bool:
    """Return True if the calibrated attack button is brightly lit (your turn) vs dimmed (animating/busy)."""
    if not btn_point or len(btn_point) != 2:
        return True
    ih, iw = img.shape[:2]
    bx, by = int(btn_point[0]), int(btn_point[1])
    x1, x2 = max(0, bx - 48), min(iw, bx + 48)
    y1, y2 = max(0, by - 22), min(ih, by + 22)
    if x2 - x1 < 20 or y2 - y1 < 10:
        return True
    patch = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # In Miscrits, ready yellow ability buttons read mean V ~230, dimmed/busy buttons read V ~122-135.
    mean_val = float(np.mean(hsv[:, :, 2]))
    return mean_val >= 175.0


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def decide_capture_action(
    *,
    hp_pct: Optional[float],
    catch_pct: Optional[float],
    damage_history_pct: List[float],
    obs_history: List[Tuple[float, float]],
    weak_hits_used: int,
    max_weak_attacks: int,
    target_capture_chance: float = 90.0,
    damage_safety_multiplier: float = 1.45,
    hp_floor_pct: float = 5.0,
    weak_attack_est_damage_pct: float = 22.0,
    fallback_hp_threshold: float = 25.0,
    player_hp_pct: Optional[float] = None,
) -> CaptureDecision:
    """Choose whether to CAPTURE now or use one more WEAK_ATTACK.

    Balances expected catch probability gain against KO risk using live empirical damage
    drops, a variance/crit safety multiplier, and the observed catch-chance slope.
    """
    # 1. Target catch chance already reached — capture with zero extra KO risk.
    if catch_pct is not None and catch_pct >= target_capture_chance:
        return CaptureDecision(
            action="CAPTURE",
            reason=f"Catch chance {catch_pct:.0f}% >= target {target_capture_chance:.0f}%",
        )

    # 2. Emergency capture if our own Miscrit is nearly knocked out.
    if player_hp_pct is not None and player_hp_pct < 20.0:
        return CaptureDecision(
            action="CAPTURE",
            reason=f"Player HP low ({player_hp_pct:.0f}%)",
        )

    # 3. Hard cap on weak attacks.
    if weak_hits_used >= max_weak_attacks:
        return CaptureDecision(
            action="CAPTURE",
            reason=f"Reached max weak attacks ({weak_hits_used}/{max_weak_attacks})",
        )

    if hp_pct is None:
        return CaptureDecision(
            action="CAPTURE" if weak_hits_used >= 1 else "WEAK_ATTACK",
            reason="Enemy HP unreadable; conservative fallback",
        )

    # 4. Estimate damage distribution from real hits landed in this battle.
    real_hits = [d for d in damage_history_pct if d > 0.5]
    if real_hits:
        d_mean = sum(real_hits) / len(real_hits)
        d_peak = max(real_hits)
        if len(real_hits) >= 2:
            var = sum((d - d_mean) ** 2 for d in real_hits) / (len(real_hits) - 1)
            d_std = max(math.sqrt(var), 0.12 * d_mean)
        else:
            d_std = 0.18 * d_mean
        # Safe upper bound accounts for both peak observed hit * safety_mult (crits/type) and spread.
        d_safe = max(d_peak * damage_safety_multiplier, d_mean + 2.5 * d_std)
        # Probability that the next hit reduces HP to <= 0 (KO).
        z_survive = (hp_pct - d_mean) / max(0.5, d_std)
        p_ko = 1.0 - _norm_cdf(z_survive)
    else:
        d_mean = max(1.0, float(weak_attack_est_damage_pct))
        d_peak = d_mean
        d_std = 0.20 * d_mean
        d_safe = d_mean * damage_safety_multiplier
        p_ko = 0.0 if hp_pct > d_safe + hp_floor_pct else 0.35

    # Hard survival floor: never swing when a high-roll/crit could KO a rare Miscrit!
    safe_threshold = d_safe + hp_floor_pct
    if hp_pct <= safe_threshold:
        return CaptureDecision(
            action="CAPTURE",
            reason=(
                f"Next hit risks KO (HP {hp_pct:.0f}% <= floor {safe_threshold:.0f}% "
                f"[peak {d_peak:.0f}% x {damage_safety_multiplier:.2f} + {hp_floor_pct:.0f}%])"
            ),
            p_ko=p_ko,
            d_mean_pct=d_mean,
            d_safe_pct=d_safe,
        )

    # 5. If catch % is unavailable, fall back to static HP threshold (with safety floor already checked).
    if catch_pct is None:
        if hp_pct <= fallback_hp_threshold:
            return CaptureDecision(
                action="CAPTURE",
                reason=f"HP {hp_pct:.0f}% <= fallback threshold {fallback_hp_threshold:.0f}% (catch % unreadable)",
                p_ko=p_ko,
                d_mean_pct=d_mean,
                d_safe_pct=d_safe,
            )
        return CaptureDecision(
            action="WEAK_ATTACK",
            reason=f"HP {hp_pct:.0f}% safe above {safe_threshold:.0f}% (catch % unreadable)",
            p_ko=p_ko,
            d_mean_pct=d_mean,
            d_safe_pct=d_safe,
        )

    # 6. Marginal Expected Value (EV): compare capturing now vs chipping once more.
    #    Estimate empirical catch-% gain per 1% HP lost when we have >= 2 distinct (hp, catch%) observations.
    slope = (100.0 - catch_pct) / max(10.0, hp_pct)
    if len(obs_history) >= 2:
        # Use oldest and newest observation for lower noise.
        hp0, c0 = obs_history[0]
        hp1, c1 = obs_history[-1]
        hp_lost = hp0 - hp1
        if hp_lost >= 3.0 and c1 >= c0:
            emp_slope = (c1 - c0) / hp_lost
            slope = max(0.15, min(2.5, emp_slope))

    projected_catch = min(100.0, catch_pct + slope * d_mean)
    ev_now = catch_pct / 100.0
    ev_attack = (1.0 - p_ko) * (projected_catch / 100.0)

    if ev_attack <= ev_now:
        return CaptureDecision(
            action="CAPTURE",
            reason=(
                f"Optimal catch point: EV(now) {ev_now:.1%} >= EV(hit) {ev_attack:.1%} "
                f"(catch {catch_pct:.0f}% -> ~{projected_catch:.0f}%, P_KO {p_ko:.1%})"
            ),
            ev_now=ev_now,
            ev_attack=ev_attack,
            p_ko=p_ko,
            d_mean_pct=d_mean,
            d_safe_pct=d_safe,
            projected_catch_pct=projected_catch,
        )

    return CaptureDecision(
        action="WEAK_ATTACK",
        reason=(
            f"HP {hp_pct:.0f}% > floor {safe_threshold:.0f}%, catch {catch_pct:.0f}% -> ~{projected_catch:.0f}% "
            f"(EV {ev_attack:.1%} > {ev_now:.1%}, P_KO {p_ko:.1%})"
        ),
        ev_now=ev_now,
        ev_attack=ev_attack,
        p_ko=p_ko,
        d_mean_pct=d_mean,
        d_safe_pct=d_safe,
        projected_catch_pct=projected_catch,
    )


def match_template_color_checked(
    img: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.88,
    max_color_diff: float = 15.0,
    search_region: Optional[Region] = None,
    name: str = "",
) -> MatchResult:
    """Match template via TM_CCOEFF_NORMED AND verify mean BGR color difference.

    Prevents color-blind false positives like matching a glowing cyan-blue 'Train' button
    against a normal royal-blue 'Train' button (which scores ~0.93 under correlation alone
    but has mean BGR diff ~31.7).
    """
    res = match_template(img, template, threshold=threshold, search_region=search_region, name=name)
    if not res.found:
        return res
    th, tw = template.shape[:2]
    x1, y1 = max(0, res.x - tw // 2), max(0, res.y - th // 2)
    x2, y2 = x1 + tw, y1 + th
    patch = img[y1:y2, x1:x2]
    if patch.shape[:2] != (th, tw):
        return MatchResult(name=name, score=res.score, x=res.x, y=res.y, w=tw, h=th, found=False)
    diff = float(np.mean(np.abs(patch.astype(np.float32) - template.astype(np.float32))))
    if diff > max_color_diff:
        return MatchResult(name=f"{name} (color diff {diff:.0f})", score=res.score, x=res.x, y=res.y, w=tw, h=th, found=False)
    return res


def find_continue_button_ocr(img: np.ndarray) -> Optional[MatchResult]:
    """Locate a light blue-gray bevel popup button whose OCR text is strictly 'Continue' or 'OK'.

    Used ONLY as a safe fallback during Auto-Train when a New Ability / Evolution popup shows
    a Continue button at a different size or background than train_ok.png. Cannot click
    Platinum/Rebonus/Release/No buttons because it verifies the exact button label text.
    """
    if not HAS_TESSERACT or img is None or img.size == 0:
        return None
    try:
        ih, iw = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # Miscrits neutral light blue-gray popup buttons: H~75..120, S~20..85, V~160..240
        mask = (
            (hsv[:, :, 0] >= 75)
            & (hsv[:, :, 0] <= 125)
            & (hsv[:, :, 1] >= 18)
            & (hsv[:, :, 1] <= 90)
            & (hsv[:, :, 2] >= 155)
            & (hsv[:, :, 2] <= 245)
        ).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Button shape sanity bounds (landscape button, avoid tiny specks or giant panels)
            if w < 70 or w > 280 or h < 24 or h > 90:
                continue
            aspect = w / float(h)
            if aspect < 1.8 or aspect > 5.5:
                continue
            # Prefer popup region (exclude top HUD 'My Miscrits' area if possible)
            if y < int(ih * 0.14):
                continue
            crop = img[y : y + h, x : x + w]
            # White text inside dark outline (Miscrits bevel button style)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            near_dark = cv2.dilate((gray < 100).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            white_inv = np.where((gray > 210) & near_dark, 0, 255).astype(np.uint8)
            pad = cv2.copyMakeBorder(white_inv, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
            txt = pytesseract.image_to_string(
                Image.fromarray(pad),
                config="--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
            ).strip().lower()
            if txt in ("continue", "ok", "okay", "awesome", "close"):
                return MatchResult(
                    name=f"ocr:{txt}",
                    score=1.0,
                    x=x + w // 2,
                    y=y + h // 2,
                    w=w,
                    h=h,
                    found=True,
                )
    except Exception:
        pass
    return None


def check_post_battle_ready(img: np.ndarray, cfg: BotConfig) -> List[int]:
    """Check post_battle_ready.png inside post_battle_ready_regions (1 whole box OR per-slot boxes).

    Returns list of matched 0-based region indices, or [-1] if matched with no regions configured.
    """
    if not cfg.has_template(cfg.template_post_battle_ready):
        return []
    tpl = load_template(cfg.template_path(cfg.template_post_battle_ready))
    if tpl is None or tpl.shape[0] > 350 or tpl.shape[1] > 350:
        return []
    if not cfg.post_battle_ready_regions:
        res = match_template(img, tpl, threshold=cfg.template_match_threshold, name=cfg.template_post_battle_ready)
        return [-1] if res.found else []
    hits: List[int] = []
    for idx, reg in enumerate(cfg.post_battle_ready_regions):
        if not reg or len(reg) != 4:
            continue
        res = match_template(
            img,
            tpl,
            threshold=cfg.template_match_threshold,
            search_region=reg,
            name=f"{cfg.template_post_battle_ready}#{idx + 1}",
        )
        if res.found:
            hits.append(idx)
    return hits


def analyze_screen(img: np.ndarray, cfg: BotConfig) -> ScreenAnalysis:
    """Run all configured vision checks on a single captured window image."""
    template_scores: Dict[str, MatchResult] = {}

    close_region: Optional[Region] = None
    if cfg.train_close_btn and len(cfg.train_close_btn) == 2:
        # Restrict train_close.png check to +/-90px around calibrated X so stray X icons aren't clicked
        close_region = [
            max(0, int(cfg.train_close_btn[0]) - 90),
            max(0, int(cfg.train_close_btn[1]) - 90),
            180,
            180,
        ]
    ui_templates = [
        ("battle", cfg.template_battle, cfg.battle_indicator_region, cfg.template_match_threshold),
        ("continue", cfg.template_continue, None, cfg.template_match_threshold),
        ("keep", cfg.template_keep, None, cfg.template_match_threshold),
        ("capture", cfg.template_capture, None, cfg.template_match_threshold),
        ("capture_confirm", cfg.template_capture_confirm, None, cfg.template_match_threshold),
        ("flee", cfg.template_flee, None, cfg.template_match_threshold),
        ("flee_confirm", cfg.template_flee_confirm, None, cfg.template_match_threshold),
        ("popup_ok", cfg.template_popup_ok, None, cfg.template_match_threshold),
        ("new_miscrit_close", cfg.template_new_miscrit_close, None, cfg.template_match_threshold),
        ("your_turn", cfg.template_your_turn, None, cfg.template_match_threshold),
        ("search_object", cfg.template_search_object, None, cfg.search_object_threshold),
        ("train_ready", cfg.template_train_ready, None, cfg.train_ready_threshold),
        ("train_action", cfg.template_train_action, None, cfg.template_match_threshold),
        ("train_ok", cfg.template_train_ok, None, cfg.template_match_threshold),
        ("train_move_ok", cfg.template_train_move_ok, None, cfg.template_match_threshold),
        ("train_close", cfg.template_train_close, close_region, cfg.template_match_threshold),
    ]
    for key, fname, reg, thresh in ui_templates:
        if cfg.has_template(fname):
            tpl = load_template(cfg.template_path(fname))
            if tpl is not None:
                # Skip accidentally oversized full-screen templates so they don't break matching.
                if tpl.shape[0] > 350 or tpl.shape[1] > 350:
                    template_scores[key] = MatchResult(
                        name=f"{fname} (TOO LARGE)", score=0.0, x=0, y=0,
                        w=tpl.shape[1], h=tpl.shape[0], found=False,
                    )
                    continue
                if key == "search_object":
                    res = match_search_object(img, tpl, threshold=thresh, name=fname)
                elif key == "train_ready":
                    res = match_template_color_checked(
                        img,
                        tpl,
                        threshold=thresh,
                        max_color_diff=cfg.train_ready_max_color_diff,
                        name=fname,
                    )
                elif key == "train_action":
                    res = match_template_color_checked(
                        img,
                        tpl,
                        threshold=thresh,
                        max_color_diff=cfg.train_action_max_color_diff,
                        name=fname,
                    )
                else:
                    res = match_template(
                        img,
                        tpl,
                        threshold=thresh,
                        search_region=reg,
                        name=fname,
                    )
                template_scores[key] = res

    has_continue_popup = bool(template_scores.get("continue") and template_scores["continue"].found)
    has_keep_popup = bool(template_scores.get("keep") and template_scores["keep"].found)
    has_flee_confirm = bool(template_scores.get("flee_confirm") and template_scores["flee_confirm"].found)
    has_other_popup = bool(
        (template_scores.get("popup_ok") and template_scores["popup_ok"].found)
        or (template_scores.get("new_miscrit_close") and template_scores["new_miscrit_close"].found)
    )
    has_train_ready = bool(template_scores.get("train_ready") and template_scores["train_ready"].found)
    post_battle_ready_slots = check_post_battle_ready(img, cfg) if has_continue_popup else []

    enemy_hp_pct, enemy_hp_cur, enemy_hp_max = (
        read_enemy_hp(img, cfg.enemy_hp_region) if cfg.enemy_hp_region else (None, None, None)
    )
    player_hp_pct = estimate_hp_percent(img, cfg.player_hp_region) if cfg.player_hp_region else None
    catch_chance_pct = read_capture_chance(img, template_scores.get("capture"), cfg.catch_chance_region)

    # Determine battle state.
    # Prefer UI battle templates (flee/capture/battle) when configured so overworld HUD bars
    # overlapping enemy_hp_region never trigger a false battle detection!
    has_valid_battle_tpl = any(
        k in template_scores and "TOO LARGE" not in template_scores[k].name
        for k in ("battle", "flee", "capture")
    )
    in_battle = False
    battle_reason = "no battle indicator matched"
    if not has_continue_popup and not has_keep_popup:
        if template_scores.get("battle") and template_scores["battle"].found:
            in_battle = True
            battle_reason = f"battle template ({template_scores['battle'].score:.2f})"
        elif template_scores.get("flee") and template_scores["flee"].found:
            in_battle = True
            battle_reason = f"flee template ({template_scores['flee'].score:.2f})"
        elif template_scores.get("capture") and template_scores["capture"].found:
            in_battle = True
            battle_reason = f"capture template ({template_scores['capture'].score:.2f})"
        elif not has_valid_battle_tpl and enemy_hp_pct is not None and enemy_hp_pct > 0.5:
            in_battle = True
            battle_reason = f"enemy HP bar visible ({enemy_hp_pct:.0f}%)"

    # Read enemy name & evaluate target match
    ref_btn = cfg.weak_attack_btn or cfg.main_attack_btn
    btn_lit = check_attack_button_ready(img, ref_btn) if in_battle else False
    yt_match = template_scores.get("your_turn")
    if not in_battle:
        is_your_turn = False
    elif yt_match is not None:
        # When your_turn.png is captured, require it to match (and button not dimmed if calibrated).
        is_your_turn = bool(yt_match.found and btn_lit)
    else:
        is_your_turn = btn_lit
    raw_name = read_text_ocr(img, cfg.enemy_name_region, invert=cfg.ocr_invert, psm=cfg.ocr_psm) if in_battle else ""
    cleaned_name = clean_ocr_name(raw_name)
    enemy_rating = read_enemy_rating(img, cfg.enemy_rating_region, cfg.enemy_name_region) if in_battle else None

    is_target = False
    target_reason = ""
    if in_battle:
        if cfg.catch_all:
            is_target = True
            target_reason = "Catch All enabled"
        else:
            # 1) Check target template images first (exact visual match)
            tpl_hit, tpl_name, tpl_score = check_target_templates(img, cfg)
            if tpl_hit:
                is_target = True
                target_reason = f"template '{tpl_name}' ({tpl_score:.2f})"
            else:
                # 2) Check OCR fuzzy match against target_names
                name_hit, matched_name, match_score = fuzzy_match_target(
                    cleaned_name, cfg.target_names, threshold=cfg.ocr_fuzzy_threshold
                )
                if name_hit:
                    is_target = True
                    target_reason = f"OCR '{cleaned_name}' -> '{matched_name}' ({match_score:.2f})"
                # 3) Opt-in: catch any wild Miscrit meeting the minimum rating badge (e.g. A, A+, S, S+)
                elif cfg.catch_high_rating and rating_meets_min(enemy_rating, cfg.min_catch_rating):
                    is_target = True
                    target_reason = f"rating '{enemy_rating}' >= '{cfg.min_catch_rating}'"
                elif tpl_name:
                    target_reason = f"no match (best tpl '{tpl_name}' {tpl_score:.2f})"
                elif cleaned_name:
                    target_reason = f"no match for '{cleaned_name}'"
                else:
                    target_reason = "enemy name unreadable"

    return ScreenAnalysis(
        in_battle=in_battle,
        battle_reason=battle_reason,
        enemy_name=raw_name,
        enemy_name_cleaned=cleaned_name,
        enemy_rating=enemy_rating,
        enemy_hp_pct=enemy_hp_pct,
        enemy_hp_cur=enemy_hp_cur,
        enemy_hp_max=enemy_hp_max,
        player_hp_pct=player_hp_pct,
        catch_chance_pct=catch_chance_pct,
        is_your_turn=is_your_turn,
        is_target=is_target,
        target_match_reason=target_reason,
        template_scores=template_scores,
        has_continue_popup=has_continue_popup,
        has_keep_popup=has_keep_popup,
        has_flee_confirm=has_flee_confirm,
        has_other_popup=has_other_popup,
        has_train_ready=has_train_ready,
        post_battle_ready_slots=post_battle_ready_slots,
    )


def annotate_preview(img: np.ndarray, cfg: BotConfig, analysis: Optional[ScreenAnalysis] = None) -> np.ndarray:
    """Draw configured points, regions, and template matches onto a copy of img for inspection."""
    canvas = img.copy()

    def _draw_reg(reg: Optional[Region], color: Tuple[int, int, int], label: str) -> None:
        if not reg or len(reg) != 4:
            return
        x, y, w, h = [int(v) for v in reg]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(canvas, label, (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def _draw_pt(pt: Optional[List[int]], color: Tuple[int, int, int], label: str) -> None:
        if not pt or len(pt) != 2:
            return
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(canvas, (x, y), 7, color, 2)
        cv2.putText(canvas, label, (x + 10, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    _draw_reg(cfg.enemy_name_region, (255, 200, 0), "Enemy Name")
    rat_reg = resolve_enemy_rating_region(cfg.enemy_rating_region, cfg.enemy_name_region)
    if rat_reg:
        rat_lbl = f"Rating: {analysis.enemy_rating}" if (analysis and analysis.enemy_rating) else "Rating"
        _draw_reg(rat_reg, (255, 80, 220), rat_lbl)
    hp_label = "Enemy HP"
    if analysis and analysis.enemy_hp_pct is not None:
        hp_label = f"Enemy HP: {analysis.enemy_hp_pct:.0f}%"
    _draw_reg(cfg.enemy_hp_region, (0, 230, 80), hp_label)
    p_hp_label = "Player HP"
    if analysis and analysis.player_hp_pct is not None:
        p_hp_label = f"Player HP: {analysis.player_hp_pct:.0f}%"
    _draw_reg(cfg.player_hp_region, (80, 200, 255), p_hp_label)
    cc_label = "Catch %"
    if analysis and analysis.catch_chance_pct is not None:
        cc_label = f"Catch: {analysis.catch_chance_pct:.0f}%"
    _draw_reg(cfg.catch_chance_region, (0, 200, 255), cc_label)
    _draw_reg(cfg.battle_indicator_region, (220, 120, 255), "Battle Check")

    for i, sp in enumerate(cfg.search_spots, start=1):
        _draw_pt(sp, (0, 165, 255), f"Search {i}")
    _draw_pt(cfg.weak_attack_btn, (255, 140, 0), "Weak Atk")
    _draw_pt(cfg.main_attack_btn, (0, 0, 255), "Main Atk")
    _draw_pt(cfg.capture_btn, (0, 255, 255), "Capture")
    _draw_pt(cfg.capture_confirm_btn, (0, 200, 200), "Cap OK")
    _draw_pt(cfg.flee_btn, (180, 180, 255), "Flee")
    _draw_pt(cfg.flee_confirm_btn, (255, 160, 120), "Flee OK")
    _draw_pt(cfg.keep_btn, (80, 255, 140), "Keep")
    _draw_pt(cfg.continue_btn, (120, 255, 120), "Continue")
    _draw_pt(cfg.dismiss_popup_btn, (255, 120, 220), "Popup OK")
    _draw_pt(cfg.heal_btn, (255, 255, 100), "Heal")
    _draw_pt(cfg.train_btn, (255, 180, 60), "Train")
    _draw_pt(cfg.train_close_btn, (180, 120, 255), "Train X")
    for i, sp in enumerate(cfg.train_slot_points, start=1):
        _draw_pt(sp, (100, 220, 255), f"Slot {i}")
    for i, reg in enumerate(cfg.post_battle_ready_regions, start=1):
        _draw_reg(reg, (255, 220, 80), f"PB Check {i}")

    if analysis:
        for key, res in analysis.template_scores.items():
            if res.found:
                x1, y1 = res.x - res.w // 2, res.y - res.h // 2
                x2, y2 = res.x + res.w // 2, res.y + res.h // 2
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    canvas,
                    f"{key} {res.score:.2f}",
                    (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

    return canvas
