#!/usr/bin/env python3
"""
resolve.py — LLM-scored Hungarian TEI index resolution pipeline — STANDALONE

Single-pass global assignment using LLM-enhanced scoring:

  Stage 1 (EXTRACT):  Parse TEI XML (self-contained).
  Stage 2 (RESOLVE):  LLM-scored Hungarian:
    Step A   Fast heuristic pre-score ALL (entry, act) pairs.
    Step B   Classify pairs: obvious-match / ambiguous / obvious-miss.
    Step C   LLM-score ambiguous pairs (replace heuristic score).
    Step D   Hungarian algorithm (sole assignment pass).
    Step E   Confidence labeling.

No Phase 0. No dedup phases. No fix-up passes.  The LLM scores the
ambiguous pairs *before* the Hungarian assignment, so the cost matrix
is high-quality from the start, and a single pass suffices.

Usage
─────
  # Full pipeline (extract + resolve, heuristic only):
  python resolve.py --xml Maintenon.xml

  # With LLM scoring of ambiguous pairs:
  python resolve.py --xml Maintenon.xml --llm --backend gemini

  # Resolve from existing CSV:
  python resolve.py --xml Maintenon.xml --csv-in index.csv

  # Extract only:
  python resolve.py --xml Maintenon.xml --extract-only

  # Custom output and window:
  python resolve.py --xml Maintenon.xml --csv-out result.csv --window 20
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import threading
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ── Ensure UTF-8 on Windows ──
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── XML parser ──
try:
    from lxml import etree as ET

    USING_LXML = True
except ImportError:
    from xml.etree import ElementTree as ET  # type: ignore[assignment]

    USING_LXML = False

# ── scipy ──
try:
    from scipy.optimize import linear_sum_assignment

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("⚠️  scipy not installed — falling back to greedy assignment")


# ============================================================
# TEI / XML namespace helpers
# ============================================================

TEI = "{http://www.tei-c.org/ns/1.0}"
XML_NS = "{http://www.w3.org/XML/1998/namespace}"
NS = {"tei": "http://www.tei-c.org/ns/1.0"}


def _itertext_skip_notes(elem) -> str:
    """Like elem.itertext() but skips <note> descendants entirely.

    Returns a single concatenated string (whitespace-normalised).
    """
    _NOTE_TAG = f"{TEI}note"

    def _walk(el):
        if el.tag == _NOTE_TAG:
            return
        if el.text:
            yield el.text
        for child in el:
            yield from _walk(child)
            if child.tail:
                yield child.tail

    return " ".join("".join(_walk(elem)).split())


# ============================================================
# UI colors
# ============================================================

G, Y, R, W_C, B = "\033[92m", "\033[93m", "\033[91m", "\033[0m", "\033[94m"
W = W_C  # alias used by inlined functions from python5


# ============================================================
# Module-level state / caches
# ============================================================

_ACT_ID_TO_SEQ: dict[str, int] = {}
_first_act_num_cache: int | None = None
_word_re_cache: dict[str, re.Pattern] = {}

# LLM concurrency / stats (used by inlined LLM functions)
API_SEM: threading.BoundedSemaphore = threading.BoundedSemaphore(16)
stats = {
    "api_calls": 0,
    "rate_limited_429": 0,
    "api_errors": 0,
}
stats_lock = threading.Lock()


# ============================================================
# Core text utilities
# ============================================================


# ── Ligature expansion table (applied before accent stripping) ──
_LIGATURE_MAP = str.maketrans(
    {
        "\u00e6": "ae",  # æ
        "\u00c6": "AE",  # Æ
        "\u0153": "oe",  # œ
        "\u0152": "OE",  # Œ
        "\u1e9e": "SS",  # ẞ
        "\u00df": "ss",  # ß
    }
)


def _expand_ligatures(s: str) -> str:
    """Expand æ→ae, œ→oe and similar ligatures."""
    return s.translate(_LIGATURE_MAP)


def strip_accents_keep_len(s: str) -> str:
    s = _expand_ligatures(str(s or ""))
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)
    )


def fold_for_search(s: str) -> str:
    return strip_accents_keep_len(s).lower()


def strip_accents_aggressive(s: str) -> str:
    s = _expand_ligatures(str(s or ""))
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def norm(s: str) -> str:
    s = strip_accents_aggressive(str(s)).lower()
    return re.sub(r"\s+", " ", s).strip()


LATIN_SUFFIXES = sorted(
    [
        "orum",
        "arum",
        "ibus",
        "ius",
        "eum",
        "ium",
        "us",
        "um",
        "is",
        "ae",
        "am",
        "em",
        "os",
        "as",
        "es",
        "ii",
        "io",
    ],
    key=len,
    reverse=True,
)


def latin_stem(word: str) -> str:
    w = word.lower().strip()
    for suf in LATIN_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def stem_prefix_in_text(stem: str, text_norm: str) -> bool:
    """Check if *stem* is a word-prefix in *text_norm* (space-separated).

    E.g. stem 'hugo' matches word 'hugonis' but not 'prehugon'.
    Uses a fast regex boundary check to avoid splitting the full text.
    """
    # \b matches at word boundary in normalised text (only [a-z0-9 ])
    return bool(re.search(r"\b" + re.escape(stem), text_norm))


def trigrams(s: str) -> set[str]:
    s = norm(s)
    if len(s) < 3:
        return {s} if s else set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def trigram_sim(a: str, b: str) -> float:
    ta, tb = trigrams(a), trigrams(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta), len(tb))


_STOPWORDS = {
    "de",
    "du",
    "des",
    "la",
    "le",
    "les",
    "d",
    "l",
    "et",
    "ou",
    "frere",
    "fr\u00e8re",
    "sieur",
    "seigneur",
    "dame",
    "dom",
    "dominus",
    "saint",
    "ste",
    "sainte",
    "st",
}


def _word_regex(word: str) -> re.Pattern:
    wf = fold_for_search(word)
    if wf not in _word_re_cache:
        _word_re_cache[wf] = re.compile(rf"(?<![a-z0-9]){re.escape(wf)}(?![a-z0-9])")
    return _word_re_cache[wf]


def find_word_pos(act_text: str, word: str) -> int | None:
    if not act_text or not word:
        return None
    tf = fold_for_search(act_text)
    m = _word_regex(word).search(tf)
    return m.start() if m else None


def _extract_word_around(text: str, pos: int) -> str:
    if pos < 0 or pos >= len(text):
        return ""
    a = pos
    while a > 0 and re.match(r"[A-Za-z\u00C0-\u00FF]", text[a - 1]):
        a -= 1
    b = pos
    while b < len(text) and re.match(r"[A-Za-z\u00C0-\u00FF]", text[b]):
        b += 1
    return text[a:b].strip()


def build_snippet(text: str, pos: int, before: int = 220, after: int = 260) -> str:
    a = max(0, pos - before)
    b = min(len(text), pos + after)
    return " ".join(text[a:b].split()).strip()


def nearest_candidate_delta(act_num: int, cand_nums: list[int]):
    if not cand_nums:
        return (None, None)
    nearest = min(cand_nums, key=lambda c: abs(act_num - c))
    return (nearest, act_num - nearest)


# ============================================================
# Latin-French equivalences
# ============================================================

LATIN_FRENCH_EQUIV: dict[str, list[str]] = {
    # --- Toponyms ---
    "boissiere": ["buxeria", "buxeriam", "buxerias"],
    "buxeria": ["boissiere", "boissière"],
    "buxeriam": ["boissiere", "boissière"],
    "rosny": ["roseto", "rosetum"],
    "roseto": ["rosny"],
    "rosetum": ["rosny"],
    "guiperreux": ["vado petroso", "vadum petrosum", "guiperreus"],
    "montorgueil": ["mons orgolii", "mon orgueil", "mont orgueil"],
    "craon": ["creono", "creon"],
    "creono": ["craon"],
    "gallardon": ["galardone", "galardono"],
    "galardone": ["gallardon"],
    "nogent": ["nogento", "nogentum"],
    "auneau": ["alneto", "alneolo"],
    "alneto": ["auneau"],
    "epernon": ["sparno", "sparnone", "sparnono"],
    "sparno": ["epernon"],
    "chartres": ["carnotum", "carnoto", "carnotense"],
    "carnotum": ["chartres"],
    "dreux": ["drocas", "drocis", "droco"],
    "drocas": ["dreux"],
    # --- Métiers / fonctions ---
    "pelletier": ["pellipario", "pelliparius", "pelliparii"],
    "pellipario": ["pelletier"],
    "pelliparius": ["pelletier"],
    "boucher": ["carnifice", "carnificis", "carnifex"],
    "carnifice": ["boucher"],
    "tisserand": ["textor", "textore", "textoris"],
    "textor": ["tisserand"],
    "meunier": ["molendinario", "molendinarius"],
    "forgeron": ["faber", "fabro", "fabri"],
    "faber": ["forgeron"],
    # --- Prénoms historiques ---
    "ulric": ["ulrico", "ulricus"],
    "ulrico": ["ulric", "utric"],
    "utric": ["ulrico", "ulricus"],
    # --- Saint / Bienheureux ---
    # In medieval charters, "beatus/beata" (blessed) is used interchangeably
    # with "sanctus/sancta" for saints.  We map both forms to ensure variant
    # keyword matching catches "ecclesia beati Petri" ↔ "Saint-Pierre" etc.
    "saint": ["sanctus", "sancti", "sancto", "beatus", "beati", "beato"],
    "sainte": ["sancta", "sanctae", "beata", "beate"],
    "beatus": ["saint", "sanctus", "sancti"],
    "beati": ["saint", "sancti", "sanctus"],
    "beato": ["saint", "sancto", "sanctus"],
    "beata": ["sainte", "sancta", "sanctae"],
    "beate": ["sainte", "sanctae", "sancta"],
}

_LATIN_FRENCH_JSON_PATH = os.path.join(
    os.path.dirname(__file__) or ".", "latin_french_equiv.json"
)


def _load_and_merge_latin_french_dict() -> dict[str, list[str]]:
    """Load the auto-extracted JSON dictionary and merge with seed entries."""
    merged: dict[str, list[str]] = {}
    for k, v in LATIN_FRENCH_EQUIV.items():
        merged[k] = list(v)

    json_path = _LATIN_FRENCH_JSON_PATH
    if os.path.isfile(json_path):
        try:
            with open(json_path, encoding="utf-8") as f:
                auto_dict = json.load(f)
            count_new = 0
            for k, vals in auto_dict.items():
                k = k.lower().strip()
                if k not in merged:
                    merged[k] = []
                    count_new += 1
                existing = set(merged[k])
                for v in vals:
                    v = v.lower().strip()
                    if v not in existing and v != k:
                        merged[k].append(v)
                        existing.add(v)
            print(
                f"  📖 Loaded latin_french_equiv.json: {len(auto_dict)} entries"
                f" (+{count_new} new, merged → {len(merged)} total)"
            )
        except Exception as e:
            print(f"  ⚠ Could not load {json_path}: {e}")
    else:
        print(
            f"  📖 No latin_french_equiv.json found — using {len(merged)} hardcoded entries only"
        )

    return merged


LATIN_FRENCH_EQUIV_MERGED: dict[str, list[str]] = _load_and_merge_latin_french_dict()


# ============================================================
# Label processing functions
# ============================================================

EXPLODE_MULTI_PERSON_LABELS = True


def clean_item_label(item_label: str) -> str:
    s = str(item_label)
    s = s.split("--")[0].split(";")[0]
    s = re.sub(r"\s*\(\d+\)\s*$", "", s)  # strip occurrence suffix (N)
    s = re.sub(r"(?:,\s*\d+)+\.?\s*$", "", s).strip()
    s = s.rstrip(".")
    return s.strip()


def resolve_hierarchical_label(
    item_label: str, df: "pd.DataFrame | None" = None, row_index: int = -1
) -> str:
    s = str(item_label).strip()
    if not s.startswith(("\u2014", "\u2013", "--", "- ")):
        return s
    if df is None or row_index <= 0:
        return s
    for prev_i in range(row_index - 1, max(row_index - 50, -1), -1):
        if prev_i not in df.index:
            continue
        prev_label = str(df.at[prev_i, "item_label"]).strip()
        if not prev_label.startswith(("\u2014", "\u2013", "--", "- ")):
            parent_name = clean_item_label(prev_label)
            return f"{parent_name}, {s.lstrip('\u2014\u2013- ').strip()}"
    return s


def extract_all_name_forms(item_label: str) -> list[str]:
    """Retourne toutes les formes du label, y compris les variantes séparées par ' ; '.
    Ex: 'Ballencurtis ; Balencuria ; Ballancourt (Seine-et-Oise)' → 3 formes distinctes.
    Les virgules à l'intérieur des parenthèses ne sont pas interprétées comme séparateurs.
    """
    raw = str(item_label).split("--")[0].strip()
    segments = [v.strip() for v in raw.split(";")]
    names: list[str] = []
    seen: set[str] = set()
    for segment in segments:
        # Splitter sur virgule en ignorant celles à l'intérieur des parenthèses
        parts: list[str] = []
        depth = 0
        buf: list[str] = []
        for ch in segment:
            if ch == "(":
                depth += 1
                buf.append(ch)
            elif ch == ")":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(buf).strip().rstrip("."))
                buf = []
            else:
                buf.append(ch)
        if buf:
            parts.append("".join(buf).strip().rstrip("."))

        for p in parts:
            p = p.strip()
            if re.fullmatch(r"\d+", p):
                continue
            if len(p) < 2:
                continue
            paren = re.findall(r"\(([^)]+)\)", p)
            base = re.sub(r"\([^)]*\)", "", p).strip()
            if base and base not in seen:
                seen.add(base)
                names.append(base)
            for pp in paren:
                pp = pp.strip()
                if pp and pp not in seen:
                    seen.add(pp)
                    names.append(pp)
    return names


def label_keywords_extended(item_label: str):
    forms = extract_all_name_forms(item_label)
    all_kws: list[str] = []
    stems: list[str] = []
    seen: set[str] = set()
    for form in forms:
        n = norm(form)
        toks = [t for t in re.split(r"[^a-z0-9]+", n) if len(t) >= 3]
        for t in toks:
            if t not in seen:
                seen.add(t)
                all_kws.append(t)
            st = latin_stem(t)
            if st and st not in seen and len(st) >= 3:
                seen.add(st)
                stems.append(st)
    root = all_kws[0][:6] if all_kws else ""
    return all_kws, stems, root


def extract_candidate_nums_from_str(candidates_str: str) -> list[int]:
    """Extract act sequential numbers from a space-separated list of act IDs."""
    ids = str(candidates_str or "").strip().split()
    out: list[int] = []
    seen: set[int] = set()
    for aid in ids:
        n = _ACT_ID_TO_SEQ.get(aid)
        if n is None:
            m = re.search(r"(\d+)$", aid)
            if m:
                n = int(m.group(1))
        if n is not None and n not in seen:
            seen.add(n)
            out.append(n)
    if not out:
        for n_str in re.findall(r"(\d+)", str(candidates_str or "")):
            try:
                n = int(n_str)
                if n not in seen:
                    seen.add(n)
                    out.append(n)
            except ValueError:
                pass
    return out


def page_num_from_page_code(page_code: str) -> int | None:
    m = re.match(r"t\d+_p(\d+)", str(page_code or ""))
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", str(page_code or ""))
    return int(m.group(1)) if m else None


def explode_label_for_page(item_label: str, page_num: int | None) -> str:
    """Extract the sub-person label for a specific page from a multi-person item_label."""
    if page_num is None or not EXPLODE_MULTI_PERSON_LABELS:
        return item_label

    s = str(item_label or "").strip()

    raw_parts = re.split(r";", s)

    parts: list[str] = []
    current = raw_parts[0].strip()
    for rp in raw_parts[1:]:
        rp = rp.strip()
        if rp.startswith(("\u2014", "\u2013", "--", "-")):
            parts.append(current)
            current = rp.lstrip("\u2014\u2013- ").strip()
        else:
            current += "; " + rp
    parts.append(current)

    if len(parts) <= 1:
        return item_label

    first_part = parts[0].strip()
    family_name = ""
    fm = re.match(
        r"^([A-Z\u00C0-\u0178][\w\u00C0-\u00FF\u0100-\u017F'-]*(?:\s+[\w\u00C0-\u00FF\u0100-\u017F'-]+)*?)\s*\(",
        first_part,
    )
    if fm:
        family_name = fm.group(1).strip()
    else:
        fm2 = re.match(
            r"^([A-Z\u00C0-\u0178][\w\u00C0-\u00FF\u0100-\u017F'-]+)", first_part
        )
        if fm2:
            family_name = fm2.group(1).strip()

    for i, part in enumerate(parts):
        nums = {int(n) for n in re.findall(r"\b(\d{1,4})\b", part)}
        if page_num in nums:
            name_part = re.sub(r"(?:,\s*)?\b\d{1,4}\b(?=[,;\s]|$)", "", part).strip()
            name_part = re.sub(r"[,;\s]+$", "", name_part).strip()
            name_part = name_part.lstrip("\u2014\u2013- ").strip()

            if not name_part:
                return item_label

            if i == 0:
                return name_part
            else:
                has_preposition = bool(
                    re.search(
                        r"\b(?:de|du|des|le|la|les)\s+[A-Z\u00C0-\u0178]", name_part
                    )
                    or re.search(r"\bd'[A-Z\u00C0-\u0178]", name_part)
                    or re.search(r"\bl'[A-Z\u00C0-\u0178]", name_part)
                )
                if (
                    family_name
                    and not has_preposition
                    and family_name.lower() not in name_part.lower()
                ):
                    return f"{name_part} de {family_name}"
                return name_part

    return item_label


def prepare_label_for_resolution(
    df: "pd.DataFrame", idx: int
) -> tuple[str, int | None]:
    """Prepare a clean, exploded label for resolution."""
    label_raw = str(df.at[idx, "item_label"])
    page_code = str(df.at[idx, "page_code"]) if "page_code" in df.columns else ""
    page_num = page_num_from_page_code(page_code)

    label_hier = resolve_hierarchical_label(label_raw, df, idx)
    label_exploded = explode_label_for_page(label_hier, page_num)
    label_clean = clean_item_label(label_exploded)

    return label_clean, page_num


def generate_orthographic_variants(label: str) -> list[str]:
    """Generate orthographic variants for medieval/OCR text."""
    variants = [label]
    label_lower = label.lower()

    stripped = strip_accents_keep_len(label)
    if stripped.lower() != label_lower:
        variants.append(stripped)

    for old, new in [("u", "v"), ("v", "u")]:
        if old in label_lower:
            variants.append(label.replace(old, new).replace(old.upper(), new.upper()))

    for old, new in [("i", "j"), ("j", "i")]:
        if old in label_lower:
            variants.append(label.replace(old, new).replace(old.upper(), new.upper()))

    if "ae" in label_lower:
        variants.append(label_lower.replace("ae", "é"))
    if "é" in label_lower:
        variants.append(label_lower.replace("é", "ae"))

    if "oe" in label_lower:
        variants.append(label_lower.replace("oe", "œ"))

    for old, new in [("rn", "m"), ("m", "rn"), ("cl", "d")]:
        if old in label_lower:
            variants.append(label_lower.replace(old, new))

    words = label_lower.split()
    if len(words) >= 2:
        joined = "".join(words)
        variants.append(joined)
        if len(words) > 2:
            variants.append(words[0] + words[1])

    _norm_label = norm(label)
    _label_toks = [t for t in re.split(r"[^a-z0-9]+", _norm_label) if len(t) >= 3]
    for tok in _label_toks:
        equivs = LATIN_FRENCH_EQUIV_MERGED.get(tok, [])
        for eq in equivs:
            variants.append(eq)

    _label_clean_lower = strip_accents_keep_len(label).lower().strip()
    equivs_full = LATIN_FRENCH_EQUIV_MERGED.get(_label_clean_lower, [])
    for eq in equivs_full:
        variants.append(eq)

    seen: set[str] = set()
    unique: list[str] = []
    for v in variants:
        vl = v.lower()
        if vl not in seen:
            seen.add(vl)
            unique.append(v)
    return unique


# ============================================================
# Semicolon sub-entry splitting helpers
# ============================================================


# Regex to strip tome.page references (e.g. "I. 42," "III. 175,") that
# appear as ref text inside full_text.  Must run BEFORE the digit-only
# strip so the Roman-numeral tome prefix is removed together with the
# page number, preventing accumulation of ". I. I. I…" in labels.
_TOME_PAGE_REF_RE = re.compile(
    r"\b(?:VIII|VII|VI|IV|V|IX|X|III|II|I)\s*\.\s*\d{1,4}\b[.,]?\s*"
)


def _extract_head_and_preposition(first_segment_text: str) -> tuple[str, str]:
    s = _TOME_PAGE_REF_RE.sub("", str(first_segment_text or ""))
    s = re.sub(r"\b\d{1,4}\b[.,]?\s*", "", s).strip()
    s = re.sub(r"[.,;:\s]+$", "", s).strip()

    m = re.match(r"^(.+?)\s*\(([^)]*)\)", s)
    if m:
        head_raw = m.group(1).strip().rstrip(",")
        paren = m.group(2).strip()
        head = re.split(r",\s*|\s+ou\s+", head_raw)[0].strip()
        prep_m = re.search(r"\b(de|d'|du|des|le|la|les)\s*$", paren)
        if prep_m:
            return (head, prep_m.group(1))
        return (head, "")

    parts = s.split(",")
    head_raw = parts[0].strip()
    head = re.split(r"\s+ou\s+", head_raw)[0].strip()
    return (head, "")


def _clean_segment_text(seg_text: str) -> str:
    s = str(seg_text or "")
    s = _TOME_PAGE_REF_RE.sub("", s)
    # Strip page abbreviations: pp., pp, p.
    s = re.sub(r"\bpp?\.?\s*", "", s)
    # Strip bare uppercase Roman numerals (LXXIII, XCIII etc.)
    s = re.sub(r"\b[XIVLC]{2,}\b[.,]?\s*", "", s)
    s = re.sub(r"\b\d{1,4}\b[.,]?\s*", "", s)
    s = re.sub(r"\(note\)", "", s, flags=re.I)
    # Collapse residual comma sequences from removed refs/page numbers
    s = re.sub(r",(\s*,)+", ",", s)
    s = s.strip()
    s = re.sub(r"[.,;:\s]+$", "", s)
    # When multiple parenthesized Latin variant names remain in a segment,
    # keep only the last — it is the variant closest to the current ref.
    # e.g. "(Chaciacum), (Checiacum)" → "(Checiacum)"
    _paren_latin = list(
        re.finditer(r"\([A-Z\u00C0-\u0178][a-z\u00e0-\u00ff]{2,}\w*\)", s)
    )
    if len(_paren_latin) >= 2:
        s = s[_paren_latin[-1].start() :].strip()
        s = re.sub(r"[.,;:\s]+$", "", s)
    return s.strip()


def _build_subentry_label(
    clean_text: str, head_name: str, preposition: str, is_first: bool
) -> str:
    s = clean_text.strip()
    if not s:
        return head_name

    if is_first:
        return re.sub(r"[\u2014\u2013]", head_name, s)

    s = re.sub(r"^[\u2014\u2013\-]\s*", "", s).strip()

    if "\u2014" in s or "\u2013" in s:
        s = s.replace("\u2014", head_name).replace("\u2013", head_name)

    if head_name.lower() in s.lower():
        return s

    has_own_prep = bool(
        re.search(r"\b(?:de|du|des)\s+[A-Z\u00C0-\u0178]", s)
        or re.search(r"\bd'[A-Z\u00C0-\u0178]", s)
        or re.search(r"\bl'[A-Z\u00C0-\u0178]", s)
    )

    first_alpha = next((c for c in s if c.isalpha()), "")

    if first_alpha and first_alpha.isupper():
        if has_own_prep:
            return s
        if preposition:
            if preposition.endswith("'"):
                return f"{s} {preposition}{head_name}"
            else:
                return f"{s} {preposition} {head_name}"
        else:
            return f"{head_name}, {s}"
    else:
        return f"{head_name}, {s}"


def _determine_ref_subentry(full_text: str, char_pos: int) -> tuple[str, bool]:
    prefix = full_text[:char_pos]

    if ";" not in prefix:
        return (_clean_segment_text(prefix), True)

    parts = prefix.split(";")

    for i in range(len(parts) - 1, -1, -1):
        clean = _clean_segment_text(parts[i])
        if clean:
            return (clean, i == 0)

    return (_clean_segment_text(prefix), True)


_COLON_SEP_RE = re.compile(r"(?<=\d):(?=\s*(?:[—–]|[A-Z]))")
# Em-dash / en-dash as sub-entry separator (e.g. Chartres persons table):
#   "...I. 5. — episcopus Carnotensis, I. 1,..."  →  "...I. 5. ; episcopus Carnotensis, I. 1,..."
_EMDASH_SEP_RE = re.compile(r"(?<=\.)\s*[—–]\s+")


def split_item_by_semicolons(
    full_text: str,
    ref_positions: list[tuple],
) -> dict[int, str]:
    full_text = _COLON_SEP_RE.sub(";", full_text)
    full_text = _EMDASH_SEP_RE.sub("; ", full_text)

    if ";" not in full_text:
        return {}

    if not ref_positions:
        return {}

    first_semi_pos = full_text.index(";")
    first_part = full_text[:first_semi_pos]
    head_name, preposition = _extract_head_and_preposition(first_part)
    if not head_name:
        return {}

    ref_labels: dict[int, str] = {}
    for ref_idx, (ref_elem, char_pos) in enumerate(ref_positions):
        clean_text, is_first = _determine_ref_subentry(full_text, char_pos)

        if not clean_text:
            ref_labels[ref_idx] = head_name
            continue

        label = _build_subentry_label(clean_text, head_name, preposition, is_first)
        ref_labels[ref_idx] = label

    return ref_labels


# ============================================================
# Compound-item parser (replaces split_item_by_semicolons for
# em-dash-separated sub-entries in Chartres-style person tables)
# ============================================================

_COMPOUND_TOME_RE = re.compile(r"(?:^|[,.\s;:])\s*(VII|VI|IV|V|III|II|I)\s*[.,;:]\s*")
_COMPOUND_TRAILING_TOME_RE = re.compile(
    r"[,.\s;:]+(?:VII|VI|IV|V|III|II|I)\s*[.,;:\s]*$"
)
_COMPOUND_REF_MARKER_RE = re.compile(r"\x00REF(\d+)\x00")


def _walk_item_tokens(item_elem: "ET.Element") -> list:
    """Flatten an <item> into [('text', str) | ('ref', Element)] tokens."""
    ns = TEI
    tokens: list = []

    def _walk(el, is_root: bool = False):
        if el.tag == f"{ns}ref":
            tokens.append(("ref", el))
            if el.tail:
                tokens.append(("text", el.tail))
            return
        if el.tag == f"{ns}hi":
            txt = "".join(el.itertext()).strip()
            if txt:
                tokens.append(("text", txt))
            if el.tail:
                tokens.append(("text", el.tail))
            return
        if el.tag == f"{ns}list":
            return
        if el.text:
            tokens.append(("text", el.text))
        for child in el:
            _walk(child)
        if not is_root and el.tail:
            tokens.append(("text", el.tail))

    _walk(item_elem, is_root=True)
    return tokens


def _extract_compound_head(item_elem: "ET.Element") -> str:
    """Head name from <hi rend='sc'>, chaining hyphenated multi-hi compounds."""
    ns = TEI
    parts: list[str] = []
    for child in item_elem:
        if child.tag == f"{ns}hi" and child.get("rend") == "sc":
            txt = "".join(child.itertext()).strip()
            if txt:
                parts.append(txt)
            tail = (child.tail or "").strip()
            if tail == "-":
                continue  # next <hi> continues the compound name
            elif child.tail and child.tail.startswith("-"):
                m = re.match(r"(-[A-Za-z\u00C0-\u024F\-]+)", child.tail)
                if m:
                    parts.append(m.group(1).lstrip("-"))
            break
        elif child.tag == f"{ns}hi":
            txt = "".join(child.itertext()).strip()
            if txt:
                parts.append(txt)
            break
        elif child.tag in (f"{ns}pb", f"{ns}note", f"{ns}milestone", f"{ns}lb"):
            continue  # skip structural elements before the head name
        else:
            break
    if not parts:
        hi = item_elem.find(f"{ns}hi")
        if hi is not None:
            return "".join(hi.itertext()).strip()
        return ""
    return "-".join(parts)


def _parse_segment_label(seg_text: str) -> tuple[str, int | None]:
    """Extract (clean_label, tome_number) from text before the first ref marker."""
    text = seg_text.rstrip()
    tome_num = None
    for m in _COMPOUND_TOME_RE.finditer(text):
        tome_num = ROMAN_TO_INT.get(m.group(1))
    clean = _COMPOUND_TRAILING_TOME_RE.sub("", text).strip()
    clean = re.sub(r"[,;\s.:]+$", "", clean).strip()
    return clean, tome_num


def _compound_ref_labels(item_elem: "ET.Element") -> dict[int, str]:
    """Parse a compound <item> and return {id(ref_element): label} for each <ref>.

    Handles em-dash-separated sub-entries and compound hyphenated head names.
    Returns an empty dict if no refs are found (caller falls back to old logic).
    Only activates for Chartres-style items that have a <hi rend="sc"> head.
    """
    # Guard: only activate for items with <hi rend="sc"> (Chartres-style compound heads)
    ns = TEI
    if not any(
        child.tag == f"{ns}hi" and child.get("rend") == "sc" for child in item_elem
    ):
        return {}
    head_name = _extract_compound_head(item_elem)
    tokens = _walk_item_tokens(item_elem)

    # Build combined text with markers
    parts: list[str] = []
    ref_map: dict[str, "ET.Element"] = {}
    idx = 0
    for ttype, content in tokens:
        if ttype == "ref":
            marker = f"\x00REF{idx}\x00"
            parts.append(marker)
            ref_map[marker] = content
            idx += 1
        else:
            parts.append(content)
    combined = "".join(parts)

    if not ref_map:
        return {}

    # Split by em-dash
    sub_parts = re.split(r"\s*\u2014\s*", combined)

    result: dict[int, str] = {}  # id(ref_element) → label

    for si, part in enumerate(sub_parts):
        # Truncate at "Voir" cross-reference indicator (but keep refs before it)
        voir_match = re.search(r"\bVoir\b", part, re.IGNORECASE)
        if voir_match:
            part = part[: voir_match.start()]
        first_ref = _COMPOUND_REF_MARKER_RE.search(part)
        if not first_ref:
            continue

        text_before = part[: first_ref.start()]
        ref_section = part[first_ref.start() :]

        label_text, current_tome = _parse_segment_label(text_before)

        if si == 0:
            label = label_text if label_text else head_name
        else:
            label = f"{head_name}, {label_text}" if label_text else head_name
        label = re.sub(r"\s{2,}", " ", label).strip()

        # Walk ref section to track tome changes and assign labels
        segments = _COMPOUND_REF_MARKER_RE.split(ref_section)
        for seg_i, seg in enumerate(segments):
            if seg_i % 2 == 0:
                for m in _COMPOUND_TOME_RE.finditer(seg):
                    current_tome = ROMAN_TO_INT.get(m.group(1))
            else:
                ridx = int(seg)
                marker = f"\x00REF{ridx}\x00"
                ref_el = ref_map[marker]
                result[id(ref_el)] = label

    return result


# ============================================================
# Act / XML loading functions
# ============================================================


def _find_all(root, tag_path: str):
    """Cross-compatible findall for lxml (xpath) and stdlib (findall)."""
    if USING_LXML:
        return root.xpath(tag_path, namespaces=NS)
    return root.findall(tag_path.replace("tei:", TEI))


def _detect_tome_from_filename(xml_path: str) -> int | None:
    stem = Path(xml_path).stem
    m = re.search(r"_(\d+)$", stem)
    if m:
        return int(m.group(1))
    return None


def _detect_tome_from_pb(root) -> int | None:
    for pb in root.iter(f"{TEI}pb"):
        t = pb.get("t")
        if t and t.isdigit():
            return int(t)
    return None


def _collect_witness_texts(art_element) -> list[str]:
    seen: set[str] = set()
    texts: list[str] = []
    for w in art_element.findall(f".//{TEI}witness"):
        raw = " ".join("".join(w.itertext()).split()).strip()
        if raw and raw not in seen:
            seen.add(raw)
            texts.append(raw)
    return texts


def strip_editorial_metadata(text: str, witness_texts: list[str] | None = None) -> str:
    if witness_texts:
        for wt in witness_texts:
            text = text.replace(wt, "")
    return text.strip()


def _format_pb_page_key(pn: str, tome: int) -> str:
    """Convert a ``<pb n="...">`` value to a normalised page key like ``t1_p067``."""
    tpn = re.match(r"t(\d+)_p(\d+)", pn)
    vp = re.match(r"(\d+)_(\d+)", pn) if not tpn else None
    if tpn:
        return f"t{int(tpn.group(1))}_p{int(tpn.group(2)):03d}"
    if vp:
        return f"t{int(vp.group(1))}_p{int(vp.group(2)):03d}"
    pi = re.search(r"(\d+)", pn)
    if pi:
        return f"t{tome}_p{int(pi.group(1)):03d}"
    return f"t{tome}_p{pn}"


def _build_text_with_pb_offsets(
    art, tome: int, witness_texts: list[str] | None = None
) -> tuple[str, dict[str, int], list[str]]:
    """Build whitespace-normalised act text **and** record ``<pb>`` char offsets.

    Returns ``(text, pb_offsets, pb_values)`` where:

    * *text* is identical to the old ``" ".join("".join(art.itertext()).split())``
      with ``strip_editorial_metadata`` applied;
    * *pb_offsets* maps each ``page_key`` to its character offset inside *text*
      (the position of the first character of that page's content);
    * *pb_values* is the ordered list of page_keys (same as old ``_pb_values``).
    """
    PB_TAG = f"{TEI}pb"

    # ── walk tree, collect text fragments and pb markers in order ──
    items: list[tuple[str, str]] = []  # ('text', content) | ('pb', page_key)

    def _walk(elem):
        # Skip non-element nodes (XML comments, processing instructions)
        # Their .tail is emitted by the parent's child-iteration loop.
        if not isinstance(elem.tag, str):
            return
        if elem.tag == PB_TAG:
            pn = elem.get("n")
            if pn:
                items.append(("pb", _format_pb_page_key(pn, tome)))
        if elem.text:
            items.append(("text", elem.text))
        for child in elem:
            _walk(child)
            if child.tail:
                items.append(("text", child.tail))

    _walk(art)

    # ── raw text (text fragments only) + pb positions in raw ──
    raw_parts: list[str] = []
    pb_at_raw: list[tuple[str, int]] = []  # (page_key, raw_char_offset)
    pb_values: list[str] = []
    cur = 0
    for typ, val in items:
        if typ == "pb":
            pb_at_raw.append((val, cur))
            pb_values.append(val)
        else:
            raw_parts.append(val)
            cur += len(val)
    raw = "".join(raw_parts)

    # ── whitespace-normalise (≡ " ".join(raw.split())) + position mapping ──
    norm_chars: list[str] = []
    in_ws = True  # treat start as "in leading whitespace"
    norm_len = 0
    pi = 0  # sweep index into pb_at_raw

    for i, ch in enumerate(raw):
        if ch.isspace():
            # Record any pb falling on this whitespace position
            while pi < len(pb_at_raw) and pb_at_raw[pi][1] <= i:
                pb_at_raw[pi] = (pb_at_raw[pi][0], -1, norm_len)  # type: ignore[assignment]
                pi += 1
            in_ws = True
        else:
            if in_ws and norm_len > 0:
                norm_chars.append(" ")
                norm_len += 1
            # Record any pb falling at exactly this position (after the space)
            while pi < len(pb_at_raw) and pb_at_raw[pi][1] <= i:
                pb_at_raw[pi] = (pb_at_raw[pi][0], -1, norm_len)  # type: ignore[assignment]
                pi += 1
            norm_chars.append(ch)
            norm_len += 1
            in_ws = False

    # Any remaining pbs at the very end
    while pi < len(pb_at_raw):
        pb_at_raw[pi] = (pb_at_raw[pi][0], -1, norm_len)  # type: ignore[assignment]
        pi += 1

    canonical = "".join(norm_chars)

    # Collect mapped norm positions
    pb_norm: dict[str, int] = {}
    for entry in pb_at_raw:
        pk = entry[0]
        npos = entry[2]  # type: ignore[misc]
        if pk not in pb_norm:  # keep first occurrence
            pb_norm[pk] = npos

    # ── apply strip_editorial_metadata ──
    if witness_texts:
        for wt in witness_texts:
            while True:
                pos = canonical.find(wt)
                if pos < 0:
                    break
                end = pos + len(wt)
                canonical = canonical[:pos] + canonical[end:]
                for pk in pb_norm:
                    if pb_norm[pk] >= end:
                        pb_norm[pk] -= len(wt)
                    elif pb_norm[pk] > pos:
                        pb_norm[pk] = pos

    # Handle possible leading/trailing whitespace after metadata stripping
    leading = len(canonical) - len(canonical.lstrip())
    if leading:
        canonical = canonical[leading:]
        for pk in pb_norm:
            pb_norm[pk] = max(0, pb_norm[pk] - leading)
    canonical = canonical.rstrip()

    return canonical, pb_norm, pb_values


# Extra chars on each side of a page slice for scoring/citation
PAGE_CONTEXT_MARGIN = 50


def get_page_text_bounds(
    act: dict, page_code: str, margin: int = PAGE_CONTEXT_MARGIN
) -> tuple[int, int] | None:
    """Return ``(start, end)`` character bounds in *act["text"]* for *page_code*.

    Returns ``None`` when the page cannot be located (caller should fall back
    to the full act text).  The bounds include a configurable ``margin`` on
    each side so that keywords near a page boundary are not lost.
    """
    offsets: dict[str, int] | None = act.get("_pb_offsets")
    if not offsets or page_code not in offsets:
        return None

    page_start = offsets[page_code]
    text_len = len(act["text"])

    # Find the next pb offset strictly after page_start
    next_start = text_len
    for pk, off in offsets.items():
        if off > page_start and off < next_start:
            next_start = off

    start = max(0, page_start - margin)
    end = min(text_len, next_start + margin)
    return (start, end)


def load_acts_multi(xml_paths: list[str], tome_overrides: dict[str, int] | None = None):
    """Load acts from multiple TEI XML files."""
    if tome_overrides is None:
        tome_overrides = {}

    acts_by_num: dict = {}
    page_to_acts: dict[str, list[int]] = {}
    _ACT_ID_TO_SEQ.clear()
    seq_counter = 0

    for xml_path in xml_paths:
        if not os.path.exists(xml_path):
            print(f"{R}❌ XML introuvable: {xml_path}{W}")
            continue

        print(f"{B}📖 Loading / indexing XML: {xml_path}{W}")
        if USING_LXML:
            parser = ET.XMLParser(recover=True, encoding="utf-8")
            tree = ET.parse(xml_path, parser=parser)
        else:
            tree = ET.parse(xml_path)
        root = tree.getroot()

        tome = tome_overrides.get(xml_path)
        if tome is None:
            tome = _detect_tome_from_filename(xml_path)
        if tome is None:
            tome = _detect_tome_from_pb(root)
        if tome is None:
            tome = 1
            print(f"{Y}⚠️  Could not detect tome for {xml_path}, assuming tome 1{W}")
        else:
            print(f"{B}   Tome detected: {tome}{W}")

        file_act_count = 0

        for art in _find_all(root, './/tei:text[@subtype="article"]'):
            full_id = art.get(f"{XML_NS}id") or art.get("id")
            if not full_id:
                continue
            if not re.search(r"\d+(?:[a-z]|bis)?$", str(full_id), re.IGNORECASE):
                continue
            seq_counter += 1
            num = seq_counter

            body_elems = art.findall(f".//{TEI}body")
            body_text = ""
            if body_elems:
                body_text = " ".join("".join(body_elems[0].itertext()).split())

            front_text = ""
            for arg_elem in art.findall(f".//{TEI}front//{TEI}argument"):
                front_text += " " + " ".join("".join(arg_elem.itertext()).split())
            front_text = front_text.strip()

            witness_texts = _collect_witness_texts(art)

            # Build text + <pb> character offsets in one pass
            combined, pb_offsets, act_pb_values = _build_text_with_pb_offsets(
                art, tome, witness_texts
            )
            if not combined:
                continue

            for pk in act_pb_values:
                page_to_acts.setdefault(pk, [])
                if num not in page_to_acts[pk]:
                    page_to_acts[pk].append(num)

            _ACT_ID_TO_SEQ[full_id] = num

            # Note-free text: same as combined but with <note> descendants stripped
            text_no_notes = _itertext_skip_notes(art)
            text_no_notes = strip_editorial_metadata(text_no_notes, witness_texts)

            acts_by_num[num] = {
                "num": num,
                "full_id": full_id,
                "text": combined,
                "text_body": body_text,
                "text_front": front_text,
                "text_no_notes": text_no_notes,
                "text_norm": norm(combined),
                "text_body_norm": norm(body_text),
                "text_no_notes_norm": norm(text_no_notes),
                "_pb_values": act_pb_values,
                "_pb_offsets": pb_offsets,
            }
            file_act_count += 1

        print(f"{G}✅ {file_act_count} acts loaded from tome {tome}.{W}")

    print(
        f"{G}✅ Total: {len(acts_by_num)} acts loaded across {len(xml_paths)} file(s).{W}"
    )
    print(f"{G}✅ Page→act map: {len(page_to_acts)} pages indexed.{W}\n")
    return acts_by_num, page_to_acts


# ============================================================
# Index extraction functions
# ============================================================

ROMAN_TO_INT = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7}

_BARE_REF_RE = re.compile(r"^(\d{1,4})(?=[,;.\s:\)\u2014\u2013]|$)")


class _SyntheticRef:
    """Lightweight stand-in for a real <ref> element (bare page numbers in tail text)."""

    def __init__(self, text: str):
        self.text = text
        self._attrs: dict[str, str] = {}

    def get(self, key: str, default: str = "") -> str:
        return self._attrs.get(key, default)


def detect_page_format(page_to_acts: dict[str, list[int]]) -> str:
    for pg in page_to_acts:
        if re.match(r"t\d+_p\d+", str(pg)):
            return "multi_tome"
    for pg in page_to_acts:
        if re.match(r"\d+_\d{3,}", str(pg)):
            return "vol_page"
    return "simple"


def detect_act_prefixes(acts_by_num: dict) -> set[str]:
    prefixes: set[str] = set()
    for act in acts_by_num.values():
        m = re.match(r"(.+?)_\d+[a-zA-Z]?$", act["full_id"])
        if m:
            prefixes.add(m.group(1))
    return prefixes


def page_code_to_pbN(page_code: str) -> int:
    m = re.match(r"t(\d+)_p(\d+)", page_code)
    if m:
        return int(m.group(1)) * 1000 + int(m.group(2))
    m = re.match(r"(\d+)_(\d+)", page_code)
    if m:
        return int(m.group(1)) * 10000 + int(m.group(2))
    try:
        return int(re.sub(r"[^\d]", "", page_code) or "0")
    except ValueError:
        return 0


def infer_tome_from_text(text: str) -> int | None:
    matches = list(re.finditer(r"\b(VII|VI|IV|V|III|II|I)\s*\.", text))
    if not matches:
        return None
    roman = matches[-1].group(1)
    return ROMAN_TO_INT.get(roman)


def _resolve_vol_page(page_num: int, page_to_acts: dict[str, list[int]]) -> str:
    vols: set[str] = set()
    for k in page_to_acts:
        m = re.match(r"(\d+)_", k)
        if m:
            vols.add(m.group(1))
    for v in sorted(vols):
        key = f"{v}_{page_num:04d}"
        if key in page_to_acts:
            return key
    if vols:
        v = sorted(vols)[0]
        return f"{v}_{page_num:04d}"
    return str(page_num)


def _serialize_item_with_refs(item_elem):
    """Walk <item>, build full text and locate each <ref> with its preceding text."""
    pieces: list[str] = []
    label_pieces: list[str] = []
    ref_positions: list[tuple] = []

    def _walk(el, is_root: bool = False, in_ref: bool = False):
        # Commentaires et PI : leur contenu n'est pas du texte d'index.
        # Sans ce garde, un <!-- <ref .../> --> laisse sa source dans le label
        # et fausse l'appariement (bug mesuré sur NDRC-AB : 100 lignes / 689).
        if not isinstance(el.tag, str):
            if el.tail:
                pieces.append(el.tail)
                if not in_ref:
                    label_pieces.append(el.tail)
            return

        if el.tag == f"{TEI}ref":
            pos = sum(len(p) for p in pieces)
            ref_positions.append((el, pos))
            if el.text:
                pieces.append(el.text)
            for child in el:
                _walk(child, in_ref=True)
            if el.tail:
                tail = el.tail
                m = _BARE_REF_RE.match(tail)
                if m:
                    bare_num = m.group(1)
                    syn_pos = sum(len(p) for p in pieces)
                    ref_positions.append((_SyntheticRef(bare_num), syn_pos))
                pieces.append(tail)
                label_pieces.append(tail[len(m.group(0)) :] if m else tail)
            return

        # Skip nested <list> elements — their child <item>s are discovered
        # independently by findall(".//{TEI}item") and processed with a
        # parent-prefix prepended to their label.
        if el.tag == f"{TEI}list":
            return

        if is_root:
            if el.text:
                pieces.append(el.text)
                label_pieces.append(el.text)
        else:
            if el.text:
                pieces.append(el.text)
                if not in_ref:
                    label_pieces.append(el.text)

        for child in el:
            _walk(child, in_ref=in_ref)

        if not is_root and el.tail:
            pieces.append(el.tail)
            if not in_ref:
                label_pieces.append(el.tail)

    _walk(item_elem, is_root=True)
    full_text = "".join(pieces)
    label_text = "".join(label_pieces)
    return full_text, ref_positions, label_text


def extract_index_entries(
    xml_path: str,
    acts_by_num: dict,
    page_to_acts: dict[str, list[int]],
    keep_empty_candidates: bool = False,
    dedup: bool = False,
) -> list[dict]:
    """Parse index sections of a TEI XML and produce one row per (item, page-reference) pair."""
    if USING_LXML:
        parser = ET.XMLParser(recover=True, encoding="utf-8")
        tree = ET.parse(xml_path, parser=parser)
    else:
        tree = ET.parse(xml_path)
    root = tree.getroot()

    idx_containers: list = []
    seen_ids: set[int] = set()

    # Keywords that indicate a div type='table' is a genuine name/person index
    # rather than a table of contents or folio concordance.
    _TABLE_INDEX_KW = ("nom", "alphabét", "alphabetiq", "personn", "lieu", "analytiq")

    for dtype in ("index", "table", "indexnominum"):
        for d in root.findall(f".//{TEI}div[@type='{dtype}']"):
            if dtype == "table":
                _h = d.find(f"{TEI}head")
                _ht = "".join(_h.itertext()).lower() if _h is not None else ""
                if not any(kw in _ht for kw in _TABLE_INDEX_KW):
                    _ht_short = _ht.strip()[:80] if _ht else "(no head)"
                    print(f"{Y}⏭️  Skipping non-index table section: {_ht_short!r}{W}")
                    continue
            idx_containers.append(d)
            seen_ids.add(id(d))

    for lst in root.findall(f".//{TEI}list[@type='index']"):
        parent = lst
        already = False
        while parent is not None:
            if id(parent) in seen_ids:
                already = True
                break
            try:
                parent = parent.getparent()
            except AttributeError:
                break
        if not already:
            idx_containers.append(lst)
            seen_ids.add(id(lst))

    if not idx_containers:
        for grp in root.iter(f"{TEI}group"):
            for head in grp.findall(f"{TEI}head"):
                head_text = "".join(head.itertext()).strip().upper()
                if "INDEX" in head_text:
                    for lst in grp.findall(f".//{TEI}list"):
                        if id(lst) not in seen_ids:
                            idx_containers.append(lst)
                            seen_ids.add(id(lst))
                    if not idx_containers:
                        idx_containers.append(grp)
                        seen_ids.add(id(grp))
                    break
            if idx_containers:
                break

    if not idx_containers:
        print(f"{R}❌ No index sections found in {xml_path}{W}")
        return []

    page_fmt = detect_page_format(page_to_acts)
    act_prefixes = detect_act_prefixes(acts_by_num)
    print(f"{B}📑 Page format: {page_fmt} | Act prefixes: {act_prefixes}{W}")
    print(f"{B}   Index containers found: {len(idx_containers)}{W}")

    def _is_act_id(tgt: str) -> bool:
        tgt = tgt.lstrip("#")
        return any(tgt.startswith(pfx + "_") for pfx in act_prefixes)

    rows: list[dict] = []

    for idx_div in idx_containers:
        # --- P7: skip geographic/topographic index sections ---
        _head_texts = []
        for _h in idx_div.findall(f"{TEI}head"):
            _head_texts.append("".join(_h.itertext()).strip())
        if not _head_texts:
            # Try direct child <list> heads
            for _lst in idx_div.findall(f"{TEI}list"):
                for _h in _lst.findall(f"{TEI}head"):
                    _head_texts.append("".join(_h.itertext()).strip())
        _joined_head = " ".join(_head_texts).lower()
        if any(
            kw in _joined_head
            for kw in ("topograph", "géograph", "geograph", "dictionnaire")
        ):
            print(
                f"{Y}⏭️  Skipping geographic/topographic section: {_head_texts[0][:80]!r}{W}"
            )
            continue
        # --- end P7 filter ---

        items = idx_div.findall(f".//{TEI}item")
        div_type = idx_div.get("type", "list")
        print(f"{B}   [{div_type}] entries found: {len(items)}{W}")

        # Build parent map so we can detect items nested inside
        # <item> > <list> > <item> and prepend the parent's label.
        parent_map: dict = {}
        for p_el in idx_div.iter():
            for c_el in p_el:
                parent_map[c_el] = p_el

        for item in items:
            # Detect nested items: <item> → <list> → <item (current)>
            parent_prefix = ""
            list_parent = parent_map.get(item)
            if list_parent is not None and list_parent.tag == f"{TEI}list":
                item_grandparent = parent_map.get(list_parent)
                if (
                    item_grandparent is not None
                    and item_grandparent.tag == f"{TEI}item"
                ):
                    parent_prefix = (
                        (item_grandparent.text or "").strip().rstrip(",;:. ")
                    )

            full_text, ref_positions, label_text = _serialize_item_with_refs(item)
            full_text_clean = re.sub(r"\s+", " ", full_text).strip()
            label_text_clean = re.sub(r"\s+", " ", label_text).strip()
            label_text_clean = re.sub(r",\s*pp?\..*$", "", label_text_clean).strip()
            # Truncate at first run of consecutive commas (", ,") — residue from
            # removed <ref> content.  Keeps the head name + first variant.
            # e.g. "Gardon (le), (Gaverdonnus), pp. , , ..." → "Gardon (le), (Gaverdonnus)"
            label_text_clean = re.sub(r",\s*,.*$", "", label_text_clean).strip()
            label_text_clean = re.sub(r"[,;:\s.]+$", "", label_text_clean).strip()

            # F2: recover closing parenthesis cut off at <ref> boundary
            if label_text_clean.count("(") > label_text_clean.count(")"):
                # Find the label prefix in full_text and grab up to the matching ')'
                idx = full_text_clean.find(label_text_clean)
                if idx >= 0:
                    rest = full_text_clean[idx + len(label_text_clean) :]
                    cp = rest.find(")")
                    if cp >= 0:
                        recovered = rest[: cp + 1].strip()
                        # Only recover if it's short (a name fragment, not a huge ref list)
                        if len(recovered) < 60:
                            label_text_clean = label_text_clean + recovered
                            label_text_clean = re.sub(
                                r"[,;:\s.]+$", "", label_text_clean
                            ).strip()

            # Prepend parent prefix for nested child items
            if parent_prefix:
                lbl = label_text_clean.lstrip("\u2014\u2013- ").strip()
                label_text_clean = f"{parent_prefix} {lbl}" if lbl else parent_prefix

            if not ref_positions:
                continue

            ref_label_map = split_item_by_semicolons(full_text, ref_positions)

            # --- Compound-item parser: override labels for em-dash sub-entries ---
            compound_labels = _compound_ref_labels(item)
            if compound_labels:
                # Map ref elements (by identity) to new compound labels
                for ref_idx_c, (ref_elem_c, _) in enumerate(ref_positions):
                    new_lbl = compound_labels.get(id(ref_elem_c))
                    if new_lbl is not None:
                        ref_label_map[ref_idx_c] = new_lbl
                # Also update fallback label_text_clean
                first_label = next(iter(compound_labels.values()), None)
                if first_label:
                    label_text_clean = first_label

            # Patch ref_label_map entries with parent prefix too
            if parent_prefix:
                for rk in ref_label_map:
                    val = ref_label_map[rk].lstrip("\u2014\u2013- ").strip()
                    ref_label_map[rk] = (
                        f"{parent_prefix} {val}" if val else parent_prefix
                    )

            current_tome = 1

            for ref_idx, (ref_elem, char_pos) in enumerate(ref_positions):
                if ref_elem.get("type") == "note":
                    continue

                target = ref_elem.get("target", "").strip()
                corresp = ref_elem.get("corresp", "").strip()
                ref_text = (ref_elem.text or "").strip()

                if not ref_text and not target and not corresp:
                    continue

                existing_target = ""
                page_code = ""
                page_num = 0

                pg_match = re.search(r"(\d+)", ref_text)
                if pg_match:
                    page_num = int(pg_match.group(1))

                text_before = full_text[:char_pos]
                tome = infer_tome_from_text(text_before)
                if tome is not None:
                    current_tome = tome

                ref_n_attr = ref_elem.get("n", "").strip()
                ref_n_match = re.match(r"(VII|VI|IV|V|III|II|I)[\-_](\d+)", ref_n_attr)
                if ref_n_match:
                    n_tome = ROMAN_TO_INT.get(ref_n_match.group(1), current_tome)
                    n_page = int(ref_n_match.group(2))
                    current_tome = n_tome
                    page_num = n_page
                    page_code = f"t{n_tome}_p{n_page:03d}"
                elif not page_code and ref_n_attr:
                    # n="NNN-PPP" → act NNN, page PPP  (e.g. S-Magloire T3)
                    _n_num_m = re.match(r"\d+-(\d+)$", ref_n_attr)
                    if _n_num_m:
                        n_page = int(_n_num_m.group(1))
                        page_num = n_page
                        if page_fmt == "multi_tome":
                            page_code = f"t{current_tome}_p{n_page:03d}"
                        else:
                            page_code = str(n_page)

                if target and _is_act_id(target):
                    tgt_clean = target.lstrip("#")
                    if tgt_clean not in ("NON_TROUVE", "ERREUR_API"):
                        existing_target = f"#{tgt_clean}"

                if corresp:
                    cm = re.match(r"#?t(\d+)_p(\d+)", corresp)
                    if cm:
                        t_num = int(cm.group(1))
                        p_num = int(cm.group(2))
                        if not page_code:
                            page_code = f"t{t_num}_p{p_num:03d}"
                        current_tome = t_num
                    else:
                        if not page_code and page_num and page_fmt == "multi_tome":
                            page_code = f"t{current_tome}_p{page_num:03d}"
                        elif not page_code and page_num:
                            page_code = str(page_num)
                    if target and _is_act_id(target):
                        tgt_clean = target.lstrip("#")
                        if tgt_clean not in ("NON_TROUVE", "ERREUR_API"):
                            existing_target = (
                                target if target.startswith("#") else f"#{target}"
                            )
                elif target and not page_code:
                    tgt_clean = target.lstrip("#")
                    if _is_act_id(target) and tgt_clean not in (
                        "NON_TROUVE",
                        "ERREUR_API",
                    ):
                        existing_target = f"#{tgt_clean}"
                        if page_num:
                            if page_fmt == "multi_tome":
                                page_code = f"t{current_tome}_p{page_num:03d}"
                            else:
                                page_code = str(page_num)
                    else:
                        tgt_pg = re.search(r"(\d+)", target)
                        if tgt_pg:
                            page_num = int(tgt_pg.group(1))
                            if page_fmt == "multi_tome":
                                page_code = f"t{current_tome}_p{page_num:03d}"
                            elif page_fmt == "vol_page":
                                page_code = _resolve_vol_page(page_num, page_to_acts)
                            else:
                                page_code = str(page_num)
                        else:
                            continue
                elif not page_code:
                    if page_num:
                        if page_fmt == "multi_tome":
                            page_code = f"t{current_tome}_p{page_num:03d}"
                        elif page_fmt == "vol_page":
                            page_code = _resolve_vol_page(page_num, page_to_acts)
                        else:
                            page_code = str(page_num)

                if not page_code:
                    # Fallback: derive page_code from the act's known location
                    # when the ref target resolves to a known act but no page
                    # could be extracted (e.g. Roche: Roman numeral text only).
                    if existing_target:
                        _act_seq = _ACT_ID_TO_SEQ.get(existing_target.lstrip("#"))
                        if _act_seq and _act_seq in acts_by_num:
                            _act_pages = acts_by_num[_act_seq].get("_pb_values", [])
                            if _act_pages:
                                page_code = _act_pages[0]

                if not page_code:
                    continue

                candidate_acts = page_to_acts.get(page_code, [])
                candidate_ids = [
                    acts_by_num[n]["full_id"]
                    for n in candidate_acts
                    if n in acts_by_num
                ]

                # If existing_target already points to a known act, ensure
                # it is present in candidates so the row is not filtered out
                # (handles cases where the page_code does not exist in
                # page_to_acts but the XML ref already resolves to the act).
                if existing_target:
                    tgt_id = existing_target.lstrip("#")
                    if tgt_id in _ACT_ID_TO_SEQ and tgt_id not in candidate_ids:
                        candidate_ids.append(tgt_id)

                candidates_str = " ".join(candidate_ids)

                existing_n = ""
                if existing_target:
                    em = re.search(r"(\d+)$", existing_target)
                    if em:
                        existing_n = em.group(1)

                pbN = page_code_to_pbN(page_code)

                row_label = ref_label_map.get(ref_idx, label_text_clean)

                rows.append(
                    {
                        "REF": f"#{page_code}",
                        "page_code": page_code,
                        "page_pbN": str(pbN),
                        "item_label": row_label,
                        "candidates": candidates_str,
                        "existing_target": existing_target,
                        "existing_n": existing_n,
                        "matched_act": "",
                        "gemini_reason_match": "",
                        "citation_preuve": "",
                        "gemini_mot": "",
                        "occ_offset": "",
                        "cand_nearest": "",
                        "cand_delta": "",
                        "match_method": "",
                    }
                )

    total_before = len(rows)

    if dedup:
        seen_keys: set[tuple[str, str, str]] = set()
        deduped: list[dict] = []
        for r in rows:
            key = (r["item_label"], r["page_code"], r["existing_target"])
            if key not in seen_keys:
                seen_keys.add(key)
                deduped.append(r)
        dup_count = total_before - len(deduped)
        if dup_count:
            print(
                f"{Y}⚠️  Removed {dup_count} duplicate rows (same item+page+target).{W}"
            )
        rows = deduped
        total_before = len(rows)

    # =================================================================
    # P7 post-processing: label cleanup, occurrence suffixes,
    #     ref_corresp, item_xml_id, clear existing_target
    # =================================================================
    xml_stem = Path(xml_path).stem

    # --- P7a: strip trailing tome markers from item_label ---
    # Matches trailing ". I" ". II" ", III" etc. that are volume indicators.
    # Loop until no more matches (handles stacked markers like ". II, III").
    _TOME_SUFFIX_RE = re.compile(r"[,.;]\s*(VII|VI|IV|V|III|II|I)\.?\s*$")
    # Also strip trailing page abbreviations: ", pp", ", p.", ", pp." etc.
    _PP_SUFFIX_RE = re.compile(r"[,;]\s*pp?\.?\s*$")
    # F5: geographic hints — labels containing these are place names, not person names;
    # we should NOT auto-close their parentheses.
    _GEO_HINTS_RE = re.compile(
        r"Seine|Oise|Marne|Loire|commune de|canton de|arrond\.?"
        r"|chef.lieu|département|province",
        re.I,
    )
    for r in rows:
        label = r["item_label"]
        while True:
            new_label = _TOME_SUFFIX_RE.sub("", label).strip()
            if new_label == label:
                break
            label = new_label
        label = _PP_SUFFIX_RE.sub("", label).strip()
        # F5: auto-close simple person-name parenthesis when source XML lacks ')'
        if label.count("(") > label.count(")"):
            after_last_open = label[label.rfind("(") + 1 :]
            if len(after_last_open) < 60 and not _GEO_HINTS_RE.search(after_last_open):
                label += ")"
        r["item_label"] = label

    # --- P7b: occurrence-counter suffixes ---
    # Applied BEFORE filtering empty candidates, so corresp/t3 refs
    # contribute to the counter (then get removed, keeping correct suffixes).
    # Group rows by base label; 1st occurrence → no suffix,
    # 2nd → " (2)", 3rd → " (3)", etc.
    # Skip for single-tome corpora (suffixes only meaningful for multi-tome).
    # Use page_to_acts keys (derived from actual XML files) to determine tomes,
    # not row page_codes which may contain spurious tome indicators from garbled refs.
    _tome_set = {
        re.match(r"t(\d+)_", k).group(1)
        for k in page_to_acts
        if re.match(r"t(\d+)_", k)
    }
    _is_multi_tome = len(_tome_set) > 1

    # P7b occurrence counting is no longer injected into item_label.
    # Rows with the same label are already distinguishable by page_code,
    # and the (N) suffix was polluting keyword extraction (kw_ratio).
    # The item_xml_id (computed below) groups occurrences correctly.

    # --- Filter empty candidates (after P7b so counters include all refs) ---
    if not keep_empty_candidates:
        total_before = len(rows)
        rows = [r for r in rows if r["candidates"].strip()]
        filtered = total_before - len(rows)
        if filtered:
            print(f"{Y}⚠️  Filtered {filtered} rows with no candidate acts on page.{W}")

    # --- P7c: ref_corresp ---
    for r in rows:
        r["ref_corresp"] = r["page_code"].replace("_p", "_")

    # --- P7d: item_xml_id ---
    def _slugify(s: str) -> str:
        s = unicodedata.normalize("NFD", s)
        s = "".join(c for c in s if unicodedata.category(c) != "Mn")
        s = s.lower()
        s = re.sub(r"[^a-z0-9]+", "_", s)
        return s.strip("_")

    # Collect first page_code for each base label
    _base_first_page: dict[str, str] = {}
    # We strip occurrence suffixes back to get the base for grouping
    # Handles " (N)" format from the deduplication step above.
    _OCC_SUFFIX_RE = re.compile(
        r"\s+\([1-9]\d?\)$"
    )  # 1-99 only (avoids dates like 1158)
    for r in rows:
        base = _OCC_SUFFIX_RE.sub("", r["item_label"]).strip()
        if base not in _base_first_page:
            _base_first_page[base] = r["page_code"]

    for r in rows:
        base = _OCC_SUFFIX_RE.sub("", r["item_label"]).strip()
        first_pc = _base_first_page[base]
        slug = _slugify(base)
        r["item_xml_id"] = f"{xml_stem}_it_{first_pc}__{slug}"

    # --- P7e: existing_target preserved ---
    # existing_target comes from the original XML <ref target> attribute;
    # keeping it lets the matching phase use the known act ID directly.

    print(f"{G}✅ Extracted {len(rows)} index rows from XML.{W}\n")
    return rows


# ============================================================
# Scoring helper functions
# ============================================================


def score_act_for_label(
    act_text_norm: str,
    keywords: list[str],
    root: str,
    stems: list[str] | None = None,
) -> float:
    score = 0.0
    for k in keywords:
        if k and k in act_text_norm:
            score += 1.0
    if root and root in act_text_norm:
        score += 0.5
    if stems:
        for st in stems:
            if st and st in act_text_norm:
                score += 0.4
    return score


def score_act_for_label_fuzzy(
    act_text_norm: str,
    keywords: list[str],
    root: str,
    stems: list[str] | None = None,
) -> float:
    score = score_act_for_label(act_text_norm, keywords, root, stems)
    if score == 0 and keywords:
        words_in_text = set(act_text_norm.split())
        for kw in keywords[:4]:
            best_sim = max(
                (
                    trigram_sim(kw, w)
                    for w in words_in_text
                    if abs(len(w) - len(kw)) <= 3
                ),
                default=0.0,
            )
            if best_sim >= 0.40:
                score += best_sim * 0.35
    return score


def check_term_in_act(act_text_norm: str, item_label: str) -> bool:
    keywords, stems, root = label_keywords_extended(item_label)
    all_terms: set[str] = set()
    if root:
        all_terms.add(root)
    all_terms.update(keywords[:6])
    all_terms.update(stems[:4])
    if not all_terms:
        return True
    for t in all_terms:
        if t in act_text_norm:
            return True
    return False


def check_term_in_neighbor(
    acts_by_num: dict,
    candidate_num: int,
    item_label: str,
    window: int = 3,
) -> tuple[bool, int | None]:
    keywords, stems, root = label_keywords_extended(item_label)
    all_terms: set[str] = set()
    if root:
        all_terms.add(root)
    all_terms.update(keywords[:6])
    all_terms.update(stems[:4])
    if not all_terms:
        return False, None
    for offset in range(1, window + 1):
        for delta in (offset, -offset):
            n = candidate_num + delta
            if n in acts_by_num:
                tn = acts_by_num[n]["text_norm"]
                for t in all_terms:
                    if t in tn:
                        return True, n
    return False, None


def phase0_python_fallback(label_clean: str, act_text: str) -> dict:
    """Lexical fallback for Phase 0 when LLM says no match."""
    label_clean = str(label_clean or "").strip()
    if not label_clean:
        return {"match": False, "mot_exact": "", "citation": ""}

    text = str(act_text or "")
    if not text:
        return {"match": False, "mot_exact": "", "citation": ""}

    lbl_norm = norm(label_clean)
    keywords, stems, root = label_keywords_extended(label_clean)
    root = root or (keywords[0] if keywords else "")

    cues: list[str] = []
    if "abbe" in lbl_norm or "abbé" in label_clean.lower():
        cues.append("abb")
    if "marmoutier" in lbl_norm:
        cues += [
            "majus monaster",
            "maius monaster",
            "majoris monaster",
            "majus monasterium",
            "majus monast",
        ]

    for tok in [t for t in re.split(r"[^a-z0-9]+", lbl_norm) if len(t) >= 3]:
        for eq in LATIN_FRENCH_EQUIV_MERGED.get(tok, []):
            if eq and eq not in cues:
                cues.append(eq)

    pats: list[str] = []
    if root:
        pats.append(root)
    for k in keywords:
        if k and k not in pats:
            pats.append(k)
    for c in cues:
        if c and c not in pats:
            pats.append(c)

    text_fold = fold_for_search(text)

    if not root:
        return {"match": False, "mot_exact": "", "citation": ""}

    root_fold = fold_for_search(root)
    root_pos = text_fold.find(root_fold)
    if root_pos < 0:
        for cue in cues:
            cue_fold = fold_for_search(cue)
            if cue_fold and cue_fold in text_fold:
                root_pos = text_fold.find(cue_fold)
                root = cue
                root_fold = cue_fold
                break
        if root_pos < 0:
            return {"match": False, "mot_exact": "", "citation": ""}

    meaningful = [k for k in keywords if k]
    allow_root_only = len(set(meaningful)) <= 1

    extra_ok = allow_root_only
    if not extra_ok:
        for p in pats:
            if not p:
                continue
            pf = fold_for_search(p)
            if pf == root_fold:
                continue
            if pf and pf in text_fold:
                extra_ok = True
                break

    if not extra_ok:
        return {"match": False, "mot_exact": "", "citation": ""}

    snippet = build_snippet(text, root_pos)
    mot = _extract_word_around(text, root_pos) or _extract_word_around(
        snippet, min(len(snippet) - 1, 220)
    )
    if not mot:
        words = text[root_pos : root_pos + 20].split()
        mot = words[0] if words else ""

    return {"match": True, "mot_exact": mot.strip(), "citation": snippet.strip()}


# ============================================================
# LLM infrastructure
# ============================================================

# Context extraction constants
CTX_SNIPPETS_MAX_CHARS = 14000
CTX_SNIPPETS_WINDOW = 350
CTX_RAW_MAX_CHARS = 7000
CTX_RAW_PHASE0_MAX_CHARS = 20000
SHORT_ACT_FULL_TEXT_THRESHOLD = 6000
DOUBLE_PASS_CONFIRM = True


def robust_json_load(s: str):
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
    return None


def _sleep_with_jitter(base: float, retry: int):
    t = min(base * (2**retry), 60.0) + random.uniform(0.0, 0.35)
    time.sleep(t)


def _call_gemini(client, prompt: str, base_sleep_sec: float, retry: int):
    try:
        with API_SEM:
            if retry == 0:
                time.sleep(base_sleep_sec + random.uniform(0.0, 0.25))
            else:
                _sleep_with_jitter(base_sleep_sec, retry)
            with stats_lock:
                stats["api_calls"] += 1
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0},
            )
        return robust_json_load(getattr(resp, "text", "") or "")
    except Exception as e:
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            with stats_lock:
                stats["rate_limited_429"] += 1
            if retry < MAX_RETRIES_429:
                return _call_gemini(client, prompt, base_sleep_sec, retry + 1)
        with stats_lock:
            stats["api_errors"] += 1
        return None


def _call_vllm(base_url: str, prompt: str, retry: int = 0):
    try:
        with API_SEM:
            with stats_lock:
                stats["api_calls"] += 1
            payload = {
                "model": VLLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 1024,
                "response_format": {"type": "json_object"},
            }
            resp = requests.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                timeout=VLLM_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return robust_json_load(content)
    except requests.exceptions.HTTPError:
        if resp.status_code == 429 and retry < MAX_RETRIES_429:  # type: ignore[possibly-undefined]
            with stats_lock:
                stats["rate_limited_429"] += 1
            _sleep_with_jitter(BASE_SLEEP_SEC, retry)
            return _call_vllm(base_url, prompt, retry + 1)
        with stats_lock:
            stats["api_errors"] += 1
        print(f"\n⚠️  vLLM HTTP {resp.status_code}: {resp.text[:300]}", file=sys.stderr)
        return None
    except Exception as e:
        with stats_lock:
            stats["api_errors"] += 1
        print(f"\n⚠️  vLLM error: {e}", file=sys.stderr)
        return None


def _call_ilaas(prompt: str, retry: int = 0):
    """Call ILaaS OpenAI-compatible /chat/completions endpoint."""
    try:
        with API_SEM:
            with stats_lock:
                stats["api_calls"] += 1
            if retry > 0:
                _sleep_with_jitter(BASE_SLEEP_SEC, retry)
            headers = {
                "Authorization": f"Bearer {ILAAS_API_KEY}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": ILAAS_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "max_tokens": 1024,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
            resp = requests.post(
                f"{ILAAS_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=ILAAS_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return robust_json_load(content)
    except requests.exceptions.HTTPError:
        if resp.status_code == 429 and retry < MAX_RETRIES_429:  # type: ignore[possibly-undefined]
            with stats_lock:
                stats["rate_limited_429"] += 1
            _sleep_with_jitter(BASE_SLEEP_SEC, retry)
            return _call_ilaas(prompt, retry + 1)
        with stats_lock:
            stats["api_errors"] += 1
        print(f"\n⚠️  ILaaS HTTP {resp.status_code}: {resp.text[:300]}", file=sys.stderr)
        return None
    except Exception as e:
        with stats_lock:
            stats["api_errors"] += 1
        print(f"\n⚠️  ILaaS error: {e}", file=sys.stderr)
        return None


def call_gemini_json(client, prompt: str, base_sleep_sec: float = 1.2, retry: int = 0):
    if LLM_BACKEND == "vllm":
        return _call_vllm(client, prompt, retry=retry)
    if LLM_BACKEND == "ilaas":
        return _call_ilaas(prompt, retry=retry)
    return _call_gemini(client, prompt, base_sleep_sec=base_sleep_sec, retry=retry)


def extract_relevant_context(
    act_text: str,
    item_label: str,
    max_chars: int = CTX_SNIPPETS_MAX_CHARS,
    window: int = CTX_SNIPPETS_WINDOW,
    patterns: list[str] | None = None,
) -> str:
    text = str(act_text or "")
    if not text:
        return ""
    if len(text) <= SHORT_ACT_FULL_TEXT_THRESHOLD:
        return text[:max_chars]

    text_fold = fold_for_search(text)

    pats: list[str] = []
    if patterns is not None:
        pats = [p for p in patterns if p]
    else:
        keywords, stems, root = label_keywords_extended(item_label)
        if root:
            pats.append(root)
        pats.extend(keywords[:8])
        pats.extend(stems[:6])

    pats_fold = [fold_for_search(p) for p in pats if p]
    spans: list[tuple[int, int]] = []

    for pf in pats_fold:
        for m in re.finditer(re.escape(pf), text_fold):
            a = max(0, m.start() - window)
            b = min(len(text), m.start() + window)
            spans.append((a, b))
            if len(spans) > 40:
                break
        if len(spans) > 40:
            break

    spans.sort()
    merged: list[list[int]] = []
    for a, b in spans:
        if not merged or a > merged[-1][1]:
            merged.append([a, b])
        else:
            merged[-1][1] = max(merged[-1][1], b)

    chunks: list[str] = []
    total = 0
    for a, b in merged:
        chunk = text[a:b].strip()
        if not chunk:
            continue
        chunk = f"\n---\n{chunk}\n"
        if total + len(chunk) > max_chars:
            break
        chunks.append(chunk)
        total += len(chunk)

    if chunks:
        return "".join(chunks)

    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return head + "\n...\n" + tail


def ctx_raw(act_text: str, max_chars: int = CTX_RAW_MAX_CHARS) -> str:
    return str(act_text or "")[:max_chars]


def prompt_confirm_one_with_ctx(
    label_clean: str, act_full_id: str, ctx: str, reason_hint: str = ""
) -> str:
    hint = (reason_hint or "").strip()
    extra = f"\nINDICE DE SELECTION: {hint}\n" if hint else ""

    return f"""Tu es expert en diplomatique médiévale et latin médiéval (6e-13e siècles).
Cherche UNE MENTION de: "{label_clean}"

RÈGLES SPÉCIALES LATIN MÉDIÉVAL:
- Accepte TOUTES variantes latines (cas, déclinaisons, formes abrégées)
  Ex: "Albert" = ALBERTO, Albertus, Albert, Alb., etc.
- "Majus Monasterium" (latin) = "abbé de Marmoutier"
- "abbate", "Abbas", "abbatis" = fonction d'abbé
- Ordre inversé OK: "Marmoutier ... abbate ... ALBERTO" = match

{extra}
Réponds UNIQUEMENT en JSON:
{{
  "match": true/false,
  "mot_exact": "...",
  "citation": "..."
}}

Règles réponse:
- match=true UNIQUEMENT si présence explicite (nom propre / lieu / titre)
- mot_exact = forme EXACTE dans texte (latin OK).
- citation = courte preuve (≤ 1 phrase).
- Si match=false => mot_exact="" et citation="".

ACTE {act_full_id}:
{ctx}
"""


def gemini_confirm_one(
    client,
    label_clean: str,
    act_id: str,
    act_text: str,
    reason_hint: str = "",
    force_raw: bool = False,
):
    if force_raw:
        ctx1 = ctx_raw(act_text, CTX_RAW_PHASE0_MAX_CHARS)
        one = call_gemini_json(
            client,
            prompt_confirm_one_with_ctx(
                label_clean, act_id, ctx1, reason_hint=reason_hint
            ),
        )
        if isinstance(one, dict) and one.get("match", False):
            return one
        ctx2 = extract_relevant_context(act_text, label_clean)
        two = call_gemini_json(
            client,
            prompt_confirm_one_with_ctx(
                label_clean, act_id, ctx2, reason_hint=reason_hint
            ),
        )
        if isinstance(two, dict) and two.get("match", False):
            return two
        return one
    else:
        ctx1 = extract_relevant_context(act_text, label_clean)
        one = call_gemini_json(
            client,
            prompt_confirm_one_with_ctx(
                label_clean, act_id, ctx1, reason_hint=reason_hint
            ),
        )
        if isinstance(one, dict) and one.get("match", False):
            return one
        if not DOUBLE_PASS_CONFIRM:
            return one
        ctx2 = ctx_raw(act_text, CTX_RAW_MAX_CHARS)
        two = call_gemini_json(
            client,
            prompt_confirm_one_with_ctx(
                label_clean, act_id, ctx2, reason_hint=reason_hint
            ),
        )
        if isinstance(two, dict) and two.get("match", False):
            return two
        return one


def get_client():
    global VLLM_MODEL
    if LLM_BACKEND == "gemini":
        from google import genai

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Variable d'environnement GEMINI_API_KEY manquante.\n"
                "CMD: set GEMINI_API_KEY=TA_CLE"
            )
        return genai.Client(api_key=api_key)

    elif LLM_BACKEND == "ilaas":
        global ILAAS_MODEL, ILAAS_API_KEY
        if not ILAAS_API_KEY:
            ILAAS_API_KEY = os.environ.get("ILAAS_API_KEY", "").strip()
        if not ILAAS_API_KEY:
            raise RuntimeError(
                "Variable d'environnement ILAAS_API_KEY manquante.\n"
                "Windows : set ILAAS_API_KEY=TA_CLE\n"
                "Linux/Mac : export ILAAS_API_KEY=TA_CLE"
            )
        if not ILAAS_MODEL:
            try:
                r = requests.get(
                    f"{ILAAS_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {ILAAS_API_KEY}"},
                    timeout=10,
                )
                r.raise_for_status()
                models = r.json().get("data", [])
                if models:
                    ILAAS_MODEL = models[0]["id"]
                    print(f"{G}✅ ILaaS OK — model auto-détecté: {ILAAS_MODEL}{W}")
                else:
                    raise RuntimeError("Aucun modèle disponible sur ILaaS.")
            except Exception as e:
                raise RuntimeError(f"Cannot reach ILaaS at {ILAAS_BASE_URL}: {e}")
        else:
            print(f"{G}✅ ILaaS OK — model: {ILAAS_MODEL}{W}")
        return "ilaas"

    elif LLM_BACKEND == "vllm":
        try:
            r = requests.get(f"{VLLM_BASE_URL}/v1/models", timeout=10)
            r.raise_for_status()
            models = [m["id"] for m in r.json().get("data", [])]
            if models:
                print(f"{G}✅ vLLM OK — models: {models}{W}")
                if VLLM_MODEL not in models:
                    VLLM_MODEL = models[0]
                    print(f"{Y}   Using model: {VLLM_MODEL}{W}")
            else:
                print(f"{Y}⚠️  vLLM returned no models{W}")
        except Exception as e:
            raise RuntimeError(f"Cannot reach vLLM at {VLLM_BASE_URL}: {e}")
        return VLLM_BASE_URL

    raise ValueError(f"Unknown LLM_BACKEND: {LLM_BACKEND!r}")


# ============================================================
# CSV output
# ============================================================


def write_extraction_csv(rows: list[dict], csv_path: str):
    """Write extracted index rows to a CSV file."""
    if not rows:
        print(f"{Y}⚠️  No rows to write.{W}")
        return
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames, delimiter=";", quoting=csv.QUOTE_MINIMAL
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"{G}✅ CSV written: {csv_path} ({len(rows)} rows){W}")


# ============================================================
# Constants — python6 scoring & pipeline
# ============================================================

WINDOW = 30  # ±30 acts around page candidates
MAX_DIST = 30  # Reject candidates farther than this from any page candidate
MIN_SCORE_THRESHOLD = 0.5  # Minimum total score to keep a candidate

# ── Scoring weights ──
W_EXPR_SIM = 12.0  # Sliding-window expression similarity (replaces per-word)
W_FORM_SIM = 3.0  # Trigram similarity of best matching form (find_occurrence)
W_PAGE_PROX = 4.0  # Exponential decay with distance from candidates
W_DIRECT_CAND = 2.0  # Bonus for act sitting on the referenced page
W_BODY_MATCH = 1.0  # Match is in body text (not just editorial notes)
W_PAGE_KW_BONUS = 1.5  # Keywords found specifically on the entry's referenced page

# Sliding-window parameters
EXPR_WIN_RATIOS = (0.6, 0.8, 1.0, 1.3, 1.6, 2.0)  # Window sizes as label-len ratio
EXPR_MIN_SIM = 0.10  # Below this → "no text found" for hard-distance filter

# Keyword-ratio score: complements sliding window for short/Latin labels
W_KW_RATIO = 8.0  # Max keyword-ratio contribution (when 100% keywords match)

PROX_DECAY = 5.0  # Exponential decay constant for page proximity

# Legacy per-word weights (kept for build_candidate_pool fallback)
W_TEXT_PRESENT = 5.0
W_KW_RICHNESS = 3.0
W_FUZZY_BONUS = 2.0
W_VARIANT_BONUS = 1.5
W_STEM_MATCH = 1.5

# ── Low-confidence threshold (P0) ──
# Assignments with score below this AND no text match (mot_exact empty) are
# marked UNRESOLVED_LOW_CONFIDENCE instead of being forced into the output.
MIN_CONFIDENCE_SCORE = 3.0

# ── IDF keyword weighting (legacy — used in build_candidate_pool) ──
USE_IDF_WEIGHTING = True

# ── Debug scoring (P1) ──
# When True, score_pair stores a per-component breakdown for diagnostic export.
DEBUG_SCORING = False

# ── Variant keyword quality filter ──
MIN_VARIANT_KW_LEN = 4  # Variant-derived keywords shorter than this are dropped
_LATIN_STOPWORDS: frozenset[str] = frozenset(
    {
        # 3-letter Latin/French function words (ubiquitous in charter texts)
        "qui",
        "que",
        "quo",
        "qua",
        "quod",
        "quam",
        "quem",
        "quos",
        "quae",
        "est",
        "sunt",
        "fuit",
        "sit",
        "esse",
        "erat",
        "hoc",
        "hec",
        "hac",
        "hic",
        "his",
        "cum",
        "sed",
        "vel",
        "aut",
        "nec",
        "nam",
        "enim",
        "etiam",
        "tamen",
        "non",
        "nisi",
        "sive",
        "sicut",
        "quia",
        "pro",
        "per",
        "ante",
        "post",
        "inter",
        "super",
        "supra",
        "infra",
        "apud",
        "circa",
        "sine",
        "unde",
        "inde",
        "ejus",
        "eius",
        "eorum",
        "ipso",
        "ipsa",
        "ipse",
        "ipsi",
        "ille",
        "illa",
        "illi",
        "illo",
        "idem",
        "eadem",
        "eidem",
        "omni",
        "omnes",
        "omnia",
        "suos",
        "suas",
        "suam",
        "suum",
        "nos",
        "vos",
        "nobis",
        "vobis",
        "ego",
        "mei",
        "mihi",
        "ita",
        "tam",
        "tunc",
        "nunc",
        "vero",
        "item",
        # French function words
        "les",
        "des",
        "une",
        "par",
        "pour",
        "dans",
        "sur",
        "avec",
        "sans",
        "mais",
        "nous",
        "vous",
        "elle",
        "leur",
        "leurs",
        "cette",
        "ces",
        "son",
        "ses",
        "mon",
        "mes",
        "dont",
        "donc",
        "puis",
        "aussi",
        "entre",
        "comme",
    }
)

UNRESOLVED_COST = 1.0  # Score assigned to "leave unresolved" dummy column

# ── Component graph ──
MAX_CANDS_FOR_GRAPH = 1  # Only the top-1 candidate used for graph connectivity

# ── Occurrence dedup ──
OCC_MERGE_RADIUS = 30  # Char positions within this radius = same occurrence

# ── First-act filter (same as python5 case c/e) ──
IGNORE_FIRST_ACT_UNLESS_CANDIDATE = True

# ── IDF global cache (populated by compute_keyword_idf) ──
_keyword_idf: dict[str, float] = {}

# ── Debug scoring breakdown cache ──
_score_breakdown: dict[tuple[int, int], dict] = {}

# ── LLM ──
LLM_BACKEND = "gemini"
GEMINI_MODEL = "gemini-2.0-flash"
BASE_SLEEP_SEC = 1.2
MAX_RETRIES_429 = 10

# vLLM (OpenAI-compatible) settings
VLLM_MODEL = "Qwen/Qwen2.5-72B-Instruct"
VLLM_BASE_URL = "http://localhost:8000"
VLLM_TIMEOUT = 300

# ILaaS (OpenAI-compatible) settings
ILAAS_BASE_URL = "https://llm.ilaas.fr/v1"
ILAAS_MODEL = "qwen-3-30b"  # set via --model ou auto-détecté depuis /models
ILAAS_API_KEY = ""  # set via env var ILAAS_API_KEY ou --ilaas-key
ILAAS_TIMEOUT = 300

# ── LLM-scored Hungarian thresholds (v8) ──
# Pairs above this WITH mot_exact AND sufficient gap → skip LLM (obvious match)
LLM_OBVIOUS_MATCH_SCORE = 12.0
# Min score gap between #1 and #2 candidates to consider #1 an obvious match
LLM_OBVIOUS_MATCH_GAP = 3.0
# All candidates below this → skip LLM (unmatchable entry)
LLM_MISS_THRESHOLD = 1.0
# Max candidates per entry to send to LLM
LLM_TOP_K = 5
# LLM returns 0-10; multiply by this to bring into heuristic score range
LLM_SCORE_WEIGHT = 2.0
# Max concurrent LLM workers for pair scoring
LLM_PAIR_WORKERS = 16


# ============================================================
# CLI
# ============================================================


def build_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="resolve — LLM-scored Hungarian TEI index resolution pipeline"
    )
    p.add_argument(
        "--xml", required=True, help="Primary TEI XML (containing the index)"
    )
    p.add_argument(
        "--xml-extra",
        nargs="*",
        default=[],
        help="Additional XML files containing acts (no index)",
    )
    p.add_argument(
        "--csv-in",
        default=None,
        help="Existing CSV to use (skips extraction)",
    )
    p.add_argument("--csv-out", default=None, help="Output CSV path")
    p.add_argument(
        "--extract-only",
        action="store_true",
        help="Only extract index → CSV, no resolution",
    )
    p.add_argument(
        "--window",
        type=int,
        default=WINDOW,
        help=f"Search window ±N acts around candidates (default: {WINDOW})",
    )
    p.add_argument(
        "--llm",
        action="store_true",
        help="Enable LLM scoring of ambiguous pairs before Hungarian assignment",
    )
    p.add_argument(
        "--backend",
        choices=["gemini", "ilaas", "vllm"],
        default="gemini",
        help="LLM backend (default: gemini)",
    )
    p.add_argument("--model", default=None, help="Model name")
    p.add_argument(
        "--vllm-url",
        default="http://localhost:8000",
        help="vLLM OpenAI-compatible base URL",
    )
    p.add_argument(
        "--ilaas-key", default=None, help="ILaaS API key (sinon: var env ILAAS_API_KEY)"
    )
    p.add_argument(
        "--ilaas-url", default="https://llm.ilaas.fr/v1", help="ILaaS base URL"
    )
    p.add_argument(
        "--debug-scoring",
        action="store_true",
        help="Export per-component score breakdown CSV for diagnostic analysis",
    )
    p.add_argument(
        "--no-idf",
        action="store_true",
        help="Disable IDF keyword weighting",
    )
    return p.parse_args()


# ============================================================
# Data structures
# ============================================================


class Entry:
    """Preprocessed index entry with label, keywords, and candidates."""

    __slots__ = (
        "idx",
        "label_raw",
        "label_clean",
        "expr_norm",
        "page_code",
        "page_num",
        "candidates_str",
        "cand_nums",
        "keywords",
        "stems",
        "root",
        "variants",
        "variant_kws",
        "variant_exprs",
    )

    def __init__(self, idx: int, df: pd.DataFrame, acts_by_num: dict):
        self.idx = idx
        self.label_raw = str(df.at[idx, "item_label"])
        self.label_clean, self.page_num = prepare_label_for_resolution(df, idx)
        self.page_code = (
            str(df.at[idx, "page_code"]) if "page_code" in df.columns else ""
        )
        self.candidates_str = str(df.at[idx, "candidates"]).strip()
        self.cand_nums = extract_candidate_nums_from_str(self.candidates_str)
        self.keywords, self.stems, self.root = label_keywords_extended(self.label_clean)
        self.variants = generate_orthographic_variants(self.label_clean)
        self.expr_norm = _build_expr(self.label_clean)

        # Pre-compute variant keyword lists (skip first = original label)
        # Filter out very short tokens (< MIN_VARIANT_KW_LEN chars) that cause
        # spurious matches (e.g. "qui" from dict expansion "villa que vocatur
        # rues qui est…").  Stopwords are *additionally* filtered inside
        # find_occurrence to keep citations clean, but we keep 4+ char words
        # here so scoring isn't over-penalised.
        self.variant_kws: list[list[str]] = []
        for v in self.variants[1:]:
            vkw, _, _ = label_keywords_extended(v)
            vkw = [k for k in vkw if len(k) >= MIN_VARIANT_KW_LEN]
            if vkw:
                self.variant_kws.append(vkw)

        # Pre-compute normalised variant expressions for sliding window
        self.variant_exprs: list[str] = []
        for v in self.variants[1:3]:  # at most 2 variants
            ve = _build_expr(v)
            if ve and ve != self.expr_norm:
                self.variant_exprs.append(ve)


def prepare_entries(df: pd.DataFrame, acts_by_num: dict) -> list[Entry]:
    """Prepare all index entries for scoring."""
    entries: list[Entry] = []
    for idx in df.index:
        entries.append(Entry(idx, df, acts_by_num))
    return entries


# ============================================================
# Act text caching
# ============================================================


def precompute_act_folds(acts_by_num: dict) -> None:
    """Add cached fold_for_search(text) to each act dict.

    This avoids recomputing the accent-stripped lowercase version
    during every (entry, act) scoring call.
    """
    for act in acts_by_num.values():
        if "text_fold" not in act:
            act["text_fold"] = fold_for_search(act["text"])


def compute_keyword_idf(acts_by_num: dict) -> dict[str, float]:
    """Compute Inverse Document Frequency for all tokens across act texts.

    IDF(token) = log(N / (1 + df(token)))   where df = number of acts
    containing that token.  Used to down-weight ubiquitous terms like
    'episcopus', 'carnotensis' that appear in most acts and create
    false-positive keyword richness.

    Returns dict mapping normalised token → IDF score.
    """
    n_acts = len(acts_by_num)
    if n_acts == 0:
        return {}

    doc_freq: dict[str, int] = defaultdict(int)
    for act in acts_by_num.values():
        text_norm = act.get("text_norm", "")
        unique_tokens = set(text_norm.split())
        for tok in unique_tokens:
            if len(tok) >= 3:
                doc_freq[tok] += 1

    idf: dict[str, float] = {}
    for token, df in doc_freq.items():
        idf[token] = math.log(n_acts / (1 + df))

    return idf


# ============================================================
# Scoring
# ============================================================


def build_candidate_pool(
    entry: Entry, acts_by_num: dict, window: int = WINDOW
) -> list[int]:
    """Build pool of candidate act numbers for an entry.

    Primary pool: ±window around every page-candidate act.
    Fallback: global text scan if no page candidates exist.
    """
    pool: set[int] = set()

    for cn in entry.cand_nums:
        for offset in range(-window, window + 1):
            n = cn + offset
            if n in acts_by_num:
                pool.add(n)

    # Fallback: global text scan when page mapping yielded nothing
    if not pool:
        for n, act in acts_by_num.items():
            sc = score_act_for_label_fuzzy(
                act["text_norm"], entry.keywords, entry.root, entry.stems
            )
            if sc > 0:
                pool.add(n)

    return sorted(pool)


def _first_act_num(acts_by_num: dict) -> int | None:
    """Return the lowest act number (general intro, often a false positive)."""
    return min(acts_by_num.keys()) if acts_by_num else None


def find_occurrence(
    label_clean: str,
    keywords: list[str],
    stems: list[str],
    root: str,
    variants: list[str],
    variant_kws: list[list[str]],
    act_text: str,
    act_text_fold: str,
    search_bounds: tuple[int, int] | None = None,
) -> tuple[str, int, str]:
    """Find the best text occurrence of label keywords in an act.

    Instead of returning a single keyword, we locate *all* matching keywords
    in the text and return the shortest span that covers the most *distinct*
    keywords (capped at MAX_SPAN_CHARS).  This makes ``mot_exact`` look like
    the original ``item_label`` rather than a single word.

    When *search_bounds* ``(start, end)`` is given, only hits whose starting
    position falls within those bounds are considered (page-aware scoring).
    Positions returned are still relative to the full *act_text*.

    Returns (mot_exact, char_position, citation_snippet).
    Returns ("", -1, "") when nothing is found.
    """
    MAX_SPAN_CHARS = 150  # longest acceptable span in the act text
    bnd_lo = search_bounds[0] if search_bounds else 0
    bnd_hi = search_bounds[1] if search_bounds else len(act_text)

    # ── Step 1: collect all keyword hit positions ──
    # Each hit: (start, end, word_in_text, keyword_norm)
    hits: list[tuple[int, int, str, str]] = []
    seen_spans: set[tuple[int, int]] = set()  # avoid true duplicates

    def _collect_kw(kw: str, kw_norm: str) -> None:
        kw_fold = fold_for_search(kw)
        if not kw_fold or len(kw_fold) < 2:
            return
        # \b at start prevents false substring matches inside compound
        # Latin words (e.g. "artie" inside "campipartietur").
        for m in re.finditer(r"\b" + re.escape(kw_fold), act_text_fold):
            s = m.start()
            e = m.end()
            # Page-aware: skip hits outside the search bounds
            if s < bnd_lo or s >= bnd_hi:
                continue
            # Get real word boundaries in the original text
            word = _extract_word_around(act_text, s)
            if word:
                ws = act_text.find(word, max(0, s - 5))
                if ws < 0:
                    ws = s
                we = ws + len(word)
            else:
                ws, we, word = s, e, act_text[s:e]
            span_key = (ws, we)
            if span_key not in seen_spans:
                seen_spans.add(span_key)
                hits.append((ws, we, word, kw_norm))

    # Normalise keyword for grouping purposes
    def _knorm(kw: str) -> str:
        return norm(kw)[:6]  # first 6 chars of normalised form

    # Primary keywords
    for kw in keywords:
        if kw:
            _collect_kw(kw, _knorm(kw))
    for st in stems:
        if st:
            _collect_kw(st, _knorm(st))
    if root:
        _collect_kw(root, _knorm(root))

    # Variant keywords only if nothing found yet
    if not hits:
        for vkw_list in variant_kws:
            for vkw in vkw_list:
                if len(vkw) >= MIN_VARIANT_KW_LEN and vkw not in _LATIN_STOPWORDS:
                    _collect_kw(vkw, _knorm(vkw))
            if hits:
                break
        if not hits:
            for variant in variants[1:]:
                _collect_kw(variant, _knorm(variant))
                if hits:
                    break

    # ── P3: Substring stem fallback ──
    # When no exact keyword/variant matched, try matching keyword stems
    # as prefixes of words in the act text.  This catches Latin inflected
    # forms like "Galardonis" when the keyword is "galardo" (stem "galard").
    if not hits:
        stems_to_try = [s for s in stems if s and len(s) >= 4]
        if not stems_to_try and keywords:
            # Generate ad-hoc stems: first 5+ chars of each keyword
            stems_to_try = [
                kw[: max(5, len(kw) - 2)] for kw in keywords if kw and len(kw) >= 5
            ]
        for stem_try in stems_to_try:
            stem_fold = fold_for_search(stem_try)
            if not stem_fold or len(stem_fold) < 4:
                continue
            # Match stem as word-internal prefix: \bstem\w+
            pat = re.compile(r"\b" + re.escape(stem_fold) + r"\w+", re.IGNORECASE)
            for m in pat.finditer(act_text_fold):
                s = m.start()
                if s < bnd_lo or s >= bnd_hi:
                    continue
                word = _extract_word_around(act_text, s)
                if word:
                    ws = act_text.find(word, max(0, s - 5))
                    if ws < 0:
                        ws = s
                    we = ws + len(word)
                else:
                    ws, we, word = s, m.end(), act_text[s : m.end()]
                span_key = (ws, we)
                if span_key not in seen_spans:
                    seen_spans.add(span_key)
                    hits.append((ws, we, word, _knorm(stem_try)))
            if hits:
                break

    if not hits:
        return ("", -1, "")

    # ── Step 2: sort and deduplicate overlapping hits ──
    hits.sort(key=lambda h: (h[0], -h[1]))
    deduped: list[tuple[int, int, str, str]] = []
    for h in hits:
        if deduped and h[0] < deduped[-1][1]:
            # Overlapping — keep the longer one
            if (h[1] - h[0]) > (deduped[-1][1] - deduped[-1][0]):
                deduped[-1] = h
        else:
            deduped.append(h)

    # ── Step 3: best cluster by DISTINCT keyword coverage ──
    # For each starting hit i, we extend through successive hits j.
    # We evaluate the score at *every* j (not just the last one within
    # the window) so we prefer the shortest span that maximises distinct
    # keyword coverage.
    label_norm = norm(label_clean)
    best_span_start = deduped[0][0]
    best_span_end = deduped[0][1]
    best_score = -1.0

    n = len(deduped)
    for i in range(n):
        span_start = deduped[i][0]
        distinct_kws: set[str] = {deduped[i][3]}
        span_end = deduped[i][1]

        # Evaluate single-hit cluster first
        span_text = act_text[span_start:span_end].strip()
        sim = trigram_sim(label_norm, norm(span_text))
        score = len(distinct_kws) * 10 + sim
        if score > best_score:
            best_score = score
            best_span_start = span_start
            best_span_end = span_end

        for j in range(i + 1, n):
            if deduped[j][1] - span_start > MAX_SPAN_CHARS:
                break
            span_end = deduped[j][1]
            distinct_kws.add(deduped[j][3])

            span_text = act_text[span_start:span_end].strip()
            sim = trigram_sim(label_norm, norm(span_text))
            score = len(distinct_kws) * 10 + sim
            if score > best_score:
                best_score = score
                best_span_start = span_start
                best_span_end = span_end

    # ── Step 4: extract the span text ──
    raw_span = act_text[best_span_start:best_span_end].strip()

    citation = build_snippet(act_text, best_span_start)
    return (raw_span, best_span_start, citation.strip())


# ────────────────────────────────────────────────────────────
# Sliding-window expression similarity
# ────────────────────────────────────────────────────────────


def _build_expr(label: str) -> str:
    """Build a clean expression from a label for sliding-window matching.

    Removes parentheses, punctuation, Roman numerals, numbers — keeps
    only lowercase letters and spaces.
    """
    s = norm(label)
    s = re.sub(r"[^a-z ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _raw_trigrams(s: str) -> set[str]:
    """Trigrams on an already-normalised string (skips re-normalisation)."""
    if len(s) < 3:
        return {s} if s else set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def sliding_window_best_sim(
    expr_norm: str,
    text_norm: str,
) -> float:
    """Best trigram similarity between *expr_norm* and any text window.

    Slides windows of several sizes over *text_norm*, stepping word by
    word.  Both strings must be pre-normalised (lowercase, no accents,
    single spaces).

    Returns the best similarity score (0.0 – 1.0).
    """
    if not expr_norm or not text_norm:
        return 0.0

    expr_tg = _raw_trigrams(expr_norm)
    if not expr_tg:
        return 0.0
    n_expr_tg = len(expr_tg)

    expr_len = len(expr_norm)
    text_len = len(text_norm)
    if text_len < 5:
        return 0.0

    # Discrete window sizes to try (character lengths)
    targets: list[int] = []
    for ratio in EXPR_WIN_RATIOS:
        w = int(expr_len * ratio)
        if 8 <= w <= text_len:
            targets.append(w)
    if not targets:
        targets = [min(text_len, max(8, expr_len))]

    # Build word-start char offsets (words are space-separated in normed text)
    words = text_norm.split()
    n_words = len(words)
    if not n_words:
        return 0.0

    word_starts: list[int] = []
    offset = 0
    for w in words:
        word_starts.append(offset)
        offset += len(w) + 1  # +1 for space

    best_sim = 0.0

    for i in range(n_words):
        sc = word_starts[i]
        for target in targets:
            ec = sc + target
            if ec > text_len:
                break
            span = text_norm[sc:ec]
            span_tg = _raw_trigrams(span)
            if not span_tg:
                continue
            sim = len(expr_tg & span_tg) / max(n_expr_tg, len(span_tg))
            if sim > best_sim:
                best_sim = sim

    return best_sim


def score_pair(
    entry: Entry,
    act_num: int,
    acts_by_num: dict,
    first_act: int | None,
) -> tuple[float, str, int, str]:
    """Score a single (entry, act) pair.

    Keyword presence / richness / fuzzy / stem checks use the **full** act
    text (so valid matches near page boundaries aren't lost).  When the
    entry carries a *page_code* that matches a ``<pb>`` in the act,
    ``find_occurrence`` restricts its search to that page's portion,
    producing page-accurate citations.  A small bonus is added when
    keywords are found specifically on the referenced page.

    Returns (total_score, mot_exact, char_position, citation).
    A score of 0.0 means the pair should be discarded.
    """
    act = acts_by_num[act_num]
    text_norm: str = act["text_norm"]
    text_body_norm: str = act.get("text_body_norm", text_norm)
    act_text: str = act["text"]
    act_text_fold: str = act.get("text_fold", fold_for_search(act_text))

    # ── Page-aware bounds (used only for find_occurrence + bonus) ──
    page_bounds = get_page_text_bounds(act, entry.page_code)
    page_text_norm: str | None = None  # lazy: computed only when needed
    if page_bounds:
        page_text_norm = norm(act_text[page_bounds[0] : page_bounds[1]])

    # ── Case c/e: skip first act unless it's a direct candidate ──
    if IGNORE_FIRST_ACT_UNLESS_CANDIDATE and first_act is not None:
        if act_num == first_act and act_num not in entry.cand_nums:
            has_text = any(kw and kw in text_norm for kw in entry.keywords)
            if not has_text:
                return (0.0, "", -1, "")

    # ── 1. Sliding-window expression similarity ──
    # Evaluate how well the *complete* label expression matches the best
    # window of the act text.  Replaces per-keyword scores (s_text, s_kw,
    # s_fuzzy, s_stem) with a single holistic measure.
    best_expr_sim = sliding_window_best_sim(entry.expr_norm, text_norm)
    for ve in entry.variant_exprs:
        vsim = sliding_window_best_sim(ve, text_norm)
        if vsim > best_expr_sim:
            best_expr_sim = vsim
    s_expr = best_expr_sim * W_EXPR_SIM
    text_found = best_expr_sim > EXPR_MIN_SIM

    # ── 2. Page-keyword bonus (lightweight keyword check) ──
    kw_present = any(kw and kw in text_norm for kw in entry.keywords)
    s_page_kw = 0.0
    if page_text_norm and kw_present:
        if any(kw and kw in page_text_norm for kw in entry.keywords):
            s_page_kw = W_PAGE_KW_BONUS

    # ── 3. Form similarity (find occurrence — provides mot_exact + citation) ──
    mot_exact, position, citation = find_occurrence(
        entry.label_clean,
        entry.keywords,
        entry.stems,
        entry.root,
        entry.variants,
        entry.variant_kws,
        act_text,
        act_text_fold,
        search_bounds=page_bounds,
    )
    if mot_exact:
        form_sim = trigram_sim(norm(entry.label_clean), norm(mot_exact))
    else:
        form_sim = 0.0
    s_form = form_sim * W_FORM_SIM

    # ── 3b. Keyword-ratio score (IDF-weighted) ──
    # Weights each keyword match by its IDF value so that ubiquitous terms
    # (episcopus, carnotensis…) contribute less than rare, discriminant ones.
    # Falls back to uniform 1/n when IDF dict is empty.
    active_kws = [kw for kw in entry.keywords if kw and len(kw) >= 3]
    n_kw = len(active_kws)
    if n_kw > 0:
        # IDF weight per keyword (default=1.0 when IDF unavailable)
        _idf = _keyword_idf
        kw_idf = [_idf.get(kw, 1.0) for kw in active_kws]
        total_idf = sum(kw_idf) or 1.0
        matched_idf = 0.0
        matched_set: set[int] = set()  # indices of matched keywords
        # Pass 1: exact substring match
        for i, kw in enumerate(active_kws):
            if kw in text_norm:
                matched_idf += kw_idf[i]
                matched_set.add(i)
        # Pass 2: stem prefix match (covers Latin inflections)
        if len(matched_set) < n_kw and entry.stems:
            for i, (kw, st) in enumerate(zip(active_kws, entry.stems + [""] * n_kw)):
                if (
                    i not in matched_set
                    and st
                    and len(st) >= 3
                    and stem_prefix_in_text(st, text_norm)
                ):
                    matched_idf += kw_idf[i]
                    matched_set.add(i)
        # Pass 3: fuzzy trigram match for remaining unmatched keywords
        if len(matched_set) < n_kw:
            _text_words: set[str] | None = None
            for i, kw in enumerate(active_kws):
                if i in matched_set:
                    continue
                if _text_words is None:
                    _text_words = set(text_norm.split())
                best_sim = max(
                    (
                        trigram_sim(kw, w)
                        for w in _text_words
                        if abs(len(w) - len(kw)) <= 3
                    ),
                    default=0.0,
                )
                if best_sim >= 0.40:
                    matched_idf += kw_idf[i]
                    matched_set.add(i)
        kw_ratio = matched_idf / total_idf
        kw_found = len(matched_set)
    else:
        kw_ratio = 0.0
        kw_found = 0
    s_kw = kw_ratio * W_KW_RATIO

    # Combine: cumulate sliding-window and keyword-ratio (capped)
    # Both signals reinforce each other: a perfect expression match
    # with all keywords present should score higher than either alone.
    s_text = s_expr + s_kw * 0.5  # kw adds up to 4.0 on top of expr (max 12)
    if (s_kw > s_expr or kw_found > 0) and (s_expr > 0 or kw_found > 0):
        text_found = True

    # ── 4. Page proximity (exponential decay) ──
    if entry.cand_nums:
        min_dist = min(abs(act_num - c) for c in entry.cand_nums)
    else:
        min_dist = 999
    s_prox = math.exp(-min_dist / PROX_DECAY) * W_PAGE_PROX

    # ── 5. Direct candidate bonus ──
    s_direct = W_DIRECT_CAND if act_num in entry.cand_nums else 0.0

    # ── 6. Body match bonus ──
    body_match = False
    if mot_exact:
        mot_fold = fold_for_search(mot_exact)
        if mot_fold and mot_fold in text_body_norm:
            body_match = True
    s_body = W_BODY_MATCH if body_match else 0.0

    # ── Total ──
    # When mot_exact is empty (no citable text evidence), proximity and
    # direct-candidate bonuses are reduced.  For direct page candidates
    # (act extracted from the referenced page), a half bonus is kept to
    # avoid losing correct matches that lack a citable surface form.
    if not mot_exact:
        if act_num in entry.cand_nums:
            s_prox *= 0.5
            s_direct *= 0.5
        else:
            s_prox = 0.0
            s_direct = 0.0
    total = s_text + s_form + s_prox + s_direct + s_body + s_page_kw

    # Hard filter: no text match AND far from candidates → discard
    if not text_found and min_dist > MAX_DIST:
        if DEBUG_SCORING:
            _score_breakdown[(entry.idx, act_num)] = {
                "total": 0.0,
                "s_expr": 0.0,
                "s_kw": 0.0,
                "s_text": 0.0,
                "s_form": 0.0,
                "s_prox": s_prox,
                "s_direct": 0.0,
                "s_body": 0.0,
                "s_page_kw": 0.0,
                "expr_sim": best_expr_sim,
                "kw_ratio": kw_ratio,
                "form_sim": form_sim,
                "min_dist": min_dist,
                "body_match": False,
                "text_found": False,
                "filtered": "hard_distance",
            }
        return (0.0, "", -1, "")

    # Guard distant matches that only appear in notes (not body text)
    if min_dist > MAX_DIST and not body_match:
        total *= 0.3  # heavy penalty

    # ── Debug scoring breakdown (P1) ──
    if DEBUG_SCORING:
        _score_breakdown[(entry.idx, act_num)] = {
            "total": total,
            "s_expr": s_expr,
            "s_kw": s_kw,
            "s_text": s_text,
            "s_form": s_form,
            "s_prox": s_prox,
            "s_direct": s_direct,
            "s_body": s_body,
            "s_page_kw": s_page_kw,
            "expr_sim": best_expr_sim,
            "kw_ratio": kw_ratio,
            "form_sim": form_sim,
            "min_dist": min_dist,
            "body_match": body_match,
            "text_found": text_found,
            "filtered": "",
        }

    return (total, mot_exact, position, citation)


def score_all_entries(
    entries: list[Entry],
    acts_by_num: dict,
    window: int = WINDOW,
) -> list[list[tuple[int, float, str, int, str]]]:
    """Score all (entry, candidate_act) pairs.

    Returns one list per entry: [(act_num, score, mot_exact, position, citation), ...],
    sorted by score descending.

    **Page-candidate preference**: when an entry has direct page candidates
    (acts that actually span the referenced page) and at least one of them
    scored above *MIN_SCORE_THRESHOLD*, the scored list is restricted to
    page candidates only.  Non-candidate acts from the ±WINDOW expansion
    are kept only as a fallback when *no* page candidate matched at all.
    This prevents strong text matches from nearby (but wrong-page) acts
    from overriding the page-to-act mapping.
    """
    first_act = _first_act_num(acts_by_num)
    all_scored: list[list[tuple[int, float, str, int, str]]] = []
    n = len(entries)
    n_filtered = 0  # count of entries where non-candidates were dropped

    for i, entry in enumerate(entries):
        pool = build_candidate_pool(entry, acts_by_num, window)

        candidates: list[tuple[int, float, str, int, str]] = []
        for act_num in pool:
            score, mot, pos, cite = score_pair(entry, act_num, acts_by_num, first_act)
            if score >= MIN_SCORE_THRESHOLD:
                candidates.append((act_num, score, mot, pos, cite))

        candidates.sort(key=lambda x: -x[1])

        # ── Page-candidate preference filter ──
        # If this entry has known page candidates AND at least one of them
        # scored WITH textual evidence (mot_exact non-empty), restrict the
        # list to page candidates.  This avoids the ±WINDOW expansion
        # dragging in strong-text-match non-candidate acts that would beat
        # the correct page-local match.
        # When NO page candidate has textual evidence, keep the full pool
        # so that distant acts with real text matches can be considered.
        if entry.cand_nums:
            cand_set = set(entry.cand_nums)
            page_cands = [c for c in candidates if c[0] in cand_set]
            page_cands_with_text = [c for c in page_cands if c[2]]  # c[2]=mot_exact
            if page_cands_with_text:
                candidates = page_cands
                n_filtered += 1

        all_scored.append(candidates)

        if (i + 1) % 100 == 0 or (i + 1) == n:
            print(f"\r  Scored {i + 1}/{n} entries...", end="", flush=True)

    print()  # newline after progress
    if n_filtered:
        print(
            f"  ℹ️  Page-candidate filter applied to {n_filtered}/{n} entries"
            f" (non-candidate acts dropped)"
        )
    return all_scored


# ============================================================
# Global Assignment
# ============================================================


def find_connected_components(
    entries: list[Entry],
    scored_candidates: list[list[tuple]],
) -> list[list[int]]:
    """Find groups of entries sharing candidate acts (Union-Find).

    To avoid creating one mega-component (which overwhelms K_REPL in the
    Hungarian algorithm), we connect entries only through their **top-K**
    scored candidates (MAX_CANDS_FOR_GRAPH).  The full candidate lists are
    still available in the cost matrix via solve_component.

    Returns a list of components (each component = list of entry indices).
    """
    n = len(entries)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Build act → entry-indices mapping using only top-K candidates
    act_to_entries: dict[int, list[int]] = defaultdict(list)
    for i, cands in enumerate(scored_candidates):
        for act_num, *_ in cands[:MAX_CANDS_FOR_GRAPH]:
            act_to_entries[act_num].append(i)

    # Union entries that share a top-K candidate act
    for _act, idx_list in act_to_entries.items():
        for j in range(1, len(idx_list)):
            union(idx_list[0], idx_list[j])

    # Collect components
    comp_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_map[find(i)].append(i)

    return list(comp_map.values())


def _greedy_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy fallback for when scipy is unavailable.

    Assigns rows to columns in order of lowest cost, skipping
    already-used columns.
    """
    N, M = cost.shape
    items: list[tuple[float, int, int]] = []
    for i in range(N):
        for j in range(M):
            items.append((cost[i, j], i, j))
    items.sort()

    row_ind: list[int] = []
    col_ind: list[int] = []
    used_rows: set[int] = set()
    used_cols: set[int] = set()

    for c, i, j in items:
        if i in used_rows or j in used_cols:
            continue
        row_ind.append(i)
        col_ind.append(j)
        used_rows.add(i)
        used_cols.add(j)
        if len(used_rows) == N:
            break

    return np.array(row_ind), np.array(col_ind)


def solve_component(
    component: list[int],
    entries: list[Entry],
    scored_candidates: list[list[tuple]],
) -> dict[int, tuple[int, float, str, int, str]]:
    """Solve assignment for one connected component.

    For a trivial component (1 entry), simply assigns the top candidate.
    For multi-entry components, uses the Hungarian algorithm with
    **variable per-act replication** so that popular acts get enough
    slots for all entries that want them.

    Returns dict mapping entry_index → (act_num, score, mot, position, citation).
    """
    N = len(component)

    # ── Trivial: single entry ──
    if N == 1:
        idx = component[0]
        cands = scored_candidates[idx]
        if cands:
            act_num, score, mot, pos, cite = cands[0]
            return {idx: (act_num, score, mot, pos, cite)}
        return {}

    # ── Collect all unique acts in this component's candidate lists ──
    act_set: set[int] = set()
    for idx in component:
        for act_num, *_ in scored_candidates[idx]:
            act_set.add(act_num)

    if not act_set:
        return {}

    acts_list = sorted(act_set)
    M = len(acts_list)

    # ── Variable per-act replication ──
    # Count how many entries in this component have each act as a candidate
    # (at any rank). Acts wanted by more entries get more replica columns.
    act_demand: dict[int, int] = defaultdict(int)
    for idx in component:
        for act_num, *_ in scored_candidates[idx]:
            act_demand[act_num] += 1

    # Each act gets max(2, demand + 1) replica columns
    act_col_start: dict[int, int] = {}  # act_num → first column index
    act_k: dict[int, int] = {}  # act_num → number of replicas
    total_cols = 0
    for a in acts_list:
        k = max(2, act_demand.get(a, 0) + 1)
        # Cap to avoid excessively wide matrices
        k = min(k, N)
        act_col_start[a] = total_cols
        act_k[a] = k
        total_cols += k

    M_real = total_cols
    M_exp = M_real + N  # + N dummy "unresolved" columns

    # Cost matrix (Hungarian minimizes → use negative scores)
    IMPOSSIBLE = 1e6
    cost = np.full((N, M_exp), IMPOSSIBLE, dtype=np.float64)

    for i, idx in enumerate(component):
        for act_num, score, *_ in scored_candidates[idx]:
            start = act_col_start.get(act_num)
            if start is None:
                continue
            neg_score = -score
            k = act_k[act_num]
            for r in range(k):
                cost[i, start + r] = neg_score

        # Dummy "unresolved" columns — low penalty so unresolved is
        # only chosen when all real options are worse
        for d in range(N):
            cost[i, M_real + d] = -UNRESOLVED_COST

    # Solve
    if HAS_SCIPY:
        row_ind, col_ind = linear_sum_assignment(cost)
    else:
        row_ind, col_ind = _greedy_assignment(cost)

    # Build reverse map: column → act_num
    col_to_act: dict[int, int] = {}
    for a in acts_list:
        start = act_col_start[a]
        k = act_k[a]
        for r in range(k):
            col_to_act[start + r] = a

    # Map results back
    result: dict[int, tuple[int, float, str, int, str]] = {}
    for i_row, col in zip(row_ind, col_ind):
        idx = component[i_row]
        if col >= M_real:
            continue  # assigned to "unresolved" dummy

        act_num = col_to_act[col]

        # Look up the full scored-candidate info for this (entry, act)
        for a, sc, mot, pos, cite in scored_candidates[idx]:
            if a == act_num:
                result[idx] = (act_num, sc, mot, pos, cite)
                break

    return result


def global_assign(
    entries: list[Entry],
    scored_candidates: list[list[tuple]],
    acts_by_num: dict,
) -> dict[int, tuple[int, float, str, int, str]]:
    """Main global assignment orchestrator.

    1. Find connected components of entries.
    2. Solve each component independently.
    3. Merge results.

    Returns dict: entry_index → (act_num, score, mot_exact, position, citation).
    """
    components = find_connected_components(entries, scored_candidates)

    n_trivial = sum(1 for c in components if len(c) == 1)
    n_complex = sum(1 for c in components if len(c) > 1)
    max_size = max((len(c) for c in components), default=0)
    complex_sizes = sorted((len(c) for c in components if len(c) > 1), reverse=True)

    print(
        f"  Components: {len(components)} total"
        f" ({n_trivial} single, {n_complex} multi-entry)"
    )
    if complex_sizes:
        print(
            f"  Multi-entry component sizes: {complex_sizes[:10]}"
            f"{'...' if len(complex_sizes) > 10 else ''}"
            f" (max={max_size})"
        )

    # Solve each component
    assignments: dict[int, tuple[int, float, str, int, str]] = {}
    for component in components:
        result = solve_component(component, entries, scored_candidates)
        assignments.update(result)

    return assignments


# ============================================================
# Global full-name fallback for UNRESOLVED entries
# ============================================================


def global_fullname_fallback(
    entries: list[Entry],
    assignments: dict[int, tuple],
    acts_by_num: dict,
) -> dict[int, tuple[int, float, str, int, str]]:
    """Search ALL acts for UNRESOLVED entries, requiring ALL discriminant
    keywords (or their stems) to be present in the act text.

    This rescues entries whose real act is far from the page candidates
    (outside ±WINDOW) while avoiding false matches on partial name overlap
    — e.g. "Calvo-Monte (Hugo de)" must NOT match an act containing only
    "Guillelmi de Calvo-Monte" (no Hugo).

    Returns dict: entry_index → (act_num, score, mot_exact, position, citation).
    Only returns matches when the result is unambiguous (single match, or
    one clearly dominant match).
    """
    first_act = _first_act_num(acts_by_num)
    fallback: dict[int, tuple[int, float, str, int, str]] = {}

    unresolved = [i for i in range(len(entries)) if i not in assignments]
    if not unresolved:
        return {}

    n_found = 0
    n_ambiguous = 0

    for i in unresolved:
        entry = entries[i]

        # Build discriminant keyword set: non-stopword, ≥ 3 chars.
        # For each, also keep its Latin stem for inflected-form matching.
        discrim: list[tuple[str, str | None]] = []
        for kw in entry.keywords:
            if kw in _STOPWORDS or len(kw) < 3:
                continue
            stem = latin_stem(kw)
            discrim.append((kw, stem if stem != kw and len(stem) >= 3 else None))

        # Need ≥ 2 discriminant components for a reliable full-match.
        # A single keyword like "Hugo" alone would match too many acts.
        if len(discrim) < 2:
            continue

        # Scan ALL acts — require ALL discriminant keywords to be present
        hits: list[tuple[int, float, str, int, str]] = []
        for act_num, act in acts_by_num.items():
            if act_num == first_act:
                continue
            tn = act["text_norm"]

            all_present = True
            for kw, stem in discrim:
                if kw not in tn and (not stem or not stem_prefix_in_text(stem, tn)):
                    all_present = False
                    break
            if not all_present:
                continue

            # Full scoring to get mot_exact + citation
            score, mot, pos, cite = score_pair(entry, act_num, acts_by_num, first_act)
            if score > 0 and mot:
                hits.append((act_num, score, mot, pos, cite))

        if len(hits) == 1:
            fallback[i] = hits[0]
            n_found += 1
        elif len(hits) >= 2:
            hits.sort(key=lambda x: -x[1])
            # Accept only if the best hit is clearly dominant
            if hits[0][1] > hits[1][1] * 1.5:
                fallback[i] = hits[0]
                n_found += 1
            else:
                n_ambiguous += 1

    still = len(unresolved) - n_found
    print(
        f"  Global fallback: {n_found} rescued,"
        f" {n_ambiguous} ambiguous, {still} still unresolved"
    )
    return fallback


# ============================================================
# LLM-scored Hungarian: pair scoring & enhancement (v8)
# ============================================================


def prompt_llm_score_pair(label_clean: str, act_full_id: str, ctx: str) -> str:
    """Build a prompt that asks the LLM to score a (label, act) pair 0-10."""
    return f"""Tu es expert en diplomatique médiévale et latin médiéval (6e-13e siècles).

TÂCHE: Évalue si l'entrée d'index « {label_clean} » est mentionnée dans l'acte {act_full_id}.

RÈGLES LATIN MÉDIÉVAL:
- Accepte TOUTES variantes latines : cas, déclinaisons, formes abrégées.
  Ex: "Albert" = ALBERTO, Albertus, Albert, Alb.
- Accepte les équivalences latin/français: "Majus Monasterium" = "Marmoutier",
  "Carnotum"/"Carnoti" = "Chartres", etc.
- "abbate", "Abbas", "abbatis" = fonction d'abbé.
- Ordre inversé OK: "Marmoutier … abbate … ALBERTO" = match.
- Un nom de lieu peut apparaître sous forme adjectivale (Carnotensis = de Chartres).

Réponds UNIQUEMENT en JSON:
{{
  "score": <entier 0 à 10>,
  "match": true/false,
  "mot_exact": "forme exacte trouvée dans le texte (copie fidèle)",
  "citation": "courte phrase de preuve (≤ 1 phrase)",
  "raison": "explication très courte"
}}

Échelle de score:
  10 = mention explicite certaine (nom propre identique ou variante latine évidente)
  7-9 = mention très probable (variante reconnaissable, contexte cohérent)
  4-6 = mention possible mais ambiguë (homonymie, contexte incertain)
  1-3 = correspondance vague, probablement pas la bonne personne/lieu
  0 = aucune trace du terme dans l'acte

Règles réponse:
- match=true seulement si score ≥ 7
- mot_exact = copie EXACTE du texte de l'acte (latin OK)
- Si match=false → mot_exact="" et citation=""

ACTE {act_full_id}:
{ctx}
"""


def llm_score_one_pair(
    client,
    entry: "Entry",
    act_num: int,
    act: dict,
) -> dict:
    """Ask LLM to score a single (entry, act) pair.

    Returns dict with keys: score (0-10), match, mot_exact, citation.
    """
    ctx = extract_relevant_context(act["text"], entry.label_clean)
    prompt = prompt_llm_score_pair(entry.label_clean, act["full_id"], ctx)
    result = call_gemini_json(client, prompt)

    if isinstance(result, dict):
        # Normalise fields
        score = result.get("score", 0)
        if not isinstance(score, (int, float)):
            score = 0
        score = max(0, min(10, score))
        return {
            "score": score,
            "match": bool(result.get("match", False)),
            "mot_exact": str(result.get("mot_exact", "") or "").strip(),
            "citation": str(result.get("citation", "") or "").strip(),
        }

    return {"score": 0, "match": False, "mot_exact": "", "citation": ""}


def needs_llm_scoring(candidates: list[tuple]) -> bool:
    """Determine whether an entry's candidate list is ambiguous enough for LLM.

    Returns False (skip LLM) when:
      - No candidates at all.
      - All candidates below LLM_MISS_THRESHOLD (unmatchable).
      - Clear winner: top candidate has high score + mot_exact + big gap to #2.
    """
    if not candidates:
        return False

    top_score = candidates[0][1]
    top_mot = candidates[0][2]  # mot_exact

    # All candidates are weak → entry is likely unmatchable
    if top_score < LLM_MISS_THRESHOLD:
        return False

    # Strong clear winner with text match and sufficient gap
    if top_score >= LLM_OBVIOUS_MATCH_SCORE and top_mot:
        second_score = candidates[1][1] if len(candidates) > 1 else 0.0
        gap = top_score - second_score
        if gap >= LLM_OBVIOUS_MATCH_GAP:
            return False

    return True


def llm_enhance_scores(
    client,
    entries: list["Entry"],
    scored_candidates: list[list[tuple[int, float, str, int, str]]],
    acts_by_num: dict,
) -> list[list[tuple[int, float, str, int, str]]]:
    """Enhance ambiguous entries' scores via LLM calls (Step C of v8).

    For each entry where needs_llm_scoring() is True, sends the top-K
    candidates to the LLM for scoring. The LLM score replaces the
    heuristic score, and the LLM's mot_exact/citation are used when
    the LLM declares a match.

    Returns the updated scored_candidates list (modified in place).
    """
    # Collect all (entry_idx, rank) pairs that need LLM scoring
    tasks: list[tuple[int, int, int]] = []  # (entry_idx, rank, act_num)
    for i, cands in enumerate(scored_candidates):
        if not needs_llm_scoring(cands):
            continue
        for rank, (act_num, score, mot, pos, cite) in enumerate(cands[:LLM_TOP_K]):
            tasks.append((i, rank, act_num))

    if not tasks:
        print("  ℹ️  No ambiguous entries — LLM scoring skipped")
        return scored_candidates

    n_entries_needing_llm = len(set(t[0] for t in tasks))
    print(
        f"  🤖 LLM scoring: {len(tasks)} pairs"
        f" across {n_entries_needing_llm} ambiguous entries"
        f" (top-{LLM_TOP_K} each, {LLM_PAIR_WORKERS} workers)..."
    )

    # Execute LLM calls with thread pool
    results_map: dict[tuple[int, int], dict] = {}  # (entry_idx, act_num) → result

    def _score_task(task: tuple[int, int, int]) -> tuple[int, int, dict]:
        entry_idx, rank, act_num = task
        entry = entries[entry_idx]
        act = acts_by_num.get(act_num)
        if not act:
            return (
                entry_idx,
                act_num,
                {"score": 0, "match": False, "mot_exact": "", "citation": ""},
            )
        return (entry_idx, act_num, llm_score_one_pair(client, entry, act_num, act))

    with ThreadPoolExecutor(max_workers=LLM_PAIR_WORKERS) as pool:
        futures = {pool.submit(_score_task, t): t for t in tasks}
        done = 0
        for future in as_completed(futures):
            entry_idx, act_num, result = future.result()
            results_map[(entry_idx, act_num)] = result
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(
                    f"\r  LLM scored {done}/{len(tasks)} pairs...", end="", flush=True
                )

    print()  # newline after progress

    # Apply LLM scores back to scored_candidates
    n_upgraded = 0
    n_downgraded = 0
    for i, cands in enumerate(scored_candidates):
        if not any((i, c[0]) in results_map for c in cands):
            continue

        new_cands: list[tuple[int, float, str, int, str]] = []
        for act_num, h_score, h_mot, h_pos, h_cite in cands:
            llm_res = results_map.get((i, act_num))
            if llm_res is not None:
                llm_score = llm_res["score"] * LLM_SCORE_WEIGHT
                if llm_res["match"] and llm_res["mot_exact"]:
                    # LLM found a match — use LLM's mot/citation
                    mot = llm_res["mot_exact"]
                    cite = llm_res["citation"]
                    # Find position of LLM's mot_exact in act text
                    act = acts_by_num.get(act_num)
                    pos = find_word_pos(act["text"], mot) if act and mot else h_pos
                    new_cands.append((act_num, llm_score, mot, pos or -1, cite))
                    if llm_score > h_score:
                        n_upgraded += 1
                    elif llm_score < h_score:
                        n_downgraded += 1
                else:
                    # LLM says no match — use LLM score but keep heuristic mot if any
                    new_cands.append((act_num, llm_score, h_mot, h_pos, h_cite))
                    if llm_score < h_score:
                        n_downgraded += 1
            else:
                # Not LLM-scored (beyond top-K), keep heuristic
                new_cands.append((act_num, h_score, h_mot, h_pos, h_cite))

        new_cands.sort(key=lambda x: -x[1])
        scored_candidates[i] = new_cands

    print(f"  LLM results: {n_upgraded} pairs upgraded, {n_downgraded} downgraded")

    return scored_candidates


# ============================================================
# Output
# ============================================================


def _detect_footnote(mot: str | None, act: dict | None) -> str:
    """Return 'yes' if *mot* appears in a footnote but NOT in the main text.

    Uses the note-free normalised text stored in act['text_no_notes_norm'].
    Returns 'yes', 'no', or '' (if no mot or no act).
    """
    if not mot or not act:
        return ""
    mot_norm = norm(mot)
    if not mot_norm:
        return ""
    text_no_notes_norm = act.get("text_no_notes_norm", "")
    text_norm = act.get("text_norm", "")
    if not text_norm:
        return ""
    in_full = mot_norm in text_norm
    in_no_notes = mot_norm in text_no_notes_norm if text_no_notes_norm else False
    if in_full and not in_no_notes:
        return "yes"
    if in_full:
        return "no"
    return ""


def _confidence_tier(
    score: float,
    mot: str | None,
    in_footnote: str,
    delta: int | None,
) -> str:
    """Classify a resolution into a confidence tier based on multiple signals.

    Tiers:
      HIGH   — strong textual match in body text, close to page candidate
      MEDIUM — textual match present but weaker signals (footnote-only,
               large delta, or moderate score)
      LOW    — no textual match or very low score (proximity-only resolution)
    """
    has_mot = bool(mot and mot.strip())
    abs_delta = abs(delta) if delta is not None else 999

    if not has_mot or score < 2.0:
        return "LOW"
    if score >= 10.0 and in_footnote != "yes" and abs_delta <= 5:
        return "HIGH"
    if score >= 5.0:
        return "MEDIUM"
    return "LOW"


def build_output_df(
    df: pd.DataFrame,
    assignments: dict[int, tuple[int, float, str, int, str]],
    entries: list[Entry],
    acts_by_num: dict,
) -> pd.DataFrame:
    """Fill the DataFrame with resolution results from the single Hungarian pass.

    Produces the same column layout as python5/python7 for compatibility.
    """
    for col in [
        "matched_act",
        "gemini_mot",
        "citation_preuve",
        "gemini_reason_match",
        "occ_offset",
        "cand_nearest",
        "cand_delta",
        "match_method",
        "in_footnote",
        "confidence",
    ]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    resolved = 0
    unresolved = 0

    for i, entry in enumerate(entries):
        idx = entry.idx

        if i in assignments:
            act_num, score, mot, pos, cite = assignments[i]
            act = acts_by_num.get(act_num)
            act_id = act["full_id"] if act else f"act_{act_num}"
            nearest, delta = nearest_candidate_delta(act_num, entry.cand_nums)

            df.at[idx, "matched_act"] = act_id
            df.at[idx, "gemini_mot"] = mot or ""
            df.at[idx, "citation_preuve"] = cite or ""
            df.at[idx, "gemini_reason_match"] = f"HUNGARIAN (score={score:.2f})"
            df.at[idx, "occ_offset"] = str(pos) if pos >= 0 else ""
            df.at[idx, "cand_nearest"] = str(nearest) if nearest is not None else ""
            df.at[idx, "cand_delta"] = str(delta) if delta is not None else ""
            df.at[idx, "match_method"] = "HUNGARIAN"
            footnote = _detect_footnote(mot, act)
            df.at[idx, "in_footnote"] = footnote
            df.at[idx, "confidence"] = _confidence_tier(
                score,
                mot,
                footnote,
                delta,
            )
            resolved += 1

        else:
            df.at[idx, "matched_act"] = ""
            df.at[idx, "gemini_mot"] = ""
            df.at[idx, "citation_preuve"] = ""
            df.at[idx, "gemini_reason_match"] = "UNRESOLVED"
            df.at[idx, "occ_offset"] = ""
            df.at[idx, "cand_nearest"] = ""
            df.at[idx, "cand_delta"] = ""
            df.at[idx, "match_method"] = "UNRESOLVED"
            df.at[idx, "in_footnote"] = ""
            df.at[idx, "confidence"] = "UNRESOLVED"
            unresolved += 1

    print(
        f"\n{G}✅ Resolved: {resolved}/{len(entries)}"
        f" ({100 * resolved / max(len(entries), 1):.1f}%){W_C}"
    )
    if unresolved:
        print(f"{Y}⚠️  Unresolved: {unresolved}{W_C}")

    return df


def print_summary(
    entries: list[Entry],
    assignments: dict[int, tuple],
    df: pd.DataFrame | None = None,
) -> None:
    """Print delta distribution and resolution summary."""
    total = len(entries)
    resolved = len(assignments)

    # Delta distribution
    deltas: list[int] = []
    for i, tup in assignments.items():
        act_num = tup[0]
        entry = entries[i]
        if entry.cand_nums:
            _, delta = nearest_candidate_delta(act_num, entry.cand_nums)
            if delta is not None:
                deltas.append(abs(delta))

    if deltas:
        d0 = sum(1 for d in deltas if d == 0)
        d1_3 = sum(1 for d in deltas if 1 <= d <= 3)
        d4_10 = sum(1 for d in deltas if 4 <= d <= 10)
        d11_20 = sum(1 for d in deltas if 11 <= d <= 20)
        d21plus = sum(1 for d in deltas if d > 20)
        nd = len(deltas)
        print(
            f"\n{B}📊 Delta distribution (|Δ| = distance from nearest candidate):{W_C}"
        )
        print(f"  |Δ|=0:     {d0:4d}  ({100 * d0 / nd:.1f}%)")
        print(f"  |Δ|=1-3:   {d1_3:4d}  ({100 * d1_3 / nd:.1f}%)")
        print(f"  |Δ|=4-10:  {d4_10:4d}  ({100 * d4_10 / nd:.1f}%)")
        print(f"  |Δ|=11-20: {d11_20:4d}  ({100 * d11_20 / nd:.1f}%)")
        print(f"  |Δ|>20:    {d21plus:4d}  ({100 * d21plus / nd:.1f}%)")

    # Method breakdown
    n_unr = total - resolved
    print(f"\n{B}📊 Method breakdown:{W_C}")
    print(f"  Hungarian:   {resolved:4d}  ({100 * resolved / max(total, 1):.1f}%)")
    print(f"  Unresolved:  {n_unr:4d}  ({100 * n_unr / max(total, 1):.1f}%)")

    # Score distribution
    all_scores = [tup[1] for tup in assignments.values()]
    if all_scores:
        print(f"\n{B}📊 Score distribution:{W_C}")
        print(f"  Min:    {min(all_scores):.2f}")
        print(f"  Median: {sorted(all_scores)[len(all_scores) // 2]:.2f}")
        print(f"  Mean:   {sum(all_scores) / len(all_scores):.2f}")
        print(f"  Max:    {max(all_scores):.2f}")

    # Confidence distribution
    if df is not None and "confidence" in df.columns:
        print(f"\n{B}📊 Confidence tiers:{W_C}")
        for tier in ["HIGH", "MEDIUM", "LOW", "UNRESOLVED"]:
            cnt = int((df["confidence"] == tier).sum())
            if cnt > 0:
                print(f"  {tier:12s}  {cnt:4d}  ({100 * cnt / max(total, 1):.1f}%)")

    print(f"\n{G}{'=' * 80}{W_C}")
    print(
        f"{G}✅ resolve — LLM-scored Hungarian complete:"
        f" {resolved}/{total} entries resolved"
        f" ({100 * resolved / max(total, 1):.1f}%){W_C}"
    )
    print(f"{G}{'=' * 80}{W_C}")


# ============================================================
# Main
# ============================================================


def write_score_breakdown_csv(
    csv_path: str,
    entries: list[Entry],
    assignments: dict[int, tuple],
    acts_by_num: dict,
) -> None:
    """Write a diagnostic CSV with per-component score breakdown."""
    cols = [
        "entry_idx",
        "item_label",
        "act_num",
        "act_id",
        "method",
        "total",
        "s_expr",
        "s_kw",
        "s_text",
        "s_form",
        "s_prox",
        "s_direct",
        "s_body",
        "s_page_kw",
        "expr_sim",
        "kw_ratio",
        "form_sim",
        "min_dist",
        "body_match",
        "text_found",
        "filtered",
    ]

    rows: list[dict] = []

    for i, tup in sorted(assignments.items()):
        act_num = tup[0]
        entry = entries[i]
        bd = _score_breakdown.get((entry.idx, act_num), {})
        act = acts_by_num.get(act_num)
        act_id = act["full_id"] if act else f"act_{act_num}"
        row = {
            "entry_idx": entry.idx,
            "item_label": entry.label_raw,
            "act_num": act_num,
            "act_id": act_id,
            "method": "HUNGARIAN",
        }
        for c in cols[5:]:
            row[c] = bd.get(c, "")
        rows.append(row)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=cols, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    print(f"  📊 Score breakdown written: {csv_path} ({len(rows)} rows)")


def write_debug_scoring_csv(csv_out: str, entries: list["Entry"]) -> None:
    """Write per-component score breakdown CSV for diagnostic analysis (P1).

    Only contains pairs recorded by score_pair when DEBUG_SCORING is True.
    """
    if not _score_breakdown:
        return
    debug_path = csv_out.replace(".csv", "_score_debug.csv")
    rows = []
    for (entry_idx, act_num), breakdown in sorted(_score_breakdown.items()):
        entry = entries[entry_idx] if entry_idx < len(entries) else None
        row = {
            "entry_idx": entry_idx,
            "item_label": entry.label[:80] if entry else "",
            "act_num": act_num,
        }
        row.update(breakdown)
        rows.append(row)
    df_dbg = pd.DataFrame(rows)
    df_dbg.to_csv(debug_path, sep=";", index=False, encoding="utf-8-sig")
    print(f"  {G}📊 Debug scoring breakdown: {debug_path} ({len(rows)} pairs){W_C}")


def main():
    global LLM_BACKEND, GEMINI_MODEL
    global VLLM_MODEL, VLLM_BASE_URL
    global ILAAS_MODEL, ILAAS_API_KEY, ILAAS_BASE_URL
    global _first_act_num_cache
    global DEBUG_SCORING, USE_IDF_WEIGHTING

    args = build_cli()

    # ── Apply settings from CLI ──
    if args.debug_scoring:
        DEBUG_SCORING = True
    if args.no_idf:
        USE_IDF_WEIGHTING = False

    # Apply LLM config
    LLM_BACKEND = args.backend
    if args.model:
        if LLM_BACKEND == "gemini":
            GEMINI_MODEL = args.model
        elif LLM_BACKEND == "ilaas":
            ILAAS_MODEL = args.model
        elif LLM_BACKEND == "vllm":
            VLLM_MODEL = args.model
    if args.vllm_url:
        VLLM_BASE_URL = args.vllm_url
    if getattr(args, "ilaas_key", None):
        ILAAS_API_KEY = args.ilaas_key
    if getattr(args, "ilaas_url", None):
        ILAAS_BASE_URL = args.ilaas_url

    xml_path = args.xml
    if not os.path.exists(xml_path):
        print(f"{R}❌ XML not found: {xml_path}{W_C}")
        sys.exit(1)

    all_xml = [xml_path] + list(args.xml_extra or [])
    for xp in args.xml_extra or []:
        if not os.path.exists(xp):
            print(f"{R}❌ Extra XML not found: {xp}{W_C}")
            sys.exit(1)

    xml_stem = Path(xml_path).stem
    xml_dir = str(Path(xml_path).parent)
    csv_out = args.csv_out or os.path.join(xml_dir, f"{xml_stem}_INDEX_RESOLVED_v8.csv")
    window = args.window
    use_llm = args.llm

    # ── Banner ──
    print(f"\n{B}{'=' * 80}{W_C}")
    print(f"{B}📖 resolve.py — LLM-scored Hungarian TEI Index Resolution{W_C}")
    flags = ["Heuristic"]
    if use_llm:
        flags.append(f"LLM({LLM_BACKEND})")
    flags.append("Hungarian")
    print(f"{B}   Pipeline: {' → '.join(flags)}{W_C}")
    print(f"{B}{'=' * 80}{W_C}\n")

    # ── Stage 1: Load acts from XML ──
    if len(all_xml) > 1:
        print(f"{B}📚 Multi-XML mode: {len(all_xml)} files{W_C}")
        for xp in all_xml:
            print(f"   • {xp}")
        print()

    acts_by_num, page_to_acts = load_acts_multi(all_xml)
    if not acts_by_num:
        print(f"{R}❌ No acts loaded from XML.{W_C}")
        sys.exit(1)

    # Initialize first-act cache
    _first_act_num_cache = min(acts_by_num.keys()) if acts_by_num else None

    # ── Stage 1b: Load or extract index entries ──
    if args.csv_in:
        if not os.path.exists(args.csv_in):
            print(f"{R}❌ CSV not found: {args.csv_in}{W_C}")
            sys.exit(1)
        print(f"{B}📂 Loading existing CSV: {args.csv_in}{W_C}")
        df = pd.read_csv(args.csv_in, sep=";", encoding="utf-8-sig", dtype={"ref_n": str})
        if "Terme_row" in df.columns and "item_label" not in df.columns:
            df.rename(columns={"Terme_row": "item_label"}, inplace=True)
    else:
        print(f"{B}📑 Extracting index from XML...{W_C}")
        rows = extract_index_entries(xml_path, acts_by_num, page_to_acts)
        if not rows:
            print(f"{R}❌ No index entries extracted.{W_C}")
            sys.exit(1)

        extraction_csv = os.path.join(xml_dir, f"{xml_stem}_INDEX_EXTRACTED_v8.csv")
        write_extraction_csv(rows, extraction_csv)

        if args.extract_only:
            print(f"\n{G}✅ Extraction complete: {extraction_csv}{W_C}")
            return

        df = pd.DataFrame(rows)

    for col in ("item_label", "candidates"):
        if col not in df.columns:
            print(f"{R}❌ Missing required column: '{col}'{W_C}")
            sys.exit(1)

    # ══════════════════════════════════════════════════════════
    # Direct citations already identify a TEXT or a page in the edition.
    link_type = ""
    if not df.empty and "link_type" in df.columns:
        link_types = df["link_type"].fillna("").astype(str).str.strip().unique()
        if len(link_types) == 1:
            link_type = link_types[0]
    direct_methods = {
        "censier_page": "DIRECT_CENSIER_PAGE",
        "index_reference": "DIRECT_INDEX_REFERENCE",
    }
    if link_type in direct_methods:
        if "direct_target" not in df.columns:
            sys.exit("Missing required column: direct_target")
        targets = df["direct_target"].fillna("").astype(str).str.strip()
        if (targets == "").any():
            sys.exit("Empty direct_target in direct-reference CSV.")

        if link_type == "index_reference":
            known_ids = {act["full_id"] for act in acts_by_num.values()}
            for source_path in all_xml:
                root = ET.parse(source_path).getroot()
                known_ids.update(
                    part.get(f"{XML_NS}id")
                    for part in _find_all(root, './/tei:back/tei:div[@type="appendice"]/tei:div')
                )
            unknown_ids = sorted(set(targets) - known_ids)
            if unknown_ids:
                sys.exit("Unknown direct target(s): " + ", ".join(unknown_ids))

        method = direct_methods[link_type]
        for col in (
            "matched_act", "gemini_reason_match", "citation_preuve",
            "gemini_mot", "occ_offset", "cand_nearest", "cand_delta",
            "match_method", "in_footnote", "confidence",
        ):
            if col not in df.columns:
                df[col] = ""

        df["matched_act"] = targets
        df["gemini_reason_match"] = method
        df["citation_preuve"] = ""
        df["gemini_mot"] = ""
        df["occ_offset"] = ""
        df["cand_nearest"] = df.get("page_pbN", "")
        df["cand_delta"] = "0"
        df["match_method"] = method
        df["in_footnote"] = "no"
        df["confidence"] = "HIGH"

        csv_out = args.csv_out or os.path.join(
            xml_dir, f"{xml_stem}_INDEX_RESOLVED_v8.csv"
        )
        df.to_csv(csv_out, sep=";", index=False, encoding="utf-8-sig")
        print(f"{method}: {len(df)} links written to {csv_out}")
        return

    # Stage 2: LLM-scored Hungarian Resolution
    # ══════════════════════════════════════════════════════════
    print(f"\n{B}{'=' * 80}{W_C}")
    print(f"{B}🔬 STAGE 2: LLM-scored Hungarian Resolution{W_C}")
    print(f"{B}{'=' * 80}{W_C}\n")

    # ── Step A: Pre-compute ──
    print(f"{B}⚙️  Pre-computing text folds for {len(acts_by_num)} acts...{W_C}")
    precompute_act_folds(acts_by_num)

    if USE_IDF_WEIGHTING:
        global _keyword_idf
        _keyword_idf = compute_keyword_idf(acts_by_num)
        print(
            f"  IDF computed for {len(_keyword_idf)} tokens"
            f" across {len(acts_by_num)} acts"
        )
    else:
        print("  IDF weighting disabled (--no-idf)")

    # ── Step A: Prepare entries ──
    print(f"{B}📋 Preparing {len(df)} index entries...{W_C}")
    entries = prepare_entries(df, acts_by_num)

    n_single = sum(1 for e in entries if len(e.cand_nums) == 1)
    n_multi = sum(1 for e in entries if len(e.cand_nums) > 1)
    n_none = sum(1 for e in entries if not e.cand_nums)
    print(
        f"  {n_single} single-candidate, {n_multi} multi-candidate,"
        f" {n_none} no candidates"
    )

    # ── Step B: Heuristic pre-score ALL entries ──
    print(f"\n{B}📊 Step B: Heuristic scoring ALL entries (window=±{window})...{W_C}")
    scored = score_all_entries(entries, acts_by_num, window)

    n_with_match = sum(1 for cands in scored if cands)
    avg_cands = sum(len(c) for c in scored) / max(len(entries), 1)
    print(
        f"  {n_with_match}/{len(entries)} entries have ≥1 scored candidate"
        f"  (avg {avg_cands:.1f} candidates/entry)"
    )

    # ── Step C: LLM scoring of ambiguous pairs ──
    if use_llm:
        print(f"\n{B}🤖 Step C: LLM scoring of ambiguous pairs ({LLM_BACKEND})...{W_C}")
        client = get_client()
        scored = llm_enhance_scores(client, entries, scored, acts_by_num)
    else:
        n_ambiguous = sum(1 for cands in scored if needs_llm_scoring(cands))
        print(
            f"\n  ℹ️  {n_ambiguous} entries have ambiguous scoring"
            f" (use --llm to LLM-score them)"
        )

    # ── Step D: Hungarian assignment (sole pass) ──
    print(f"\n{B}🎯 Step D: Hungarian assignment for {len(entries)} entries...{W_C}")
    assignments = global_assign(entries, scored, acts_by_num)
    print(f"  Assigned: {len(assignments)}/{len(entries)}")

    # ── Step D2: Global full-name fallback for unresolved entries ──
    n_unresolved_before = len(entries) - len(assignments)
    if n_unresolved_before > 0:
        print(
            f"\n{B}🔍 Step D2: Global full-name fallback"
            f" ({n_unresolved_before} unresolved)...{W_C}"
        )
        fallback = global_fullname_fallback(entries, assignments, acts_by_num)
        fallback_indices = set(fallback.keys())
        assignments.update(fallback)
    else:
        fallback_indices = set()

    # ── Step E: Build output ──
    print(f"\n{B}📝 Step E: Building output...{W_C}")
    df = build_output_df(df, assignments, entries, acts_by_num)

    # Mark fallback entries with their own match_method
    for i in fallback_indices:
        idx = entries[i].idx
        df.at[idx, "match_method"] = "GLOBAL_FALLBACK"

    # Write output CSV
    df.to_csv(csv_out, sep=";", index=False, encoding="utf-8-sig")
    print(f"\n{G}💾 Output written: {csv_out}{W_C}")

    # Write debug scoring CSV if requested
    if DEBUG_SCORING:
        debug_csv = csv_out.replace(".csv", "_score_breakdown.csv")
        write_score_breakdown_csv(debug_csv, entries, assignments, acts_by_num)
        write_debug_scoring_csv(csv_out, entries)

    # Print summary
    print_summary(entries, assignments, df=df)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{Y}🛑 Interrupted by user.{W_C}")
    except Exception as e:
        print(f"\n{R}💀 Critical error: {e}{W_C}")
        import traceback

        traceback.print_exc()
