#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
index_extract_id_inject.py — Pipeline pour index TEI normalisés / nettoyés.

Trois étapes :
  1) EXTRACT  : Extraire les entrées d'index en CSV (1 ligne = 1 <ref>).
  2) XML:ID   : Créer des @xml:id sur chaque <rs> dans les index + sur chaque <item>.
  3) INJECT   : Réinjecter @target sur les <ref> à partir d'un CSV résolu
                (colonne matched_act).

Usage :
  # A) Extraire + ajouter xml:id → CSV + XML préparé
  python index_extract_id_inject.py --xml Montmartre.xml

  # B) Avec CSV résolu → injecter les targets
  python index_extract_id_inject.py --xml Montmartre.xml \
      --csv-in Montmartre_INDEX_RESOLVED_v7.csv --inject-targets

  # C) Mode batch sur plusieurs fichiers
  python index_extract_id_inject.py --xml Montmartre.xml Maintenon.xml Corbeil-S-Spire.xml

  # D) Fichiers XML extra pour le mapping page→actes
  python index_extract_id_inject.py --xml Cartulaire_NDP_4.xml \
      --xml-extra Cartulaire_NDP_1.xml Cartulaire_NDP_2.xml Cartulaire_NDP_3.xml
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import unicodedata
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lxml import etree as ET

# ============================================================
# Constantes TEI / XML
# ============================================================

TEI_NS = "http://www.tei-c.org/ns/1.0"
TEI = f"{{{TEI_NS}}}"
XML_NS_URI = "http://www.w3.org/XML/1998/namespace"
XML_ID = f"{{{XML_NS_URI}}}id"
NS = {"tei": TEI_NS, "xml": XML_NS_URI}

ROMAN_TO_INT = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7}
INT_TO_ROMAN = {v: k for k, v in ROMAN_TO_INT.items()}

_ROMAN_VALUES = [
    ("M", 1000),
    ("CM", 900),
    ("D", 500),
    ("CD", 400),
    ("C", 100),
    ("XC", 90),
    ("L", 50),
    ("XL", 40),
    ("X", 10),
    ("IX", 9),
    ("V", 5),
    ("IV", 4),
    ("I", 1),
]


def parse_roman_numeral(s: str) -> Optional[int]:
    """Parse an arbitrary Roman numeral (I..MMMCMXCIX) to int, or None."""
    s = s.strip().upper()
    if not s or not re.fullmatch(r"[IVXLCDM]+", s):
        return None
    result = 0
    i = 0
    for roman, val in _ROMAN_VALUES:
        while s[i : i + len(roman)] == roman:
            result += val
            i += len(roman)
    return result if i == len(s) else None


# Couleurs terminal
G, Y, R, B, W = "\033[92m", "\033[93m", "\033[91m", "\033[94m", "\033[0m"

# ============================================================
# Profils par cartulaire
# Chaque clé = stem du fichier XML (sans extension).
# Les valeurs surchargent les paramètres par défaut de extract_and_prepare.
# ============================================================

PROFILES: Dict[str, Dict[str, Any]] = {
    # Chartres : items avec N <rs> = variantes orthographiques d'un même lieu
    # → joindre "Aconvilla ; Ascònvilla ; Ascumvilla ; ..." comme label unique
    "Chartres-N-D": {
        "join_multi_rs": True,
        "multi_rs_sep": " ; ",
    },
    # Cartulaire NDP multi-tomes : traitement standard, tome détecté via filename
    "Cartulaire_NDP_4": {},
    "Cartulaire_NDP_3": {},
    "Cartulaire_NDP_2": {},
    "Cartulaire_NDP_1": {},
    # Corbeil : table des actes mélangée à l'index, filtrée par _BAD_ACTLIKE_RE
    "Corbeil-S-Spire": {},
    # Vaux : sous-entrées avec <rs> plain-text fréquentes
    "Vaux-de-Cernay": {},
    # Les autres utilisent les paramètres CLI sans surcharge
}


def _get_profile(stem: str) -> Dict[str, Any]:
    """Retourner le profil pour un fichier donné (stem), ou {} si absent."""
    # Correspondance exacte d'abord, puis préfixe (ex: Cartulaire_NDP_4_bis)
    if stem in PROFILES:
        return PROFILES[stem]
    for key in PROFILES:
        if stem.startswith(key):
            return PROFILES[key]
    return {}


# ============================================================
# Utilitaires
# ============================================================


def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def slugify(s: str, max_len: int = 56) -> str:
    """Slug ASCII à partir d'un label Unicode."""
    s = (s or "").strip()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len].strip("_") or "item"


# Abréviations de page qu'on trouve dans <abbr> à l'intérieur de <rs>
_PAGE_ABBR_RE = re.compile(r"^(?:pp?|col|fol|ff?|t)\.?$", re.IGNORECASE)

# Nettoyage final de labels
_TRAILING_PAGE_RE = re.compile(r"[,;:\s]*\b(?:pp?|col|fol|ff?)\.?\s*$", re.IGNORECASE)

# --- FIX normalisation (résidus CSV) ---

# 1) S-Christophe : "lxxxv, Neuville-en-Hez (la)" etc.
_LEADING_ROMAN_LOWER_COMMA_RE = re.compile(r"^\s*[ivxlcdm]{1,10}\s*,\s*", re.IGNORECASE)

# 2) Corbeil-S-Spire : "II Littera de..." / "III Statutum..." etc. (pas un index)
_BAD_ACTLIKE_RE = re.compile(
    r"^\s*(?:VII|VI|IV|V|III|II|I)\s+"
    r"(?:littera|statutum|carta|instrumentum|confirmatio|donatio|transactio|conventio)\b",
    re.IGNORECASE,
)

# 2b) Corbeil : "1 o Privilegium..." / "2 o Carta..." (table des actes, pas un index)
_BAD_ORDINAL_PREFIX_RE = re.compile(
    r"^\s*\d+\s*[eo°]+\s+[A-Z]",
)

# 3) Chartres : "... , I. 67" en fin de label
_TRAILING_TOME_PAGE_SUFFIX_RE = re.compile(
    r"(?:,\s*|\s+)(?:VII|VI|IV|V|III|II|I)\.\s*\d+\s*$", re.IGNORECASE
)


def _fix_label_normalisation(label: str) -> str:
    """Corriger quelques pollutions fréquentes dans item_label."""
    s = _norm_space(label)

    # (1) enlever "lxxxv," etc.
    s = _LEADING_ROMAN_LOWER_COMMA_RE.sub("", s).strip()

    # (3) enlever ", I. 67" etc. en fin
    s = _TRAILING_TOME_PAGE_SUFFIX_RE.sub("", s).strip()

    # nettoyage ponctuation résiduelle
    s = re.sub(r"^[,;:\s\-\u2013\u2014]+", "", s).strip()
    s = re.sub(r"[,;:\s.]+$", "", s).strip()
    return s


def _should_skip_row_by_label(label: str) -> bool:
    """Filtre les lignes qui ne sont visiblement pas des entrées d'index."""
    s = _norm_space(label)
    return bool(_BAD_ACTLIKE_RE.match(s)) or bool(_BAD_ORDINAL_PREFIX_RE.match(s))


def _rs_text_clean(rs_elem: ET._Element) -> str:
    """Extraire le texte d'un <rs> en excluant <abbr>(p./pp./col.) et <note>."""
    parts: List[str] = []

    def _space_append(text: str) -> None:
        """Ajouter text en insérant un espace si nécessaire (mots collés)."""
        if not text:
            return
        if parts and parts[-1] and parts[-1][-1].isalnum() and text[0].isalnum():
            parts.append(" ")
        parts.append(text)

    def _walk(el):
        # Sauter les <note> (notes savantes inline, pas du label)
        if el.tag == f"{TEI}note":
            if el.tail:
                _space_append(el.tail)
            return
        # Sauter les <abbr> qui contiennent "p.", "pp.", etc.
        if el.tag == f"{TEI}abbr":
            abbr_text = "".join(el.itertext()).strip().rstrip(".")
            if _PAGE_ABBR_RE.match(abbr_text + "."):
                if el.tail:
                    _space_append(el.tail)
                return
        if el.text:
            _space_append(el.text)
        for child in el:
            _walk(child)
        if el.tail:
            _space_append(el.tail)

    # Ne pas inclure le tail du rs lui-même
    if rs_elem.text:
        parts.append(rs_elem.text)
    for child in rs_elem:
        _walk(child)

    label = _norm_space("".join(parts))
    # Nettoyer trailing ", p", ", pp.", ", col."
    label = _TRAILING_PAGE_RE.sub("", label).strip()
    label = re.sub(r"[,;:\s.]+$", "", label).strip()
    return label


def _rs_variants_comma_to_semicolon(label: str) -> str:
    """Convertir 'Forma1, Forma2, Forma3 (note géo)' → 'Forma1 ; Forma2 ; Forma3 (note géo)'.

    Appliqué uniquement quand les segments séparés par virgule ressemblent à des
    variantes orthographiques : courts (≤ 50 chars), sans point interne de phrase,
    et sans préposition isolée (ce qui indiquerait 'Nom, fonction').
    La parenthèse finale éventuelle est conservée attachée au dernier segment.
    """
    if "," not in label:
        return label

    # Détacher une parenthèse finale éventuelle (note géographique)
    m_paren = re.match(r"^(.*?)\s*(\([^)]+\))\s*$", label)
    if m_paren:
        core, suffix = m_paren.group(1).strip(), " " + m_paren.group(2).strip()
    else:
        core, suffix = label, ""

    parts = [p.strip() for p in core.split(",") if p.strip()]
    if len(parts) < 2:
        return label

    # Les vraies variantes orthographiques commencent toutes par une majuscule.
    # Si une partie commence par une minuscule, c'est une description/fonction
    # (ex. "Adam, subdiaconus" ou "Aaleis, femme de...") → ne pas convertir.
    # On accepte aussi les parties entre parenthèses (note géo détachée plus haut).
    for p in parts:
        if not p[0].isupper():
            return label
        if len(p) > 60 or re.search(r"\.\s", p):
            return label

    return " ; ".join(parts) + suffix


def _clean_label_final(label: str) -> str:
    """Nettoyage final d'un label : retirer ponctuation en tête/queue, p., numéros isolés."""
    label = re.sub(r"^[,;:\s\-\u2013\u2014]+", "", label).strip()
    label = _TRAILING_PAGE_RE.sub("", label).strip()
    label = re.sub(r"[,;:\s.]+$", "", label).strip()
    return label


def _strip_page_numbers(label: str) -> str:
    """Retirer les séries de numéros de page qui polluent le label.

    Patterns reconnus :
      - "Name. I — IV, 19, 21, 27, ..."  (compound multi-tomes NDP4)
      - "Name — II. 20, II. 43, ..."      (Chartres)
      - "Name, XLIV, XLV, 38, [45], ..."  (Orléans)
      - "Name, 512, (variant)540, ..."     (variantes Orléans)
      - "Name, pp.,,,,, ..."              (refs vides)
    """
    # Nettoyer les séquences "pp.,,," ou "p.," (refs vides)
    # \b empêche de grignoter le "p" de mots comme "Ep." (abréviation d'Epernon)
    label = re.sub(r",?\s*\bpp?\.[\s,]+", ", ", label)
    label = re.sub(r",{2,}", ",", label)
    label = re.sub(r"[,\s]+$", "", label).strip()

    # Pattern 1 : "Name. I — IV, 19, ..." ou "Name — II. 20, ..."
    m = re.match(r"^(.+?)(?:\.?\s*[IVX]+\s*\u2014|\s*\u2014\s*[IVX]+\.?\s*\d)", label)
    if m:
        return m.group(1).strip().rstrip(",;:. ")

    # Pattern 1b : "Name, II. 98, II. 99, ..." (Chartres tome.page refs)
    m2 = re.search(r"(?:,\s*)[IVX]+\.\s*\d+(?:,\s*[IVX]+\.\s*\d+)", label)
    if m2:
        before = label[: m2.start()].strip().rstrip(",;:. ")
        if before and len(before) >= 3:
            return before

    # Pattern 2 : ≥ 2 éléments consécutifs qui sont des numéros/refs
    parts = re.split(r",\s*", label)
    if len(parts) >= 3:
        cut_at = None
        consecutive_nums = 0
        for i, part in enumerate(parts):
            raw = part.strip()
            p = raw.strip("[]() ")
            is_num = (
                bool(re.fullmatch(r"[IVXLCDM]+\.?", p, re.IGNORECASE))
                or bool(re.fullmatch(r"\d{1,4}", p))
                or bool(re.fullmatch(r"\([^)]+\)\s*\d{1,4}", raw))
                or bool(re.fullmatch(r"\[\d{1,4}\]", raw))
                or bool(re.fullmatch(r"\d{3,}", p))
                or bool(re.fullmatch(r"pp?\.?\s*[IVXLCDM,\s]+", p, re.IGNORECASE))
                or bool(re.fullmatch(r"\((?:dux|rex|comes)\)", raw, re.IGNORECASE))
            )
            if is_num:
                consecutive_nums += 1
                if consecutive_nums >= 2 and cut_at is None:
                    cut_at = i - 1
            else:
                consecutive_nums = 0

        if cut_at is not None and cut_at >= 1:
            clean = ", ".join(parts[:cut_at]).strip().rstrip(",;:. ")
            if clean and len(clean) >= 3:
                return clean

    # Pattern 3 : trailing "I. I. I." (tome markers orphelins) ou "II. II. II."
    # Boucle simple au lieu de regex (évite catastrophic backtracking)
    label = label.strip()
    changed = True
    while changed:
        changed = False
        m_trail = re.search(r",?\s*[IVX]+\.\s*$", label)
        if m_trail:
            label = label[: m_trail.start()].strip()
            changed = True
    label = label.rstrip(",;:. ")

    # Pattern 4 : romain isolé en fin sans point (", I" / ", II" / ", XIX" etc.)
    label = re.sub(r",\s*[IVX]{1,6}\s*$", "", label).strip()
    label = label.rstrip(",;:. ")

    return label


def _sniff_delimiter(header_line: str) -> str:
    if not header_line:
        return ";"
    counts = {c: header_line.count(c) for c in [";", "\t", ","]}
    best = max([";", "\t", ","], key=lambda c: (counts[c], 1 if c == ";" else 0))
    return best if counts[best] > 0 else ";"


# ============================================================
# CSV I/O
# ============================================================

CSV_FIELDNAMES = [
    "REF",
    "page_code",
    "page_pbN",
    "item_label",
    "candidates",
    "existing_target",
    "existing_n",
    "matched_act",
    "gemini_reason_match",
    "citation_preuve",
    "gemini_mot",
    "occ_offset",
    "cand_nearest",
    "cand_delta",
    "match_method",
    "ref_corresp",
    "item_xmlid",
    "rs_xmlid",
    "ref_index",
    "ref_target",
    # Colonnes ajoutées par resolve.py / assess.py
    "confidence",
    "in_footnote",
    "original_matched_act",
    "item_xml_id",
    "global_suggestion",
    "global_suggestion_quality",
    "global_suggestion_mot",
    "global_suggestion_citation",
    "global_suggestion_explanation",
]


def read_csv_rows(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="", errors="replace") as f:
        first = f.readline()
        if not first:
            return []
        delim = _sniff_delimiter(first)
        f.seek(0)
        return list(csv.DictReader(f, delimiter=delim))


def write_csv_rows(
    path: str, rows: List[dict], fieldnames: Optional[List[str]] = None
) -> None:
    if not rows:
        print(f"{Y}⚠️  Aucune ligne à écrire dans {path}{W}")
        return
    if fieldnames is None:
        extra = [k for k in rows[0].keys() if k not in CSV_FIELDNAMES]
        fieldnames = CSV_FIELDNAMES + extra

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(
            f, fieldnames=fieldnames, delimiter=";", extrasaction="ignore"
        )
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"{G}💾 CSV écrit : {path} ({len(rows)} lignes){W}")


# ============================================================
# Chargement actes / pages (minimal — pour remplir 'candidates')
# ============================================================


def _detect_tome_from_filename(xml_path: str) -> Optional[int]:
    m = re.search(r"_(\d+)$", Path(xml_path).stem)
    return int(m.group(1)) if m else None


def _detect_tome_from_pb(root: ET._Element) -> Optional[int]:
    for pb in root.iter(f"{TEI}pb"):
        t = pb.get("t")
        if t and t.isdigit():
            return int(t)
    return None


def make_page_code(tome: int, page: int, pad: int = 3) -> str:
    return f"t{tome}_p{page:0{pad}d}"


def detect_page_format(page_to_acts: Dict[str, List[str]]) -> str:
    for pg in page_to_acts:
        if re.match(r"t\d+_p\d+", str(pg)):
            return "multi_tome"
    for pg in page_to_acts:
        if re.match(r"\d+_\d{3,}", str(pg)):
            return "vol_page"
    return "simple"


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


def load_acts_pages(
    xml_paths: List[str],
    *,
    pad: int = 3,
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Charge act_id → act_id, page_code → [act_ids]."""
    acts: Dict[str, str] = {}
    page_to_acts: Dict[str, List[str]] = {}

    for xp in xml_paths:
        if not os.path.exists(xp):
            print(f"{R}❌ XML introuvable : {xp}{W}")
            continue

        parser = ET.XMLParser(recover=True, encoding="utf-8", huge_tree=True)
        tree = ET.parse(xp, parser=parser)
        root = tree.getroot()

        tome = _detect_tome_from_filename(xp)
        if tome is None:
            tome = _detect_tome_from_pb(root)
        if tome is None:
            tome = 1

        act_count = 0
        for art in root.xpath('.//tei:text[@subtype="article"]', namespaces=NS):
            act_id = (art.get(XML_ID) or art.get("id") or "").strip()
            if not act_id:
                continue
            acts[act_id] = act_id
            act_count += 1

            for pb in art.xpath(".//tei:pb[@n]", namespaces=NS):
                n = (pb.get("n") or "").strip()
                if not n:
                    continue
                pc = None
                if re.match(r"t\d+_p\d+", n):
                    # Already in canonical format: t4_p121
                    pc = n
                elif re.match(r"(\d+)_(\d+)", n):
                    # vol_page format: 1_0274 → t1_p274
                    mv = re.match(r"(\d+)_(\d+)", n)
                    vol_tome = int(mv.group(1))
                    vol_page = int(mv.group(2))
                    pc = make_page_code(vol_tome, vol_page, pad=pad)
                elif n.isdigit():
                    pc = make_page_code(tome, int(n), pad=pad)
                else:
                    m = re.search(r"(\d+)", n)
                    pc = make_page_code(tome, int(m.group(1)), pad=pad) if m else None
                if pc:
                    page_to_acts.setdefault(pc, [])
                    if act_id not in page_to_acts[pc]:
                        page_to_acts[pc].append(act_id)

        print(f"{B}📖 {Path(xp).name}: {act_count} actes, tome={tome}{W}")

    print(f"{G}✅ Total : {len(acts)} actes, {len(page_to_acts)} pages indexées{W}\n")
    return acts, page_to_acts


# ============================================================
# Parseurs pour les items d'index
# ============================================================

_BARE_REF_RE = re.compile(r"^(\d{1,4})(?=[,;.\s:\)\u2014\u2013]|$)")
_COMPOUND_TOME_RE = re.compile(r"(?:^|[,.\s;:])\s*(VII|VI|IV|V|III|II|I)\s*[.,;:]\s*")
_COMPOUND_TRAILING_TOME_RE = re.compile(
    r"[,.\s;:]+(?:VII|VI|IV|V|III|II|I)\s*[.,;:\s]*$"
)
_COMPOUND_REF_MARKER_RE = re.compile(r"\x00REF(\d+)\x00")


class _SyntheticRef:
    """Ref synthétique pour les numéros nus dans le texte."""

    def __init__(self, text: str):
        self.text = text
        self.tag = "synthetic_ref"
        self._attrs: Dict[str, str] = {}

    def get(self, key: str, default: str = "") -> str:
        return self._attrs.get(key, default)


def infer_tome_from_text(text: str) -> Optional[int]:
    matches = list(re.finditer(r"\b(VII|VI|IV|V|III|II|I)\s*\.", text))
    if not matches:
        return None
    return ROMAN_TO_INT.get(matches[-1].group(1))


def _resolve_vol_page(page_num: int, page_to_acts: Dict[str, List[str]]) -> str:
    vols: set = set()
    for k in page_to_acts:
        m = re.match(r"(\d+)_", k)
        if m:
            vols.add(m.group(1))
    for v in sorted(vols):
        key = f"{v}_{page_num:04d}"
        if key in page_to_acts:
            return key
    if vols:
        return f"{sorted(vols)[0]}_{page_num:04d}"
    return str(page_num)


def parse_ref_n_tome_page(n_attr: str) -> Tuple[Optional[int], Optional[int]]:
    """Parse ref@n comme 'III-248' → (3, 248)."""
    n_attr = (n_attr or "").strip()
    m = re.match(r"(VII|VI|IV|V|III|II|I)[\-_](\d+)", n_attr)
    if not m:
        return None, None
    return ROMAN_TO_INT.get(m.group(1)), int(m.group(2))


def _serialize_item_with_refs(item_elem: ET._Element):
    """Linéarise un <item> en texte + positions des <ref>."""
    pieces: List[str] = []
    label_pieces: List[str] = []
    ref_positions: List[Tuple[Any, int]] = []

    def _space_append(parts: List[str], text: str) -> None:
        """Ajouter text en insérant un espace si nécessaire (mots collés)."""
        if not text:
            return
        if parts and parts[-1] and parts[-1][-1].isalnum() and text[0].isalnum():
            parts.append(" ")
        parts.append(text)

    def _walk(el: ET._Element, is_root: bool = False, in_ref: bool = False):
        # Sauter les <note> inline (notes savantes)
        if el.tag == f"{TEI}note":
            if el.tail:
                _space_append(pieces, el.tail)
                if not in_ref:
                    _space_append(label_pieces, el.tail)
            return

        # Sauter les <desc> (descriptions encyclopédiques, ex. Chartres)
        if el.tag == f"{TEI}desc":
            if el.tail:
                _space_append(pieces, el.tail)
                if not in_ref:
                    _space_append(label_pieces, el.tail)
            return

        if el.tag == f"{TEI}ref":
            pos = sum(len(p) for p in pieces)
            ref_positions.append((el, pos))
            if el.text:
                _space_append(pieces, el.text)
            for child in el:
                _walk(child, in_ref=True)
            if el.tail:
                tail = el.tail
                m = _BARE_REF_RE.match(tail)
                if m:
                    syn_pos = sum(len(p) for p in pieces)
                    ref_positions.append((_SyntheticRef(m.group(1)), syn_pos))
                _space_append(pieces, tail)
                _space_append(label_pieces, tail[len(m.group(0)) :] if m else tail)
            return

        if el.tag == f"{TEI}list":
            return

        if el.text:
            _space_append(pieces, el.text)
            if not in_ref:
                _space_append(label_pieces, el.text)

        for child in el:
            _walk(child, in_ref=in_ref)

        if not is_root and el.tail:
            _space_append(pieces, el.tail)
            if not in_ref:
                _space_append(label_pieces, el.tail)

    _walk(item_elem, is_root=True)
    return "".join(pieces), ref_positions, "".join(label_pieces)


# ---- Sous-entrées à point-virgule ----


def _extract_head_and_preposition(first_part: str) -> Tuple[str, str]:
    s = _norm_space(first_part).rstrip(",;:. ")
    if not s:
        return "", ""
    # Enlever les chiffres (pages)
    s = re.sub(r"\b\d{1,4}\b[.,]?\s*", "", s).strip().rstrip(",;:. ")
    prep = ""
    m = re.search(r"\b(de|d'|du|des|a|à|au|aux)\b", s, flags=re.I)
    if m:
        prep = m.group(1)
    return s, prep


def _determine_ref_subentry(full_text: str, char_pos: int) -> Tuple[str, bool]:
    left = full_text.rfind(";", 0, char_pos)
    right = full_text.find(";", char_pos)
    if left == -1:
        seg = full_text[: right if right != -1 else len(full_text)]
        is_first = True
    else:
        seg = full_text[left + 1 : right if right != -1 else len(full_text)]
        is_first = False
    seg = _norm_space(seg)
    seg = re.sub(r"[,;:\s.]+$", "", seg).strip()
    return seg, is_first


def _build_subentry_label(seg: str, head: str, prep: str, is_first: bool) -> str:
    if not seg:
        return head
    seg2 = seg.lstrip("\u2014\u2013- ").strip()
    if not seg2:
        return head
    if is_first:
        return head
    # Sous-entrée : head — segment
    return f"{head} — {seg2}"


def split_item_by_semicolons(
    full_text: str, ref_positions: List[Tuple]
) -> Dict[int, str]:
    """Assigner un label à chaque ref selon les sous-parties séparées par ;"""
    if ";" not in full_text or not ref_positions:
        return {}

    first_semi = full_text.index(";")
    first_part = full_text[:first_semi]
    head_name, preposition = _extract_head_and_preposition(first_part)
    if not head_name:
        return {}

    ref_labels: Dict[int, str] = {}
    for ref_idx, (_ref_elem, char_pos) in enumerate(ref_positions):
        clean_text, is_first = _determine_ref_subentry(full_text, char_pos)
        label = _build_subentry_label(clean_text, head_name, preposition, is_first)
        ref_labels[ref_idx] = label
    return ref_labels


# ---- Compound-item parser (items multi-tomes) ----


def _walk_item_tokens(item_elem: ET._Element) -> List[Tuple[str, Any]]:
    tokens: List[Tuple[str, Any]] = []

    def _add_text(txt: str):
        """Ajouter du texte en vérifiant les frontières avec le token précédent."""
        if not txt:
            return
        if tokens and tokens[-1][0] == "text":
            prev = str(tokens[-1][1])
            if prev and prev[-1].isalnum() and txt[0].isalnum():
                tokens.append(("text", " "))
        tokens.append(("text", txt))

    def _walk(el: ET._Element, is_root: bool = False):
        # Sauter les <note> inline
        if el.tag == f"{TEI}note":
            if el.tail:
                _add_text(el.tail)
            return
        # Sauter les <desc> (descriptions encyclopédiques, ex. Chartres)
        if el.tag == f"{TEI}desc":
            if el.tail:
                _add_text(el.tail)
            return
        if el.tag == f"{TEI}ref":
            tokens.append(("ref", el))
            if el.tail:
                _add_text(el.tail)
            return
        if el.tag == f"{TEI}hi":
            rend = (el.get("rend") or "").lower()
            # Sauter les <hi rend="sup"> courts (marqueurs ordinaux)
            if rend in ("sup", "superscript", "super"):
                txt = "".join(el.itertext()).strip()
                if len(txt) <= 2:
                    if el.tail:
                        _add_text(el.tail)
                    return
            txt = "".join(el.itertext()).strip()
            if txt:
                _add_text(txt)
            if el.tail:
                _add_text(el.tail)
            return
        if el.tag == f"{TEI}list":
            return
        if el.text:
            _add_text(el.text)
        for child in el:
            _walk(child)
        if not is_root and el.tail:
            _add_text(el.tail)

    _walk(item_elem, is_root=True)
    return tokens


def _extract_compound_head(item_elem: ET._Element) -> str:
    """Extraire le nom principal (souvent en <hi rend='sc'>)."""
    parts: List[str] = []
    for child in item_elem:
        if child.tag == f"{TEI}hi":
            rend = (child.get("rend") or "").lower()
            # Sauter les marqueurs d'exposant (1°, 2°, etc.)
            if rend in ("sup", "superscript", "super"):
                continue
            if rend == "sc":
                txt = "".join(child.itertext()).strip()
                if txt:
                    parts.append(txt)
                tail = (child.tail or "").strip()
                if tail == "-":
                    continue
                elif child.tail and child.tail.startswith("-"):
                    m = re.match(r"(-[A-Za-z\u00C0-\u024F\-]+)", child.tail)
                    if m:
                        parts.append(m.group(1).lstrip("-"))
                break
            else:
                txt = "".join(child.itertext()).strip()
                if txt:
                    parts.append(txt)
                break
        elif child.tag in (f"{TEI}pb", f"{TEI}note", f"{TEI}milestone", f"{TEI}lb"):
            continue
        else:
            break
    if not parts:
        hi = item_elem.find(f"{TEI}hi")
        if hi is not None:
            rend = (hi.get("rend") or "").lower()
            if rend not in ("sup", "superscript", "super"):
                return "".join(hi.itertext()).strip()
        return ""
    return "-".join(parts)


def _compound_ref_labels(item_elem: ET._Element) -> Dict[int, str]:
    head_name = _extract_compound_head(item_elem)
    # Sans nom principal (pas de <hi rend="sc">), le compound parser ne peut
    # pas construire de labels corrects → laisser le <rs> fournir le label
    if not head_name:
        return {}
    tokens = _walk_item_tokens(item_elem)

    parts: List[str] = []
    ref_map: Dict[str, ET._Element] = {}
    idx = 0
    for ttype, content in tokens:
        if ttype == "ref":
            marker = f"\x00REF{idx}\x00"
            parts.append(marker)
            ref_map[marker] = content
            idx += 1
        else:
            parts.append(str(content))
    combined = "".join(parts)

    if not ref_map:
        return {}

    sub_parts = re.split(r"\s*\u2014\s*", combined)
    result: Dict[int, str] = {}

    for si, part in enumerate(sub_parts):
        voir = re.search(r"\bVoir\b", part, re.IGNORECASE)
        if voir:
            part = part[: voir.start()]
        first_ref = _COMPOUND_REF_MARKER_RE.search(part)
        if not first_ref:
            continue

        text_before = part[: first_ref.start()]
        ref_section = part[first_ref.start() :]

        # Clean segment label + detect tome
        label_text = _COMPOUND_TRAILING_TOME_RE.sub("", text_before).strip()
        label_text = re.sub(r"[,;\s.:]+$", "", label_text).strip()

        if si == 0:
            label = label_text if label_text else head_name
        else:
            label = f"{head_name}, {label_text}" if label_text else head_name
        label = re.sub(r"\s{2,}", " ", label).strip()

        segments = _COMPOUND_REF_MARKER_RE.split(ref_section)
        for seg_i, seg in enumerate(segments):
            if seg_i % 2 == 1:
                ridx = int(seg)
                marker = f"\x00REF{ridx}\x00"
                if marker in ref_map:
                    result[id(ref_map[marker])] = label

    return result


# ============================================================
# xml:id helpers
# ============================================================


def ensure_item_xmlid(
    item: ET._Element,
    base_label: str,
    first_page: str,
    prefix: str,
    used_ids: set,
) -> str:
    """Assurer un @xml:id unique sur un <item> d'index."""
    existing = (item.get(XML_ID) or "").strip()
    if existing:
        used_ids.add(existing)
        return existing

    slug = slugify(base_label)
    pc_clean = (first_page or "NO_PAGE").lstrip("#")
    base = f"{prefix}_it_{pc_clean}__{slug}"
    cand = base
    i = 1
    while cand in used_ids:
        i += 1
        cand = f"{base}__{i:03d}"
    item.set(XML_ID, cand)
    used_ids.add(cand)
    return cand


def ensure_rs_xmlids(
    item: ET._Element,
    item_id: str,
    used_ids: set,
    rs_kind: str = "rs",
) -> List[Tuple[ET._Element, str]]:
    """
    Assigner un @xml:id à chaque <rs> dans un <item> d'index.
    Retourne la liste (rs_element, rs_xmlid).
    """
    rs_nodes = item.xpath(".//tei:rs", namespaces=NS)
    result: List[Tuple[ET._Element, str]] = []
    k = 0
    for rs in rs_nodes:
        k += 1
        existing = (rs.get(XML_ID) or "").strip()
        if existing:
            used_ids.add(existing)
            result.append((rs, existing))
            continue

        rs_id = f"{item_id}__rs{k:02d}"
        while rs_id in used_ids:
            k += 1
            rs_id = f"{item_id}__rs{k:02d}"
        rs.set(XML_ID, rs_id)
        used_ids.add(rs_id)

        result.append((rs, rs_id))
    return result


# ============================================================
# ÉTAPE 1+2 : Extraction + xml:id
# ============================================================


def find_index_containers(root: ET._Element) -> List[ET._Element]:
    """Trouver tous les containers d'index dans le XML."""
    containers: List[ET._Element] = []
    seen_ids: set = set()

    # div[@type='index'], div[@type='indexnominum'], div[@type='table']
    for dtype in ("index", "table", "indexnominum"):
        for d in root.findall(f".//{TEI}div[@type='{dtype}']"):
            containers.append(d)
            seen_ids.add(id(d))

    # list[@type='index'] pas déjà dans un container trouvé
    for lst in root.findall(f".//{TEI}list[@type='index']"):
        parent = lst
        already = False
        while parent is not None:
            if id(parent) in seen_ids:
                already = True
                break
            parent = parent.getparent()
        if not already:
            containers.append(lst)
            seen_ids.add(id(lst))

    # Fallback : group avec head contenant "INDEX"
    if not containers:
        for grp in root.iter(f"{TEI}group"):
            for head in grp.findall(f"{TEI}head"):
                head_text = "".join(head.itertext()).strip().upper()
                if "INDEX" in head_text:
                    for lst in grp.findall(f".//{TEI}list"):
                        if id(lst) not in seen_ids:
                            containers.append(lst)
                            seen_ids.add(id(lst))
                    if not containers:
                        containers.append(grp)
                        seen_ids.add(id(grp))
                    break
            if containers:
                break

    return containers


def _detect_rs_kind(idx_div: ET._Element) -> str:
    """Deviner le type d'index (person, place, rs) depuis les <head>."""
    heads = [
        "".join(h.itertext()).strip().lower() for h in idx_div.findall(f"{TEI}head")
    ]
    joined = " ".join(heads)
    has_place = any(
        kw in joined for kw in ("lieu", "topograph", "géograph", "geograph")
    )
    has_person = any(
        kw in joined for kw in ("person", "noms de person", "nom de person")
    )
    if has_place and has_person:
        return "rs"  # section mixte
    if has_place:
        return "place"
    if has_person:
        return "person"
    return "rs"


def _is_table_of_contents(idx_div: ET._Element) -> bool:
    """Détecter les sections 'Table des matières' / sommaires (pas des index)."""
    heads = [
        "".join(h.itertext()).strip().lower() for h in idx_div.findall(f"{TEI}head")
    ]
    joined = " ".join(heads)
    toc_keywords = (
        "table des matières",
        "table des matieres",
        "sommaire",
        "table of contents",
    )
    return any(kw in joined for kw in toc_keywords)


def _should_skip_section(idx_div: ET._Element, skip_topographic: bool) -> bool:
    # Toujours ignorer les tables des matières (ce ne sont pas des index)
    if _is_table_of_contents(idx_div):
        return True
    if not skip_topographic:
        return False
    heads = [
        "".join(h.itertext()).strip().lower() for h in idx_div.findall(f"{TEI}head")
    ]
    joined = " ".join(heads)
    return any(
        kw in joined for kw in ("topograph", "géograph", "geograph", "dictionnaire")
    )


def extract_and_prepare(
    xml_path: str,
    *,
    prefix: str = "",
    acts: Dict[str, str],
    page_to_acts: Dict[str, List[str]],
    default_tome: int = 1,
    pad: int = 3,
    update_corresp: bool = False,
    skip_topographic: bool = False,
    dedup: bool = False,
    join_multi_rs: bool = False,
    multi_rs_sep: str = " ; ",
) -> Tuple[List[dict], ET._ElementTree]:
    """
    Parse le XML, extrait les entrées d'index, crée les xml:id.
    Retourne (rows, tree_modifié).

    join_multi_rs : si True, les items avec plusieurs <rs> (variantes
                    orthographiques, ex. Chartres) ont leurs labels joints
                    par multi_rs_sep plutôt que de ne garder que rs[0].
    """
    prefix = prefix or Path(xml_path).stem

    parser = ET.XMLParser(recover=True, encoding="utf-8", huge_tree=True)
    tree = ET.parse(xml_path, parser=parser)
    root = tree.getroot()

    containers = find_index_containers(root)
    if not containers:
        print(f"{R}❌ Aucune section d'index trouvée dans {xml_path}{W}")
        return [], tree

    page_fmt = detect_page_format(page_to_acts)
    used_ids = set(root.xpath("//*[@xml:id]/@xml:id", namespaces=NS))

    # Reverse map : act_id → première page_code connue
    act_to_first_page: Dict[str, str] = {}
    for _pc, _aids in page_to_acts.items():
        for _aid in _aids:
            if _aid not in act_to_first_page:
                act_to_first_page[_aid] = _pc

    # Préfixes d'actes (ex: "NDRC-AB", "SGGO-PR") pour détecter target→acte
    act_prefixes: set = set()
    for a in acts:
        m_pfx = re.match(r"(.+?)_\d+[a-zA-Z]?$", a)
        if m_pfx:
            act_prefixes.add(m_pfx.group(1))

    print(f"{B}📑 Format pages : {page_fmt} | Containers : {len(containers)}{W}")

    rows: List[dict] = []

    for idx_div in containers:
        rs_kind = _detect_rs_kind(idx_div)

        if _should_skip_section(idx_div, skip_topographic):
            head_txt = (
                "".join(idx_div.findall(f"{TEI}head")[0].itertext()).strip()
                if idx_div.findall(f"{TEI}head")
                else "?"
            )
            reason = (
                "table des matières"
                if _is_table_of_contents(idx_div)
                else "topographique"
            )
            print(f"{Y}⏭️  Section {reason} ignorée : {head_txt[:60]}{W}")
            continue

        items = idx_div.findall(f".//{TEI}item")

        # Section header info
        head_texts = [
            "".join(h.itertext()).strip() for h in idx_div.findall(f"{TEI}head")
        ]
        section_name = head_texts[0] if head_texts else "(sans titre)"
        print(f"{B}   [{rs_kind}] {section_name[:60]} → {len(items)} items{W}")

        # Parent map pour items imbriqués
        parent_map: Dict[int, ET._Element] = {}
        for p_el in idx_div.iter():
            for c_el in p_el:
                parent_map[id(c_el)] = p_el

        # Vedette courante pour les sous-entrées plates commençant par "("
        # Ex: item <rs>Abluiis (Eustachia de)</rs> → vedette = "Abluiis"
        #     item <rs>(Gilo de)</rs>              → label = "Abluiis (Gilo de)"
        current_vedette = ""

        for item in items:
            # Préfixe parent (items imbriqués dans des listes)
            parent_prefix = ""
            list_parent = parent_map.get(id(item))
            if list_parent is not None and list_parent.tag == f"{TEI}list":
                item_grandparent = parent_map.get(id(list_parent))
                if (
                    item_grandparent is not None
                    and item_grandparent.tag == f"{TEI}item"
                ):
                    # Essayer le <rs> du parent, puis compound head, puis texte brut
                    gp_rs = item_grandparent.findall(f"{TEI}rs")
                    if gp_rs:
                        parent_prefix = _rs_text_clean(gp_rs[0])
                    if not parent_prefix:
                        parent_prefix = _extract_compound_head(item_grandparent)
                    if not parent_prefix:
                        parent_prefix = (item_grandparent.text or "").strip()
                    parent_prefix = parent_prefix.strip().rstrip(",;:. ")

            full_text, ref_positions, label_text = _serialize_item_with_refs(item)
            full_text_clean = _norm_space(full_text)
            label_text_clean = _norm_space(label_text)
            label_text_clean = re.sub(r"[,;:\s.]+$", "", label_text_clean).strip()
            label_text_clean = _clean_label_final(label_text_clean)

            # ── Extraction du label depuis <rs> (données normalisées) ──
            rs_in_item = item.findall(f"{TEI}rs")
            rs_label_raw = ""
            if rs_in_item:
                if len(rs_in_item) > 1:
                    # Plusieurs <rs> dans le même item = variantes orthographiques
                    # (ex. Chartres : <rs>Bellum-Villare</rs> ; <rs>Bellovillare</rs>)
                    # → toujours joindre avec " ; "
                    parts = [_rs_text_clean(r) for r in rs_in_item]
                    parts = [p for p in parts if p]
                    rs_label_raw = " ; ".join(parts)
                else:
                    rs_label_raw = _rs_text_clean(rs_in_item[0])
                    # Un seul <rs> avec variantes séparées par virgules
                    # (ex. Corbeil : <rs>Ballencurtis, Balencuria, Ballancourt (...)</rs>)
                    # → convertir les virgules en " ; " si c'est des variantes
                    rs_label_raw = _rs_variants_comma_to_semicolon(rs_label_raw)
                if rs_label_raw:
                    label_text_clean = rs_label_raw

            # ── Vedette tracking : détecter entrée principale vs sous-entrée ──
            # Heuristique multi-niveaux :
            #   a) label commence par "(" → sous-entrée
            #   b) <rs> ne commence PAS par <hi rend="sc"> avec un vrai nom → sous-entrée
            #      (cas Vaux: "uxor Guillelmi Bourdot" ou "prior Belli Prati")
            #   c) <hi rend="sc"> ne contient qu'un chiffre romain → sous-entrée
            is_sub_entry = False
            if label_text_clean.startswith("("):
                is_sub_entry = True
            elif rs_in_item:
                rs_el = rs_in_item[0]
                # Vérifier si le <rs> commence par <hi rend="sc"> avec un vrai nom
                rs_first_text = (rs_el.text or "").strip()
                first_meaningful_child = None
                for ch in rs_el:
                    if ch.tag in (f"{TEI}pb", f"{TEI}milestone", f"{TEI}lb"):
                        continue
                    first_meaningful_child = ch
                    break
                if rs_first_text and first_meaningful_child is not None:
                    # Du texte avant le premier enfant <hi> → sous-entrée
                    # SEULEMENT si ce texte commence par une minuscule
                    # (descripteur : "uxor Guillelmi", "prior de", etc.)
                    # Si le texte commence par une majuscule, c'est un nom propre
                    # suivi d'une variante en italique (ex: "Charpont, <hi>Seheripons</hi>")
                    # → ce n'est PAS une sous-entrée.
                    stripped_pre = rs_first_text.strip().rstrip(",;:. ")
                    if stripped_pre and stripped_pre[0].islower():
                        is_sub_entry = True
                elif first_meaningful_child is not None:
                    if (
                        first_meaningful_child.tag == f"{TEI}hi"
                        and first_meaningful_child.get("rend") == "sc"
                    ):
                        sc_text = "".join(first_meaningful_child.itertext()).strip()
                        # Juste un chiffre romain → sous-entrée (pas une vraie vedette)
                        if re.fullmatch(r"[ivxlcdm]+", sc_text, re.IGNORECASE):
                            is_sub_entry = True
                    elif (
                        first_meaningful_child.tag == f"{TEI}hi"
                        and first_meaningful_child.get("rend") in ("i", "italic")
                    ):
                        # <hi rend="i"> au début → peut être une vedette (Orléans)
                        pass  # not sub-entry

            if label_text_clean and not is_sub_entry:
                m_ved = re.match(
                    r"([A-Za-z\u00C0-\u024F][A-Za-z\u00C0-\u024F\-\s']*)",
                    label_text_clean,
                )
                if m_ved:
                    ved = m_ved.group(1).strip().rstrip(",;:. ")
                    if ved and len(ved) >= 2:
                        current_vedette = ved

            # Fallback si le label est toujours vide : texte brut de l'item
            if not label_text_clean:
                fallback_text = _norm_space("".join(item.itertext()))
                fallback_text = re.sub(
                    r"\b\d{1,4}\b[.,]?\s*", "", fallback_text
                ).strip()
                fallback_text = _clean_label_final(fallback_text)
                if fallback_text:
                    label_text_clean = fallback_text

            if not ref_positions:
                continue

            # Sous-entrées par point-virgule
            # Si le <rs> fournit déjà un label clean, ne pas laisser
            # split_item_by_semicolons l'écraser avec un fragment tronqué.
            # (Les ';' du full_text peuvent provenir du texte *autour* du <rs>,
            #  pas de l'intérieur — le <rs> est la source de vérité.)
            if rs_label_raw:
                ref_label_map = {}
            else:
                ref_label_map = split_item_by_semicolons(full_text_clean, ref_positions)

            # Compound parsing (items multi-tomes)
            compound_labels = _compound_ref_labels(item)
            if compound_labels:
                for ref_idx_c, (ref_elem_c, _) in enumerate(ref_positions):
                    new_lbl = compound_labels.get(id(ref_elem_c))
                    if new_lbl is not None:
                        ref_label_map[ref_idx_c] = new_lbl
                first_label = next(iter(compound_labels.values()), None)
                if first_label:
                    label_text_clean = first_label

            # ── Vedette prepending pour sous-entrées plates ──
            # Appliqué APRÈS le compound parsing pour avoir le dernier mot
            if is_sub_entry and current_vedette:
                # Garde : ne pas préfixer si le label contient déjà la vedette
                _ved_norm = current_vedette.lower().rstrip(",;:. ")
                _lbl_norm = label_text_clean.lower()
                _already = (
                    _lbl_norm.startswith(_ved_norm + " ")
                    or _lbl_norm.startswith(_ved_norm + ",")
                    or _lbl_norm == _ved_norm
                )
                if not _already:
                    if label_text_clean.startswith("("):
                        label_text_clean = f"{current_vedette} {label_text_clean}"
                    else:
                        # Sous-entrée sans "(": "uxor Guillelmi" → "Agnes, uxor Guillelmi"
                        label_text_clean = f"{current_vedette}, {label_text_clean}"
                for rk in list(ref_label_map.keys()):
                    rlbl = ref_label_map[rk]
                    _rlbl_norm = rlbl.lower()
                    _already_r = (
                        _rlbl_norm.startswith(_ved_norm + " ")
                        or _rlbl_norm.startswith(_ved_norm + ",")
                        or _rlbl_norm == _ved_norm
                    )
                    if not _already_r:
                        if rlbl.startswith("("):
                            ref_label_map[rk] = f"{current_vedette} {rlbl}"
                        else:
                            ref_label_map[rk] = f"{current_vedette}, {rlbl}"

            # Nettoyage des labels dans ref_label_map
            for rk in ref_label_map:
                ref_label_map[rk] = _clean_label_final(ref_label_map[rk])

            current_tome = default_tome
            first_ref_corresp = ""
            real_ref_counter = -1
            item_xmlid = (item.get(XML_ID) or "").strip()

            for ref_pos_idx, (ref_elem, char_pos) in enumerate(ref_positions):
                # Skip note refs
                if hasattr(ref_elem, "get") and ref_elem.get("type") == "note":
                    continue

                # Skip bold act-number refs (e.g. Saint-Magloire) when
                # the next ref carries the same @target with the actual
                # page number.  Keep standalone bold refs (e.g. "passim").
                if (
                    isinstance(ref_elem, ET._Element)
                    and ref_elem.find(f"{TEI}hi[@rend='b']") is not None
                    and ref_pos_idx + 1 < len(ref_positions)
                ):
                    _next_ref = ref_positions[ref_pos_idx + 1][0]
                    if (
                        isinstance(_next_ref, ET._Element)
                        and _next_ref.get("target", "") == ref_elem.get("target", "")
                        and _next_ref.find(f"{TEI}hi[@rend='b']") is None
                    ):
                        continue

                is_real_ref = (
                    isinstance(ref_elem, ET._Element)
                    and getattr(ref_elem, "tag", None) == f"{TEI}ref"
                )
                ref_index = ""
                if is_real_ref:
                    real_ref_counter += 1
                    ref_index = str(real_ref_counter)

                target = (
                    ref_elem.get("target", "") if hasattr(ref_elem, "get") else ""
                ).strip()
                corresp = (
                    (ref_elem.get("corresp", "") if hasattr(ref_elem, "get") else "")
                    .strip()
                    .lstrip("#")
                )
                ref_text = (getattr(ref_elem, "text", "") or "").strip()

                if not ref_text and not target and not corresp:
                    continue

                page_code = ""
                page_num = 0

                # Chiffres dans le texte du ref
                m_pg = re.search(r"(\d+)", ref_text)
                if m_pg:
                    page_num = int(m_pg.group(1))

                # Tome depuis le ref_text lui-même (ex: "II. 174" → tome=2)
                ref_tome = infer_tome_from_text(ref_text)
                if ref_tome is not None:
                    current_tome = ref_tome
                else:
                    # Fallback : tome depuis le texte précédent
                    text_before = full_text_clean[:char_pos]
                    tome = infer_tome_from_text(text_before)
                    if tome is not None:
                        current_tome = tome

                # ref@n override (ex: "III-248")
                n_attr = (
                    ref_elem.get("n", "") if hasattr(ref_elem, "get") else ""
                ).strip()
                n_tome, n_page = parse_ref_n_tome_page(n_attr)
                if n_tome is not None and n_page is not None:
                    current_tome = n_tome
                    page_num = n_page
                    page_code = make_page_code(n_tome, n_page, pad=pad)

                # corresp override
                if corresp:
                    if re.match(r"t\d+_p\d+", corresp):
                        page_code = corresp
                        mm = re.match(r"t(\d+)_p(\d+)", corresp)
                        if mm:
                            current_tome = int(mm.group(1))
                            page_num = int(mm.group(2))
                    else:
                        mm = re.match(r"t(\d+)_(\d+)", corresp)
                        if mm:
                            current_tome = int(mm.group(1))
                            page_num = int(mm.group(2))
                            page_code = make_page_code(current_tome, page_num, pad=pad)

                # target comme page ou comme acte
                if not page_code and not corresp and target:
                    tgt_clean = target.lstrip("#")
                    is_act_id = any(
                        tgt_clean.startswith(pfx + "_") for pfx in act_prefixes
                    )

                    if is_act_id and tgt_clean in act_to_first_page and not m_pg:
                        # Target pointe vers un acte connu ET le ref_text ne
                        # contient pas de chiffre arabe (ex: Roche "LXXXIV")
                        # → utiliser la page réelle de l'acte
                        page_code = act_to_first_page[tgt_clean]
                        _mm = re.match(r"t(\d+)_p(\d+)", page_code)
                        if _mm:
                            current_tome = int(_mm.group(1))
                            page_num = int(_mm.group(2))
                    elif re.fullmatch(r"\d+", tgt_clean):
                        # Juste un numéro (ex: Montmartre: target="118")
                        page_num = int(tgt_clean)
                    elif not is_act_id and tgt_clean not in (
                        "NON_TROUVE",
                        "ERREUR_API",
                    ):
                        m_tgt = re.search(r"(\d+)", tgt_clean)
                        if m_tgt:
                            page_num = int(m_tgt.group(1))

                if not page_code and page_num:
                    if page_fmt == "multi_tome":
                        page_code = make_page_code(current_tome, page_num, pad=pad)
                    elif page_fmt == "vol_page":
                        page_code = _resolve_vol_page(page_num, page_to_acts)
                    else:
                        page_code = make_page_code(current_tome, page_num, pad=pad)

                if not page_code:
                    continue

                # ref_corresp pour CSV + injection
                ref_corresp = page_code.replace("_p", "_")

                # Update XML : set/normalize corresp sur refs réels
                if is_real_ref:
                    if (not corresp) or update_corresp:
                        ref_elem.set("corresp", ref_corresp)

                if not first_ref_corresp:
                    first_ref_corresp = ref_corresp

                # ── Ensure item xml:id ──
                if not item_xmlid:
                    base_for_id = _extract_compound_head(item) or ""
                    # Si le head est trop court (ex: "o" d'un <hi rend="sup">),
                    # utiliser le label complet pour un slug discriminant
                    if len(base_for_id) <= 2:
                        base_for_id = label_text_clean or row_label
                    item_xmlid = ensure_item_xmlid(
                        item, base_for_id, first_ref_corresp, prefix, used_ids
                    )

                # ── Ensure rs xml:ids ──
                rs_list = ensure_rs_xmlids(item, item_xmlid, used_ids, rs_kind=rs_kind)
                # Premier rs_xmlid pour cette entrée
                rs_xmlid = rs_list[0][1] if rs_list else ""

                # Si pas de <rs> → créer un rs_xmlid synthétique
                if not rs_xmlid and item_xmlid:
                    syn_rs = f"{item_xmlid}__rs_syn"
                    if syn_rs in used_ids:
                        syn_rs = f"{item_xmlid}__rs_syn_{real_ref_counter:02d}"
                    used_ids.add(syn_rs)
                    rs_xmlid = syn_rs

                # Candidates (actes sur cette page)
                cand_ids: List[str] = []
                if page_code in page_to_acts:
                    cand_ids = page_to_acts[page_code]
                elif ref_corresp in page_to_acts:
                    cand_ids = page_to_acts[ref_corresp]

                candidates_str = " ".join(cand_ids)

                # Existing target
                existing_target = ""
                if target:
                    tgt_clean = target.lstrip("#")
                    if tgt_clean in acts:
                        existing_target = "#" + tgt_clean
                    # Ignorer NON_TROUVE et ERREUR_API
                    if tgt_clean in ("NON_TROUVE", "ERREUR_API"):
                        existing_target = ""

                existing_n = ""
                if existing_target:
                    em = re.search(r"(\d+)$", existing_target)
                    if em:
                        existing_n = em.group(1)

                pbN = page_code_to_pbN(page_code)
                row_label = ref_label_map.get(ref_pos_idx, label_text_clean)

                rows.append(
                    {
                        "REF": f"#{page_code}",
                        "page_code": page_code,
                        "page_pbN": str(pbN),
                        "item_label": row_label,
                        "candidates": candidates_str,
                        "existing_target": existing_target,
                        "existing_n": existing_n,
                        "matched_act": existing_target.lstrip("#")
                        if existing_target
                        else "",
                        "gemini_reason_match": "",
                        "citation_preuve": "",
                        "gemini_mot": "",
                        "occ_offset": "",
                        "cand_nearest": "",
                        "cand_delta": "",
                        "match_method": "EXISTING" if existing_target else "",
                        "ref_corresp": ref_corresp,
                        "item_xmlid": item_xmlid,
                        "rs_xmlid": rs_xmlid,
                        "ref_index": ref_index,
                        "ref_target": existing_target if existing_target else "",
                    }
                )

    # ── Dedup optionnel ──
    if dedup:
        seen_keys: set = set()
        deduped: List[dict] = []
        for r in rows:
            key = (r["item_label"], r["page_code"], r["existing_target"])
            if key not in seen_keys:
                seen_keys.add(key)
                deduped.append(r)
        removed = len(rows) - len(deduped)
        if removed:
            print(f"{Y}⚠️  {removed} doublons supprimés{W}")
        rows = deduped

    # ── Nettoyage final des labels ──
    cleaned_rows: List[dict] = []
    skipped_bad = 0

    for r in rows:
        lbl = r.get("item_label", "")
        lbl = _clean_label_final(lbl)
        lbl = _strip_page_numbers(lbl)
        lbl = _fix_label_normalisation(lbl)

        # Skip lignes type "II Littera..." (Corbeil : faux index/table)
        if _should_skip_row_by_label(lbl):
            skipped_bad += 1
            continue

        r["item_label"] = lbl
        cleaned_rows.append(r)

    rows = cleaned_rows

    if skipped_bad:
        print(
            f"{Y}🧹 {skipped_bad} lignes 'act-like' ignorées (ex: 'II Littera ...'){W}"
        )
    # ── Filtrer les entrées sans candidats (page hors transcription) ──
    before = len(rows)
    rows = [r for r in rows if (r.get("candidates") or "").strip()]
    filtered = before - len(rows)
    if filtered:
        print(
            f"{Y}🗑️  {filtered} entrées sans candidats supprimées "
            f"(pages hors transcription){W}"
        )

    # ref_target depuis matched_act
    for r in rows:
        ma = (r.get("matched_act") or "").strip()
        r["ref_target"] = ("#" + ma.lstrip("#")) if ma else ""

    print(f"{G}✅ {len(rows)} entrées extraites de {Path(xml_path).name}{W}\n")
    return rows, tree


# ============================================================
# ÉTAPE 3 : Merge CSV résolu + injection targets
# ============================================================


def _get_item_id(r: dict) -> str:
    """Retourner l'identifiant xml:id d'un item, quel que soit le nom de colonne."""
    return _norm_space(r.get("item_xmlid", "") or r.get("item_xml_id", "") or "")


def _norm_label_for_join(label: str) -> str:
    """Normalisation légère d'un label pour la jointure par clé 3.

    Gère les divergences mineures entre extract_python.py et resolve.py :
    strip accents, lowercase, collapse whitespace, strip ponctuation résiduelle.
    """
    s = unicodedata.normalize("NFD", (label or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def merge_matched_act(extracted: List[dict], csv_in_rows: List[dict]) -> int:
    """
    Copier matched_act + champs de preuve du CSV résolu vers les rows extraites.
    Priorité de jointure :
      1) (item_id, ref_index)        — extract_python.py produit ref_index
      2) (item_id, ref_corresp)      — les deux scripts produisent ref_corresp
      3) (item_label, page_code)     — jointure sur label exact + page
      4) (norm_label, page_code)     — jointure sur label normalisé + page
    """

    def _k1(r):
        return (_get_item_id(r), _norm_space(r.get("ref_index", "")))

    def _k2(r):
        return (_get_item_id(r), _norm_space(r.get("ref_corresp", "")))

    def _k3(r):
        return (
            _norm_space(r.get("item_label", "")),
            _norm_space(r.get("page_code", "")),
        )

    def _k4(r):
        return (
            _norm_label_for_join(r.get("item_label", "")),
            _norm_space(r.get("page_code", "")),
        )

    b1: Dict[Tuple, List[dict]] = defaultdict(list)
    b2: Dict[Tuple, List[dict]] = defaultdict(list)
    b3: Dict[Tuple, List[dict]] = defaultdict(list)
    b4: Dict[Tuple, List[dict]] = defaultdict(list)

    for r in csv_in_rows:
        iid = _get_item_id(r)
        if iid and r.get("ref_index"):
            b1[_k1(r)].append(r)
        if iid and r.get("ref_corresp"):
            b2[_k2(r)].append(r)
        if r.get("item_label") and r.get("page_code"):
            b3[_k3(r)].append(r)
            b4[_k4(r)].append(r)

    # Colonnes à copier depuis le CSV résolu (resolve.py + assess.py)
    MERGE_COLS = (
        "matched_act",
        "citation_preuve",
        "gemini_mot",
        "occ_offset",
        "cand_nearest",
        "cand_delta",
        "match_method",
        "gemini_reason_match",
        "confidence",
        "in_footnote",
        "original_matched_act",
        "global_suggestion",
        "global_suggestion_quality",
        "global_suggestion_mot",
        "global_suggestion_citation",
        "global_suggestion_explanation",
    )

    merged = 0
    for r in extracted:
        src = None
        iid = _get_item_id(r)

        if iid and r.get("ref_index") and b1.get(_k1(r)):
            src = b1[_k1(r)].pop(0)
        elif iid and r.get("ref_corresp") and b2.get(_k2(r)):
            src = b2[_k2(r)].pop(0)
        elif r.get("item_label") and r.get("page_code") and b3.get(_k3(r)):
            src = b3[_k3(r)].pop(0)
        elif r.get("item_label") and r.get("page_code") and b4.get(_k4(r)):
            src = b4[_k4(r)].pop(0)

        if not src:
            continue

        for col in MERGE_COLS:
            val = (src.get(col) or "").strip()
            if val and not (r.get(col) or "").strip():
                r[col] = val

        ma = (r.get("matched_act") or "").strip()
        r["ref_target"] = ("#" + ma.lstrip("#")) if ma else ""
        if ma:
            merged += 1

    return merged


def inject_targets(tree: ET._ElementTree, rows: List[dict]) -> int:
    """
    Injecter target='#matched_act' sur les <ref> dans le XML.
    Jointure principale : item_xmlid + ref_index (0-based parmi les non-note refs).
    Fallback : item_xmlid + ref_corresp.
    """
    root = tree.getroot()

    # Construire les mappings
    ref_by_index: Dict[Tuple[str, int], ET._Element] = {}
    refs_by_corresp: Dict[Tuple[str, str], List[ET._Element]] = defaultdict(list)

    for item in root.findall(f".//{TEI}item"):
        item_id = (item.get(XML_ID) or "").strip()
        if not item_id:
            continue
        refs = item.xpath(".//tei:ref[not(@type='note')]", namespaces=NS)
        for idx, ref in enumerate(refs):
            ref_by_index[(item_id, idx)] = ref
            cor = (ref.get("corresp") or "").strip().lstrip("#")
            if cor:
                refs_by_corresp[(item_id, cor)].append(ref)

    updated = 0
    for r in rows:
        ma = (r.get("matched_act") or "").strip()
        if not ma or ma in ("NON_TROUVE", "ERREUR_API"):
            continue
        item_id = _get_item_id(r)
        if not item_id:
            continue

        tgt_val = "#" + ma.lstrip("#")

        # Essai par ref_index
        ref_index_raw = (r.get("ref_index") or "").strip()
        if ref_index_raw:
            try:
                ref_idx = int(ref_index_raw)
            except ValueError:
                ref_idx = None
            if ref_idx is not None and (item_id, ref_idx) in ref_by_index:
                ref_by_index[(item_id, ref_idx)].set("target", tgt_val)
                updated += 1
                continue

        # Fallback par ref_corresp
        cor = (r.get("ref_corresp") or "").strip().lstrip("#")
        if cor and (item_id, cor) in refs_by_corresp:
            for ref in refs_by_corresp[(item_id, cor)]:
                if not (ref.get("target") or "").strip() or ref.get(
                    "target", ""
                ).lstrip("#") in ("NON_TROUVE", "ERREUR_API"):
                    ref.set("target", tgt_val)
                    updated += 1

    return updated


# ============================================================
# CLI
# ============================================================


def build_cli() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pipeline index TEI : Extract → xml:id → Inject targets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--xml", nargs="+", required=True, help="Fichier(s) XML TEI à traiter"
    )
    ap.add_argument(
        "--xml-extra",
        nargs="*",
        default=[],
        help="XML supplémentaires pour le mapping page→actes",
    )
    ap.add_argument(
        "--csv-in", default="", help="CSV résolu (matched_act) pour réinjection"
    )
    ap.add_argument(
        "--csv-out-suffix",
        default="_INDEX_EXTRACTED.csv",
        help="Suffixe du CSV de sortie (default: _INDEX_EXTRACTED.csv)",
    )
    ap.add_argument(
        "--xml-out-suffix",
        default="_INDEX_PREP.xml",
        help="Suffixe du XML de sortie (default: _INDEX_PREP.xml)",
    )
    ap.add_argument("--output-dir", default=".", help="Répertoire de sortie")
    ap.add_argument(
        "--default-tome", type=int, default=1, help="Tome par défaut si non détectable"
    )
    ap.add_argument("--pad", type=int, default=3, help="Padding des numéros de page")
    ap.add_argument(
        "--update-corresp", action="store_true", help="Écraser @corresp existants"
    )
    ap.add_argument(
        "--inject-targets",
        action="store_true",
        help="Injecter @target depuis matched_act dans le XML",
    )
    ap.add_argument(
        "--skip-topographic",
        action="store_true",
        help="Ignorer les sections topographiques/géographiques",
    )
    ap.add_argument(
        "--dedup",
        action="store_true",
        help="Supprimer les doublons (item_label+page+target)",
    )
    ap.add_argument(
        "--no-xml-out", action="store_true", help="Ne pas écrire de XML de sortie"
    )
    return ap


def main():
    args = build_cli().parse_args()

    print(f"\n{B}{'=' * 72}{W}")
    print(f"{B}📋 index_extract_id_inject.py — Pipeline Index TEI{W}")
    print(f"{B}{'=' * 72}{W}\n")

    os.makedirs(args.output_dir, exist_ok=True)

    # Tous les XML (principaux + extra) pour le mapping page→actes
    all_xmls = list(args.xml) + list(args.xml_extra or [])
    for xp in all_xmls:
        if not os.path.exists(xp):
            print(f"{R}❌ Fichier introuvable : {xp}{W}")
            sys.exit(1)

    # Charger actes + pages
    print(f"{B}📖 Chargement des actes / pages...{W}")
    acts, page_to_acts = load_acts_pages(all_xmls, pad=args.pad)

    # CSV résolu (optionnel)
    csv_in_rows: List[dict] = []
    if args.csv_in:
        if not os.path.exists(args.csv_in):
            print(f"{R}❌ CSV introuvable : {args.csv_in}{W}")
            sys.exit(1)
        csv_in_rows = read_csv_rows(args.csv_in)
        print(
            f"{B}📂 CSV résolu chargé : {args.csv_in} ({len(csv_in_rows)} lignes){W}\n"
        )

    # Traiter chaque XML principal
    for xml_path in args.xml:
        stem = Path(xml_path).stem
        print(f"{B}{'─' * 72}{W}")
        print(f"{B}📄 Traitement : {xml_path}{W}")
        print(f"{B}{'─' * 72}{W}\n")

        # Charger le profil spécifique au cartulaire (surcharge les args CLI)
        profile = _get_profile(stem)
        if profile:
            print(f"{B}🗂️  Profil : {profile}{W}")

        rows, tree = extract_and_prepare(
            xml_path,
            prefix=stem,
            acts=acts,
            page_to_acts=page_to_acts,
            default_tome=args.default_tome,
            pad=args.pad,
            update_corresp=args.update_corresp,
            skip_topographic=profile.get("skip_topographic", args.skip_topographic),
            dedup=args.dedup,
            join_multi_rs=profile.get("join_multi_rs", False),
            multi_rs_sep=profile.get("multi_rs_sep", " ; "),
        )

        if not rows:
            print(f"{Y}⚠️  Aucune entrée extraite pour {xml_path}{W}\n")
            continue

        # Merge CSV résolu si fourni
        if csv_in_rows:
            n_merged = merge_matched_act(rows, csv_in_rows)
            print(f"{G}🔗 {n_merged} matched_act fusionnés depuis le CSV résolu{W}")

        # Écrire CSV
        csv_out = os.path.join(args.output_dir, f"{stem}{args.csv_out_suffix}")
        write_csv_rows(csv_out, rows)

        # Écrire XML (avec xml:id + éventuellement targets injectés)
        if not args.no_xml_out:
            if args.inject_targets:
                n_injected = inject_targets(tree, rows)
                print(f"{G}💉 {n_injected} @target injectés dans le XML{W}")

            xml_out = os.path.join(args.output_dir, f"{stem}{args.xml_out_suffix}")
            tree.write(
                xml_out, encoding="utf-8", xml_declaration=True, pretty_print=False
            )
            print(f"{G}💾 XML écrit : {xml_out}{W}")

        # Stats
        n_with_target = sum(1 for r in rows if r.get("ref_target"))
        n_with_candidates = sum(1 for r in rows if r.get("candidates", "").strip())
        n_with_rs_id = sum(1 for r in rows if r.get("rs_xmlid"))
        print(f"\n{B}📊 Résumé {stem} :{W}")
        print(f"   Entrées totales     : {len(rows)}")
        print(f"   Avec candidats      : {n_with_candidates}")
        print(f"   Avec target résolu  : {n_with_target}")
        print(f"   Avec rs xml:id      : {n_with_rs_id}")
        print()

    print(f"{G}{'=' * 72}{W}")
    print(f"{G}✅ Terminé.{W}")
    print(f"{G}{'=' * 72}{W}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{Y}🛑 Interrompu.{W}")
    except Exception as e:
        print(f"\n{R}💀 Erreur : {e}{W}")
        import traceback

        traceback.print_exc()
