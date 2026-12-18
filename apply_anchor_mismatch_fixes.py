#!/usr/bin/env python
"""Apply anchor-mismatch fixes to resolved index CSVs.

Rows are fixed when the existing proof appears to match only secondary words
from the label rather than the label's head/anchor. The detection logic lives
in assess.py so this script stays aligned with future assessment runs.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from assess import _evidence_anchor_status, _label_anchor_forms, _strip_accents_fold


DEFAULT_CONFIDENCES = {
    "HIGH",
    "MEDIUM",
    "LOW",
    "RESOLVED_QA",
    "RESOLVED_GLOBAL",
    "RESOLVED_MULTI_OCC",
    "MULTI_OCC_SAME_CITE",
}


SAFE_WEAK_TOKENS = {
    "abbas",
    "abbe",
    "abbesse",
    "abbat",
    "abbatis",
    "abbaye",
    "armiger",
    "canonicus",
    "chanoine",
    "chapelle",
    "clerc",
    "clericus",
    "cure",
    "curé",
    "decanus",
    "doyen",
    "ecclesia",
    "eglise",
    "église",
    "episcopus",
    "eveque",
    "évêque",
    "femina",
    "filia",
    "filius",
    "fille",
    "fils",
    "frater",
    "frere",
    "frère",
    "mari",
    "miles",
    "moine",
    "monachus",
    "note",
    "officilalis",
    "officialis",
    "pape",
    "precentor",
    "prior",
    "prieur",
    "reliques",
    "soror",
    "soeur",
    "sœur",
    "uxor",
    "veuve",
    "virgo",
    "voyer",
}

SAFE_WEAK_SUFFIXES = ("ensis", "iensis")


def _txt(value) -> str:
    return str(value or "").strip()


def _append_tag(value: str, tag: str) -> str:
    value = _txt(value)
    parts = [p for p in value.split("+") if p]
    if tag not in parts:
        parts.append(tag)
    return "+".join(parts)


def _secondary_tokens(reason: str) -> list[str]:
    reason = _txt(reason)
    if not reason.startswith("secondary_only="):
        return []
    token_part = reason.split(";", 1)[0].replace("secondary_only=", "")
    return [t.strip() for t in token_part.split(",") if t.strip()]


def _is_safe_weak_token(token: str) -> bool:
    token = _strip_accents_fold(token)
    if token in SAFE_WEAK_TOKENS:
        return True
    return len(token) >= 7 and token.endswith(SAFE_WEAK_SUFFIXES)


def _safe_to_apply(row: pd.Series, reason: str) -> bool:
    """Conservative subset of anchor mismatches to clear automatically."""
    tokens = _secondary_tokens(reason)
    if not tokens:
        return False
    if not all(_is_safe_weak_token(t) for t in tokens):
        return False

    # Avoid clearing labels where the evidence token is an explicit lexical
    # variant rather than a weak role/title token.
    label_fold = _strip_accents_fold(row.get("item_label", ""))
    evidence_fold = _strip_accents_fold(
        f"{row.get('gemini_mot', '')} {row.get('citation_preuve', '')}"
    )
    for token in tokens:
        tf = _strip_accents_fold(token)
        if not _is_safe_weak_token(tf):
            return False
        if tf in label_fold and tf in evidence_fold and tf not in SAFE_WEAK_TOKENS:
            # e.g. a real listed variant ending in -ensis should stay manual.
            return False
    return True


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in (
        "matched_act",
        "citation_preuve",
        "gemini_mot",
        "confidence",
        "match_method",
        "gemini_reason_match",
        "original_matched_act",
    ):
        if col not in df.columns:
            df[col] = ""
    blank_orig = df["original_matched_act"].astype(str).str.strip().eq("")
    has_act = df["matched_act"].astype(str).str.strip().ne("")
    df.loc[blank_orig & has_act, "original_matched_act"] = df.loc[
        blank_orig & has_act, "matched_act"
    ]
    return df


def find_anchor_mismatches(
    df: pd.DataFrame,
    allowed_confidences: set[str],
    mode: str,
) -> list[dict]:
    rows: list[dict] = []
    for idx, row in df.iterrows():
        matched_act = _txt(row.get("matched_act"))
        if not matched_act or matched_act in {"NONE", "FALSE_MULTIREF", "DEDUP_COLLISION"}:
            continue
        confidence = _txt(row.get("confidence")).upper()
        if allowed_confidences and confidence not in allowed_confidences:
            continue
        item_label = _txt(row.get("item_label"))
        mot = _txt(row.get("gemini_mot"))
        citation = _txt(row.get("citation_preuve"))
        ok, reason = _evidence_anchor_status(item_label, mot, citation)
        if ok:
            continue
        if mode == "safe" and not _safe_to_apply(row, reason):
            continue
        rows.append(
            {
                "row_index_0based": idx,
                "row_number_excel": idx + 2,
                "item_label": item_label,
                "matched_act": matched_act,
                "confidence": confidence,
                "match_method": _txt(row.get("match_method")),
                "anchors_expected": ", ".join(_label_anchor_forms(item_label)[:10]),
                "gemini_mot": mot,
                "anchor_guard_reason": reason,
                "citation_preuve": citation,
                "gemini_reason_match": _txt(row.get("gemini_reason_match")),
            }
        )
    return rows


def apply_to_csv(
    csv_path: Path,
    allowed_confidences: set[str],
    mode: str,
    dry_run: bool = False,
    backup: bool = True,
) -> list[dict]:
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", dtype=str, engine="python").fillna("")
    if "item_label" not in df.columns or "matched_act" not in df.columns:
        return []
    df = _ensure_columns(df)
    mismatches = find_anchor_mismatches(df, allowed_confidences, mode=mode)
    if not mismatches or dry_run:
        return mismatches

    if backup:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.copy2(csv_path, f"{csv_path}.bak_anchor_{stamp}")

    for mismatch in mismatches:
        idx = mismatch["row_index_0based"]
        old_act = _txt(df.at[idx, "matched_act"])
        if not _txt(df.at[idx, "original_matched_act"]):
            df.at[idx, "original_matched_act"] = old_act
        df.at[idx, "matched_act"] = ""
        df.at[idx, "citation_preuve"] = ""
        df.at[idx, "gemini_mot"] = ""
        df.at[idx, "confidence"] = "ANCHOR_MISMATCH"
        df.at[idx, "match_method"] = _append_tag(df.at[idx, "match_method"], "ANCHOR_GUARD")
        df.at[idx, "gemini_reason_match"] = (
            f"ANCHOR_GUARD: cleared {old_act}; proof matched secondary label word(s) only "
            f"({mismatch['anchor_guard_reason']})."
        )

    df.to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")
    return mismatches


def write_report(report_path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "csv_file",
        "row_index_0based",
        "row_number_excel",
        "item_label",
        "matched_act",
        "confidence",
        "match_method",
        "anchors_expected",
        "gemini_mot",
        "anchor_guard_reason",
        "citation_preuve",
        "gemini_reason_match",
    ]
    with report_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clear anchor-mismatch rows from INDEX_RESOLVED_v8 CSVs.")
    parser.add_argument("csvs", nargs="*", help="CSV paths. Defaults to *INDEX_RESOLVED_v8.csv")
    parser.add_argument("--dry-run", action="store_true", help="Report changes without writing CSVs")
    parser.add_argument("--no-backup", action="store_true", help="Do not create .bak_anchor_* backups")
    parser.add_argument(
        "--mode",
        choices=["safe", "all"],
        default="safe",
        help="safe clears only weak-token mismatches; all clears every anchor mismatch.",
    )
    parser.add_argument(
        "--confidence",
        default=",".join(sorted(DEFAULT_CONFIDENCES)),
        help="Comma-separated confidence values to fix. Empty string means all.",
    )
    parser.add_argument(
        "--report",
        default="anchor_mismatch_applied.csv",
        help="Report CSV path for rows found/applied.",
    )
    args = parser.parse_args()

    if args.confidence.strip():
        allowed_conf = {c.strip().upper() for c in args.confidence.split(",") if c.strip()}
    else:
        allowed_conf = set()

    paths = [Path(p) for p in args.csvs] if args.csvs else sorted(Path(".").glob("*INDEX_RESOLVED_v8.csv"))
    all_rows: list[dict] = []
    for path in paths:
        rows = apply_to_csv(
            path,
            allowed_confidences=allowed_conf,
            mode=args.mode,
            dry_run=args.dry_run,
            backup=not args.no_backup,
        )
        for row in rows:
            row["csv_file"] = path.name
        all_rows.extend(rows)
        print(f"{path.name}: {len(rows)} anchor mismatch row(s)")

    report_path = Path(args.report)
    write_report(report_path, all_rows)
    action = "dry-run" if args.dry_run else "applied"
    print(f"{action}: {len(all_rows)} row(s); report={report_path.resolve()}")


if __name__ == "__main__":
    main()
