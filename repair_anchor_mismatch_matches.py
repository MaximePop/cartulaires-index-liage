#!/usr/bin/env python
"""Repair rows where proof text matched a secondary word instead of the label head.

Unlike apply_anchor_mismatch_fixes.py, this script does not simply clear rows.
It uses available TEI XML acts to:

1. repair citation_preuve/gemini_mot when the current matched_act contains the
   label anchor;
2. otherwise search candidate acts, then all XML acts, for a better act.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from assess import (
    _evidence_anchor_status,
    _label_anchor_forms,
    _strip_accents_fold,
    _token_similarity,
    load_acts,
)


def _txt(value) -> str:
    return str(value or "").strip()


def _build_snippet(text: str, pos: int, window: int = 220) -> str:
    a = max(0, pos - window)
    b = min(len(text), pos + window)
    return " ".join(text[a:b].split()).strip()


def _word_hits(folded_text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\b[a-z0-9]+\b", folded_text)]


def _local_token_similarity(anchor_token: str, text_token: str) -> float:
    if anchor_token == text_token:
        return 1.0
    if len(anchor_token) >= 3 and text_token.startswith(anchor_token):
        return 0.82
    return _token_similarity(anchor_token, text_token)


def _find_anchor_hit(item_label: str, act_text: str) -> dict | None:
    anchors = _label_anchor_forms(item_label)
    if not anchors or not act_text:
        return None

    folded = _strip_accents_fold(act_text)
    word_hits = _word_hits(folded)
    best: dict | None = None

    def consider(score: int, start: int, end: int, anchor: str, matched: str) -> None:
        nonlocal best
        raw_mot = " ".join(act_text[start:end].split()).strip() or matched
        hit = {
            "score": score,
            "start": start,
            "end": end,
            "anchor": anchor,
            "mot": raw_mot,
            "citation": _build_snippet(act_text, start),
        }
        if best is None or hit["score"] > best["score"] or (
            hit["score"] == best["score"] and hit["start"] < best["start"]
        ):
            best = hit

    for anchor in anchors:
        af = _strip_accents_fold(anchor)
        if not af:
            continue

        # Exact phrase/token match first. Use word boundaries for single-token
        # anchors so "odo" does not match inside "modo".
        if " " in af:
            exact_pattern = re.escape(af)
        else:
            exact_pattern = r"\b" + re.escape(af) + r"\b"
        for m in re.finditer(exact_pattern, folded):
            consider(1000 + len(af), m.start(), m.end(), anchor, af)

        toks = [t for t in af.split() if len(t) >= 3]
        if not toks:
            continue

        # Approximate token match for Latin/French spelling variants.
        per_token: list[tuple[str, int, int, float]] = []
        for tok in toks:
            candidates = [
                (w, s, e, _local_token_similarity(tok, w))
                for w, s, e in word_hits
                if _local_token_similarity(tok, w) >= 0.55
            ]
            if candidates:
                candidates.sort(key=lambda x: (-x[3], x[1]))
                per_token.append(candidates[0])

        if len(toks) >= 2 and len(per_token) >= len(toks):
            starts = [h[1] for h in per_token]
            ends = [h[2] for h in per_token]
            span_start = min(starts)
            span_end = max(ends)
            if span_end - span_start <= 180:
                sim_score = int(sum(h[3] for h in per_token) * 100)
                consider(700 + sim_score + len(toks) * 25, span_start, span_end, anchor, af)
        elif len(toks) == 1 and per_token:
            w, s, e, sim = per_token[0]
            # Single-token names are useful, but less reliable than phrase anchors.
            consider(350 + int(sim * 100) + len(toks[0]), s, e, anchor, w)

    return best


def _candidate_ids(row: pd.Series) -> list[str]:
    out: list[str] = []
    for value in str(row.get("candidates") or "").split():
        value = value.strip()
        if value and value not in out:
            out.append(value)
    return out


def _search_best_act(item_label: str, acts: dict[str, dict], act_ids: list[str]) -> tuple[str, dict] | tuple[str, None]:
    best_act = ""
    best_hit = None
    for act_id in act_ids:
        act = acts.get(act_id)
        if not act:
            continue
        hit = _find_anchor_hit(item_label, str(act.get("text") or ""))
        if not hit:
            continue
        # Prefer the earliest supplied candidate on ties.
        if best_hit is None or hit["score"] > best_hit["score"]:
            best_act = act_id
            best_hit = hit
    return best_act, best_hit


def repair_csv(
    csv_path: Path,
    xml_path: Path,
    dry_run: bool = False,
    backup: bool = True,
    allow_candidates: bool = False,
    allow_global: bool = False,
) -> list[dict]:
    acts = load_acts(str(xml_path))
    if not acts:
        raise RuntimeError(f"No acts loaded from {xml_path}")

    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", dtype=str, engine="python").fillna("")
    for col in ("citation_preuve", "gemini_mot", "confidence", "match_method", "gemini_reason_match", "original_matched_act"):
        if col not in df.columns:
            df[col] = ""

    report: list[dict] = []
    changed = 0

    for idx, row in df.iterrows():
        matched_act = _txt(row.get("matched_act"))
        if not matched_act or matched_act in {"NONE", "FALSE_MULTIREF", "DEDUP_COLLISION"}:
            continue

        item_label = _txt(row.get("item_label"))
        ok, reason = _evidence_anchor_status(
            item_label, row.get("gemini_mot", ""), row.get("citation_preuve", "")
        )
        if ok:
            continue

        chosen_act = ""
        hit = None
        action = "unresolved"

        # 1. Current act: most conservative. Often the act is right and only
        # the proof snippet is wrong.
        if matched_act in acts:
            hit = _find_anchor_hit(item_label, str(acts[matched_act].get("text") or ""))
            if hit:
                chosen_act = matched_act
                action = "repair_current_act_proof"

        # 2. Candidate acts from CSV.
        if not hit and allow_candidates:
            candidates = [c for c in _candidate_ids(row) if c != matched_act]
            chosen_act, hit = _search_best_act(item_label, acts, candidates)
            if hit:
                action = "reassign_candidate_act"

        # 3. Optional full XML search as fallback. This is useful for audit, but
        # too risky to apply by default because common anchors (Adam, Clemens...)
        # can occur in many acts.
        if not hit and allow_global:
            all_ids = sorted(acts.keys())
            chosen_act, hit = _search_best_act(item_label, acts, all_ids)
            if hit:
                action = "reassign_global_anchor_search"

        report_row = {
            "csv_file": csv_path.name,
            "row_index_0based": idx,
            "row_number_excel": idx + 2,
            "item_label": item_label,
            "old_matched_act": matched_act,
            "new_matched_act": chosen_act,
            "action": action,
            "old_gemini_mot": _txt(row.get("gemini_mot")),
            "new_gemini_mot": hit["mot"] if hit else "",
            "anchor": hit["anchor"] if hit else "",
            "score": hit["score"] if hit else "",
            "anchor_guard_reason": reason,
            "new_citation_preuve": hit["citation"] if hit else "",
        }
        report.append(report_row)

        if not hit:
            continue

        if not dry_run:
            if not _txt(df.at[idx, "original_matched_act"]):
                df.at[idx, "original_matched_act"] = matched_act
            df.at[idx, "matched_act"] = chosen_act
            df.at[idx, "citation_preuve"] = hit["citation"]
            df.at[idx, "gemini_mot"] = hit["mot"]
            df.at[idx, "confidence"] = (
                "ANCHOR_REPAIRED" if chosen_act == matched_act else "ANCHOR_REASSIGNED"
            )
            old_method = _txt(df.at[idx, "match_method"])
            tag = "ANCHOR_PROOF_REPAIR" if chosen_act == matched_act else "ANCHOR_ACT_REASSIGN"
            df.at[idx, "match_method"] = (old_method + "+" + tag).strip("+")
            df.at[idx, "gemini_reason_match"] = (
                f"{tag}: {action}; anchor '{hit['anchor']}' found in {chosen_act}; "
                f"previous proof failed anchor guard ({reason})."
            )
            changed += 1

    if changed and not dry_run:
        if backup:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            shutil.copy2(csv_path, f"{csv_path}.bak_anchor_repair_{stamp}")
        df.to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")

    return report


def write_report(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "csv_file",
        "row_index_0based",
        "row_number_excel",
        "item_label",
        "old_matched_act",
        "new_matched_act",
        "action",
        "old_gemini_mot",
        "new_gemini_mot",
        "anchor",
        "score",
        "anchor_guard_reason",
        "new_citation_preuve",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair anchor mismatch rows using XML acts.")
    parser.add_argument("--pair", action="append", nargs=2, metavar=("CSV", "XML"), help="CSV/XML pair. Can be repeated.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument(
        "--allow-candidates",
        action="store_true",
        help="Also search explicit candidate acts. Default repairs current-act proof only.",
    )
    parser.add_argument(
        "--allow-global",
        action="store_true",
        help="Also search all XML acts. Default is safer: current act + CSV candidates only.",
    )
    parser.add_argument("--report", default="anchor_mismatch_repair_report.csv")
    args = parser.parse_args()

    pairs = args.pair or [
        ("HDPAR-index_INDEX_RESOLVED_v8.csv", "HDPAR-index.xml"),
        ("SMAG-01_INDEX_RESOLVED_v8.csv", "SMAG-01.xml"),
        ("SMPO-AB_INDEX_RESOLVED_v8.csv", "SMPO-AB.xml"),
    ]

    all_rows: list[dict] = []
    for csv_name, xml_name in pairs:
        rows = repair_csv(
            Path(csv_name),
            Path(xml_name),
            dry_run=args.dry_run,
            backup=not args.no_backup,
            allow_candidates=args.allow_candidates,
            allow_global=args.allow_global,
        )
        all_rows.extend(rows)
        fixed = sum(1 for r in rows if r["action"] != "unresolved")
        unresolved = sum(1 for r in rows if r["action"] == "unresolved")
        print(f"{csv_name}: scanned={len(rows)} repaired/reassigned={fixed} unresolved={unresolved}")

    write_report(Path(args.report), all_rows)
    print(f"report={Path(args.report).resolve()}")


if __name__ == "__main__":
    main()
