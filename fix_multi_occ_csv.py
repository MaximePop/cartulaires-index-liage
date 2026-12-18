#!/usr/bin/env python
"""Deterministic repair for multi-occurrence bugs in *_INDEX_RESOLVED_v8.csv.

The script uses the TEI XML text as ground truth. It only changes a CSV when
the act text provides enough evidence to decide:

* duplicate proof citations are redistributed across distinct occurrences;
* excess refs are freed when fewer textual occurrences exist than CSV rows;
* DUPE_RESOLVE rows are restored when the original act has free occurrence slots.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from datetime import datetime

import pandas as pd

from assess import (
    _citation_is_exploitable,
    _norm_label_for_dedup,
    _strip_accents_fold,
    collect_all_distinct_evidence,
    load_acts,
    strip_editorial_metadata,
)


ACT_ID_RE = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9_.-]*_\d+[A-Za-z0-9_.-]*\b")
MIN_CIT_LEN = 15
TEI_NS = "http://www.tei-c.org/ns/1.0"
XML_NS = "http://www.w3.org/XML/1998/namespace"


def _load_acts_robust(xml_path: str) -> dict[str, dict]:
    """Load acts, falling back to a parser variant that works for SMPO-AB.xml."""
    try:
        acts = load_acts(xml_path)
        if acts:
            return acts
    except Exception as exc:
        print(f"load_acts fallback for {xml_path}: {exc}")

    from lxml import etree as ET

    parser = ET.XMLParser(recover=True, huge_tree=True, remove_blank_text=False)
    root = ET.parse(xml_path, parser).getroot()
    if root is None:
        return {}

    ns = {"tei": TEI_NS}
    acts: dict[str, dict] = {}
    for art in root.xpath('.//tei:text[@subtype="article"]', namespaces=ns):
        full_id = art.get(f"{{{XML_NS}}}id") or art.get("id")
        if not full_id:
            continue
        text = " ".join("".join(art.itertext()).split())
        body_elems = art.xpath(".//tei:body", namespaces=ns)
        body_text = (
            " ".join("".join(body_elems[0].itertext()).split()) if body_elems else ""
        )
        front_text = " ".join(
            " ".join("".join(arg.itertext()).split())
            for arg in art.xpath(".//tei:front//tei:argument", namespaces=ns)
        ).strip()
        combined = strip_editorial_metadata(text or body_text)
        if combined:
            acts[full_id] = {
                "full_id": full_id,
                "text": combined,
                "text_body": body_text,
                "text_front": front_text,
            }
    print(f"fallback loaded {len(acts)} acts from {xml_path}")
    return acts


def _txt(value) -> str:
    return str(value or "").strip()


def _append_tag(value: str, tag: str) -> str:
    value = _txt(value)
    tags = [p for p in value.split("+") if p]
    if tag not in tags:
        tags.append(tag)
    return "+".join(tags)


def _norm_cit(value: str) -> str:
    value = re.sub(r"\s+", " ", _strip_accents_fold(_txt(value))).strip()
    return value[:160]


def _infer_original_act(row: pd.Series, acts: dict[str, dict]) -> str:
    original = _txt(row.get("original_matched_act"))
    if original in acts:
        return original

    reason = _txt(row.get("gemini_reason_match"))
    for act_id in ACT_ID_RE.findall(reason):
        if act_id in acts:
            return act_id

    candidates = _txt(row.get("candidates"))
    candidate_ids = [act_id for act_id in ACT_ID_RE.findall(candidates) if act_id in acts]
    if len(candidate_ids) == 1:
        return candidate_ids[0]
    return ""


def _confidence_rank(value: str) -> int:
    return {
        "HIGH": 5,
        "RESOLVED_QA": 5,
        "RESOLVED_GLOBAL": 5,
        "MEDIUM": 4,
        "LOW": 3,
        "SAME_CITE_MULTI_OCC": 2,
        "DUPE_RESOLVE_MULTI_OCC": 2,
        "UNRESOLVED": 1,
    }.get(_txt(value).upper(), 0)


def _row_score(df: pd.DataFrame, idx: int) -> tuple[int, int, int]:
    cit = _txt(df.at[idx, "citation_preuve"])
    return (
        1 if _citation_is_exploitable(cit) else 0,
        _confidence_rank(df.at[idx, "confidence"]),
        len(cit),
    )


def _needs_distribution(df: pd.DataFrame, idxs: list[int]) -> bool:
    citation_keys: dict[str, int] = {}
    for idx in idxs:
        cit = _txt(df.at[idx, "citation_preuve"])
        conf = _txt(df.at[idx, "confidence"]).upper()
        method = _txt(df.at[idx, "match_method"]).upper()
        if not cit:
            return True
        if "MULTI_OCC" in conf or "MULTI_OCC" in method:
            return True
        key = _norm_cit(cit)
        if key and key in citation_keys:
            return True
        citation_keys[key] = idx
    return False


def _unique_existing_citations(df: pd.DataFrame, idxs: list[int]) -> list[str]:
    citations: list[str] = []
    seen: set[str] = set()
    for idx in idxs:
        cit = _txt(df.at[idx, "citation_preuve"])
        key = _norm_cit(cit)
        if not cit or not key or key in seen:
            continue
        seen.add(key)
        citations.append(cit)
    return citations


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in (
        "citation_preuve",
        "gemini_mot",
        "confidence",
        "match_method",
        "gemini_reason_match",
    ):
        if col not in df.columns:
            df[col] = ""
    if "original_matched_act" not in df.columns:
        df["original_matched_act"] = df.get("matched_act", "")
    return df


def fix_csv(csv_path: str, xml_path: str, dry_run: bool = False, backup: bool = True) -> dict[str, int]:
    acts = _load_acts_robust(xml_path)
    if not acts:
        raise RuntimeError(f"No acts loaded from {xml_path}")

    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", dtype=str, engine="python").fillna("")
    required = {"item_label", "matched_act"}
    if not required.issubset(df.columns):
        raise RuntimeError(f"{csv_path} is missing required columns: {sorted(required - set(df.columns))}")
    df = _ensure_columns(df)

    # Backfill original_matched_act where it can be inferred from cleanup notes or candidates.
    inferred_original = 0
    for idx, row in df.iterrows():
        if _txt(row.get("original_matched_act")):
            continue
        inferred = _infer_original_act(row, acts)
        if inferred:
            df.at[idx, "original_matched_act"] = inferred
            inferred_original += 1

    restored = 0
    false_multiref = 0
    redistributed = 0

    df["_mo_label"] = df["item_label"].map(_norm_label_for_dedup)
    df["_mo_act"] = df["matched_act"].map(_txt)

    # Restore DUPE_RESOLVE rows only when the act has unused textual occurrence slots.
    dupe_mask = (
        df["matched_act"].map(_txt).eq("")
        & (
            df["match_method"].astype(str).str.contains("DUPE_RESOLVE", case=False, na=False)
            | df["confidence"].astype(str).str.upper().eq("DUPE_RESOLVE")
        )
    )
    restore_groups: dict[tuple[str, str], list[int]] = {}
    for idx, row in df[dupe_mask].iterrows():
        act_id = _infer_original_act(row, acts)
        if not act_id:
            continue
        key = (_norm_label_for_dedup(_txt(row.get("item_label"))), act_id)
        restore_groups.setdefault(key, []).append(idx)

    for (label_norm, act_id), candidate_idxs in restore_groups.items():
        if act_id not in acts:
            continue
        active_idxs = df[(df["_mo_label"].eq(label_norm)) & (df["matched_act"].map(_txt).eq(act_id))].index.tolist()
        raw_label = _txt(df.at[(active_idxs or candidate_idxs)[0], "item_label"])
        all_mots, all_cits = collect_all_distinct_evidence(raw_label, acts[act_id].get("text", ""), max_items=max(len(active_idxs) + len(candidate_idxs) + 6, 10))
        free_slots = max(0, len(all_cits) - len(active_idxs))
        if free_slots <= 0:
            continue
        for idx in candidate_idxs[:free_slots]:
            df.at[idx, "matched_act"] = act_id
            df.at[idx, "_mo_act"] = act_id
            df.at[idx, "citation_preuve"] = ""
            df.at[idx, "gemini_mot"] = ""
            df.at[idx, "confidence"] = "DUPE_RESOLVE_MULTI_OCC"
            df.at[idx, "match_method"] = _append_tag(df.at[idx, "match_method"], "DUPE_RESOLVE_MULTI_OCC")
            df.at[idx, "gemini_reason_match"] = (
                f"FIX_MULTI_OCC: restored {act_id}; {len(all_cits)} distinct textual occurrences "
                f"for {len(active_idxs) + len(candidate_idxs)} claimant row(s)."
            )
            restored += 1

    # Rebuild grouping after restoration.
    df["_mo_label"] = df["item_label"].map(_norm_label_for_dedup)
    df["_mo_act"] = df["matched_act"].map(_txt)
    active = df[df["_mo_act"].ne("")]

    for (label_norm, act_id), grp in active.groupby(["_mo_label", "_mo_act"], sort=False):
        idxs = list(grp.index)
        if len(idxs) <= 1 or act_id not in acts:
            continue

        raw_label = _txt(df.at[idxs[0], "item_label"])
        all_mots, all_cits = collect_all_distinct_evidence(raw_label, acts[act_id].get("text", ""), max_items=max(len(idxs) + 6, 10))
        distinct_occ = len(all_cits)

        # If label-form search cannot recover a Latin/modern variant but the CSV
        # itself has duplicate proof snippets, treat each unique proof as one
        # available occurrence. This lets us clear exact duplicate claims safely.
        if distinct_occ == 0:
            existing_cits = _unique_existing_citations(df, idxs)
            if 0 < len(existing_cits) < len(idxs):
                all_mots = [_txt(df.at[i, "gemini_mot"]) for i in idxs[: len(existing_cits)]]
                all_cits = existing_cits
                distinct_occ = len(all_cits)
            else:
                continue

        if distinct_occ < len(idxs):
            keep = set(sorted(idxs, key=lambda i: _row_score(df, i), reverse=True)[:distinct_occ])
            for idx in idxs:
                if idx in keep:
                    continue
                old_act = _txt(df.at[idx, "matched_act"])
                df.at[idx, "matched_act"] = ""
                df.at[idx, "citation_preuve"] = ""
                df.at[idx, "gemini_mot"] = ""
                df.at[idx, "confidence"] = "UNRESOLVED"
                df.at[idx, "match_method"] = _append_tag(df.at[idx, "match_method"], "FALSE_MULTIREF_CANDIDATE")
                df.at[idx, "gemini_reason_match"] = (
                    f"FIX_MULTI_OCC: cleared {old_act}; {len(idxs)} claimant rows but only "
                    f"{distinct_occ} distinct textual occurrence(s) found."
                )
                false_multiref += 1
            idxs = sorted(keep)

        if distinct_occ >= len(idxs) and _needs_distribution(df, idxs):
            for pos, idx in enumerate(sorted(idxs)):
                assigned_cit = all_cits[pos]
                assigned_mot = all_mots[pos] if pos < len(all_mots) else ""
                if _norm_cit(df.at[idx, "citation_preuve"]) == _norm_cit(assigned_cit):
                    continue
                df.at[idx, "citation_preuve"] = assigned_cit
                df.at[idx, "gemini_mot"] = assigned_mot
                if _txt(df.at[idx, "confidence"]).upper() in {"UNRESOLVED", "SAME_CITE_MULTI_OCC", "DUPE_RESOLVE_MULTI_OCC"}:
                    df.at[idx, "confidence"] = "RESOLVED_MULTI_OCC"
                df.at[idx, "match_method"] = _append_tag(df.at[idx, "match_method"], "DETERMINISTIC_MULTI_OCC_FIX")
                df.at[idx, "gemini_reason_match"] = (
                    f"FIX_MULTI_OCC: assigned distinct occurrence {pos + 1}/{len(idxs)} in {act_id}."
                )
                redistributed += 1

    df.drop(columns=["_mo_label", "_mo_act"], inplace=True, errors="ignore")

    if not dry_run and (restored or false_multiref or redistributed or inferred_original):
        if backup:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup_path = f"{csv_path}.bak_multi_occ_{stamp}"
            shutil.copy2(csv_path, backup_path)
        df.to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")

    return {
        "rows": len(df),
        "inferred_original": inferred_original,
        "restored": restored,
        "false_multiref": false_multiref,
        "redistributed": redistributed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix multi-occurrence bugs in an INDEX_RESOLVED_v8 CSV.")
    parser.add_argument("--xml", required=True, help="TEI XML file containing the acts")
    parser.add_argument("--csv", required=True, help="CSV to repair")
    parser.add_argument("--dry-run", action="store_true", help="Compute changes without writing")
    parser.add_argument("--no-backup", action="store_true", help="Do not create a .bak_multi_occ_* copy")
    args = parser.parse_args()

    stats = fix_csv(args.csv, args.xml, dry_run=args.dry_run, backup=not args.no_backup)
    mode = "dry-run" if args.dry_run else "written"
    print(f"{os.path.basename(args.csv)}: {mode} {stats}")


if __name__ == "__main__":
    main()
