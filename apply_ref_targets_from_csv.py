"""Synchronize TEI index <ref target> attributes from INDEX_RESOLVED_v8 CSVs.

The resolver CSVs contain one row per linkable index reference.  For HDPAR and
SMAG the rows carry the original XML item id and per-item reference index.  SMPO
was extracted before those source XML ids were preserved, so it is aligned by
the original document order of numeric index refs while skipping refs that did
not produce a CSV row.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lxml import etree as ET


NS = {
    "tei": "http://www.tei-c.org/ns/1.0",
    "xml": "http://www.w3.org/XML/1998/namespace",
}

ACT_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*_\d+[A-Za-z]?$")


@dataclass
class RefMatch:
    row_index: int
    ref: ET._Element
    row: dict[str, str]


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def is_valid_act_id(value: str) -> bool:
    return bool(ACT_ID_RE.fullmatch((value or "").strip()))


def ref_visible_number(ref: ET._Element) -> str:
    return (ref.get("n") or "".join(ref.itertext()).strip()).strip()


def is_linkable_numeric_ref(ref: ET._Element) -> bool:
    n = ref_visible_number(ref)
    if not re.fullmatch(r"\d+", n):
        return False
    if ref.get("type") == "censier":
        return False
    return True


def iter_index_items(root: ET._Element) -> Iterable[ET._Element]:
    yield from root.xpath(".//tei:list[@type='index']//tei:item", namespaces=NS)


def build_keyed_ref_map(root: ET._Element) -> dict[tuple[str, str, str], ET._Element]:
    refs: dict[tuple[str, str, str], ET._Element] = {}
    for item in iter_index_items(root):
        xmlid = item.get("{http://www.w3.org/XML/1998/namespace}id") or ""
        ref_index = 0
        for ref in item.xpath(".//tei:ref", namespaces=NS):
            if not is_linkable_numeric_ref(ref):
                continue
            refs[(xmlid, str(ref_index), ref_visible_number(ref))] = ref
            ref_index += 1
    return refs


def match_keyed_rows(root: ET._Element, rows: list[dict[str, str]]) -> tuple[list[RefMatch], list[str]]:
    ref_map = build_keyed_ref_map(root)
    matches: list[RefMatch] = []
    errors: list[str] = []
    for i, row in enumerate(rows):
        key_candidates = [
            (
                row.get("item_xml_id") or row.get("item_xmlid") or "",
                row.get("ref_index") or "",
                row.get("ref_n") or "",
            )
        ]
        source_item_xml_id = row.get("source_item_xml_id") or ""
        if source_item_xml_id:
            key_candidates.append(
                (
                    source_item_xml_id,
                    row.get("ref_index") or "",
                    row.get("ref_n") or "",
                )
            )
        ref = None
        for key in key_candidates:
            ref = ref_map.get(key)
            if ref is not None:
                break
        if ref is None:
            errors.append(f"row {i + 2}: missing XML ref for keys={key_candidates!r}")
            continue
        matches.append(RefMatch(i, ref, row))
    return matches, errors


COMMENTED_REF_RE = re.compile(
    r"^(?P<prefix>.*?)(?P<ref><ref\b[^>]*>.*?</ref>)(?P<suffix>.*?)$",
    re.S,
)


def _comment_ref_data(comment: ET._Comment) -> tuple[str, str, str, str] | None:
    text = comment.text or ""
    match = COMMENTED_REF_RE.match(text)
    if not match:
        return None
    ref_xml = match.group("ref")
    n_match = re.search(r'\bn=["\']([^"\']+)["\']', ref_xml)
    value_match = re.search(r"<ref\b[^>]*>(.*?)</ref>", ref_xml, re.S)
    if not n_match or not value_match:
        return None
    value = re.sub(r"\s+", " ", value_match.group(1)).strip()
    return match.group("prefix"), n_match.group(1), value, match.group("suffix")


def _append_text_before(node: ET._Element, text: str) -> None:
    if not text:
        return
    parent = node.getparent()
    if parent is None:
        return
    prev = node.getprevious()
    if prev is None:
        parent.text = (parent.text or "") + text
    else:
        prev.tail = (prev.tail or "") + text


def materialize_commented_ref(comment: ET._Comment) -> ET._Element | None:
    data = _comment_ref_data(comment)
    if data is None:
        return None
    prefix, n_value, text_value, suffix = data
    parent = comment.getparent()
    if parent is None:
        return None

    ref = ET.Element(f"{{{NS['tei']}}}ref")
    ref.set("n", n_value)
    ref.text = text_value
    ref.tail = suffix + (comment.tail or "")

    _append_text_before(comment, prefix)
    parent.replace(comment, ref)
    return ref


def build_commented_ref_map(root: ET._Element) -> dict[tuple[str, str, str], ET._Element]:
    refs: dict[tuple[str, str, str], ET._Element] = {}
    for item in iter_index_items(root):
        xmlid = item.get("{http://www.w3.org/XML/1998/namespace}id") or ""
        ref_index = 0
        for node in item.xpath("./node()"):
            ref: ET._Element | None = None
            n_value = ""
            if isinstance(node, ET._Comment):
                data = _comment_ref_data(node)
                if data is None:
                    continue
                n_value = data[1]
                ref = materialize_commented_ref(node)
            elif isinstance(node, ET._Element) and ET.QName(node).localname == "ref":
                if not is_linkable_numeric_ref(node):
                    continue
                n_value = ref_visible_number(node)
                ref = node
            if ref is None or not re.fullmatch(r"\d+", n_value):
                continue
            refs[(xmlid, str(ref_index), n_value)] = ref
            ref_index += 1
    return refs


def match_commented_keyed_rows(
    root: ET._Element, rows: list[dict[str, str]]
) -> tuple[list[RefMatch], list[str]]:
    ref_map = build_commented_ref_map(root)
    matches: list[RefMatch] = []
    errors: list[str] = []
    for i, row in enumerate(rows):
        key = (
            row.get("source_item_xml_id") or row.get("item_xml_id") or "",
            row.get("ref_index") or "",
            row.get("ref_n") or "",
        )
        ref = ref_map.get(key)
        if ref is None:
            errors.append(f"row {i + 2}: missing XML commented ref for key={key!r}")
            continue
        matches.append(RefMatch(i, ref, row))
    return matches, errors


def row_page_number(row: dict[str, str]) -> str:
    ref_value = row.get("REF") or ""
    match = re.search(r"p(\d+)$", ref_value)
    if match:
        return str(int(match.group(1)))
    match = re.search(r"(\d+)$", ref_value)
    return str(int(match.group(1))) if match else ""


def match_sequential_numeric_rows(
    root: ET._Element, rows: list[dict[str, str]]
) -> tuple[list[RefMatch], list[str]]:
    xml_refs = [
        ref
        for item in iter_index_items(root)
        for ref in item.xpath(".//tei:ref", namespaces=NS)
        if is_linkable_numeric_ref(ref)
    ]
    matches: list[RefMatch] = []
    errors: list[str] = []
    pos = 0
    for i, row in enumerate(rows):
        want = row_page_number(row)
        found = None
        while pos < len(xml_refs):
            ref = xml_refs[pos]
            pos += 1
            if ref_visible_number(ref) == want:
                found = ref
                break
        if found is None:
            errors.append(f"row {i + 2}: no later XML numeric ref with n={want!r}")
            continue
        matches.append(RefMatch(i, found, row))
    return matches, errors


def current_target(ref: ET._Element) -> str:
    return ref.get("target") or ""


def desired_target(row: dict[str, str]) -> str:
    act_id = (row.get("matched_act") or "").strip()
    if is_valid_act_id(act_id):
        return f"#{act_id}"
    return ""


def summarize(matches: list[RefMatch]) -> dict[str, int]:
    stats = {
        "rows": len(matches),
        "set": 0,
        "clear": 0,
        "unchanged": 0,
        "valid_targets": 0,
        "blank_targets": 0,
    }
    for match in matches:
        want = desired_target(match.row)
        have = current_target(match.ref)
        if want:
            stats["valid_targets"] += 1
        else:
            stats["blank_targets"] += 1
        if want == have:
            stats["unchanged"] += 1
        elif want:
            stats["set"] += 1
        else:
            stats["clear"] += 1
    return stats


def apply_targets(matches: list[RefMatch]) -> None:
    for match in matches:
        want = desired_target(match.row)
        if want:
            match.ref.set("target", want)
        elif "target" in match.ref.attrib:
            del match.ref.attrib["target"]


def process_pair(xml_path: Path, csv_path: Path, mode: str, dry_run: bool) -> None:
    parser = ET.XMLParser(recover=True, huge_tree=True, remove_blank_text=False)
    tree = ET.parse(str(xml_path), parser)
    root = tree.getroot()
    rows = read_rows(csv_path)

    if mode == "keyed":
        matches, errors = match_keyed_rows(root, rows)
    elif mode == "commented-keyed":
        matches, errors = match_commented_keyed_rows(root, rows)
    elif mode == "sequential":
        matches, errors = match_sequential_numeric_rows(root, rows)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"\n{xml_path.name} <- {csv_path.name}")
    print(f"  rows={len(rows)} matched_refs={len(matches)} errors={len(errors)} mode={mode}")
    if errors:
        for err in errors[:20]:
            print(f"  ERROR {err}")
        if len(errors) > 20:
            print(f"  ... {len(errors) - 20} more errors")
        raise SystemExit(f"Ref alignment failed for {xml_path.name}")

    stats = summarize(matches)
    print(
        "  "
        + " ".join(
            f"{key}={value}"
            for key, value in stats.items()
            if key not in {"rows"}
        )
    )

    if dry_run:
        return

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = xml_path.with_name(f"{xml_path.name}.bak_ref_targets_{timestamp}")
    shutil.copy2(xml_path, backup)
    apply_targets(matches)
    tree.write(
        str(xml_path),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=False,
    )
    print(f"  wrote {xml_path.name}; backup={backup.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply INDEX_RESOLVED_v8 matched_act values to TEI index ref targets."
    )
    parser.add_argument("--dry-run", action="store_true", help="Only report changes.")
    parser.add_argument(
        "--only-csv",
        help="Process only the pair whose CSV filename matches this value.",
    )
    args = parser.parse_args()

    pairs = [
        (
            Path("HDPAR-index.xml"),
            Path("HDPAR-index_INDEX_RESOLVED_v8.csv"),
            "keyed",
        ),
        (Path("SMAG-01.xml"), Path("SMAG-01_INDEX_RESOLVED_v8.csv"), "keyed"),
        (Path("SMPO-AB.xml"), Path("SMPO-AB_INDEX_RESOLVED_v8.csv"), "sequential"),
        (
            Path("SMPO-AB.xml"),
            Path("SMPO-AB_INDEX_GEOGRAPHIC_RESOLVED_v8.csv"),
            "commented-keyed",
        ),
    ]
    for xml_path, csv_path, mode in pairs:
        if args.only_csv and csv_path.name != args.only_csv:
            continue
        if not xml_path.exists() or not csv_path.exists():
            print(f"\nSkipping missing pair: {xml_path.name} <- {csv_path.name}")
            continue
        process_pair(xml_path, csv_path, mode, args.dry_run)


if __name__ == "__main__":
    main()
