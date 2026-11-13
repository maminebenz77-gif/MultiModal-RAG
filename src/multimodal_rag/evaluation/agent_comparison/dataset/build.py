"""Builds data/eval/agent-comparison/ from spec.py: 12 folders (per field: one
reference folder + five dossiers), five files each, plus comparison_qa.json.

Deterministic -- every random choice comes from a seeded RNG -- so a rebuild
produces byte-identical content and the questions' ground truth stays valid.

Every filename embeds its batch/lot code or spec number. That is not
cosmetic: ingestion derives a document's id from its filename, so two
dossiers each holding a "Qualification_Report.pdf" would overwrite each
other in the index.

Run: `uv run python -m multimodal_rag.evaluation.agent_comparison.dataset.build`
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import zlib
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from . import filler
from .spec import (
    ALL_DOSSIERS,
    ENGINE,
    FUEL_ADDITIVES_DESIGNED,
    FUEL_LIMITS,
    FUEL_PROPS,
    FUEL_REV_C_CHANGES,
    FUEL_SPEC,
    FUEL_VARIANT_TABLE,
    OIL_APPROVAL_TABLE,
    OIL_CHANGE_INTERVALS,
    OIL_CM_DESIGNED,
    OIL_LIMITS,
    OIL_PROPS,
    OIL_REV_B_CHANGES,
    OIL_SPEC,
    DocTable,
    Dossier,
)
from .writers import (
    Block,
    render_certificate,
    render_table_scan,
    write_docx,
    write_pdf,
    write_pptx,
    write_xlsx,
)

ROOT = Path(__file__).resolve().parents[5] / "data" / "eval" / "agent-comparison"


def _props(field: str) -> dict[str, tuple[str, str, str]]:
    return FUEL_PROPS if field == "fuel" else OIL_PROPS


def _with_unit(value: str, unit: str) -> str:
    # A value already carrying its own unit ("482 °F") is written as-is.
    if not unit or any(ch.isalpha() for ch in value.replace("less than", "")):
        return value
    return f"{value} {unit}"


def _filler_sections(
    field: str, rng: random.Random, titles: list[str], per_section: tuple[int, int]
) -> list[list[Block]]:
    return [
        [
            ("h1", f"{i}. {title}"),
            *[("p", p) for p in filler.paragraphs(field, rng, rng.randint(*per_section))],
        ]
        for i, title in enumerate(titles, start=1)
    ]


# ---------------------------------------------------------------- dossiers


def _results_table(d: Dossier) -> DocTable:
    props = _props(d.field)
    rows = []
    for key in d.pdf_table:
        label, method, unit = props[key]
        if key in d.see_certificate:
            result = "See independent laboratory certificate"
        else:
            result = _with_unit(d.values[key], unit)
        rows.append([label, method, result])
    return DocTable(
        f"Table 5-1. Results of release testing, {d.code}", ["Property", "Method", "Result"], rows
    )


def _report_pdf(d: Dossier, path: Path, rng: random.Random) -> None:
    titles = filler.section_titles(d.field)
    sections = _filler_sections(d.field, rng, titles, (11, 15))
    noun = "batch" if d.field == "fuel" else "lot"
    tested = [_props(d.field)[k][0] for k in d.values]
    results: list[Block] = [
        ("h1", "5A. Results"),
        (
            "p",
            f"This section reports the release test results for {noun} {d.code}, sampled on "
            f"{d.sampled} and tested on {d.tested}. Tests performed: " + "; ".join(tested) + ".",
        ),
        ("table", _results_table(d)),
        *[("p", s) for s in d.pdf_prose],
    ]
    if d.history:
        results.append(
            (
                "table",
                DocTable(
                    "Table 5-2. Previous batches from the same supplier "
                    "(for trend information only)",
                    [
                        "Batch",
                        "Date",
                        "Density at 15 °C (kg/m³)",
                        "Flash point (°C)",
                        "Freezing point (°C)",
                    ],
                    d.history,
                ),
            )
        )
    log_name = (
        f"{d.code}_Tank_Sampling_Log.xlsx"
        if d.field == "fuel"
        else f"{d.code}_Oil_Analysis_Programme.xlsx"
    )
    results.append(
        (
            "p",
            f"Detailed sampling records are kept in the workbook {log_name}. "
            "Additive details, where applicable, are given in the supplier "
            "declaration.",
        )
    )
    blocks: list[Block] = []
    for i, section in enumerate(sections):
        blocks.extend(section)
        if i == 5:  # results land deep in the document, after the test programme section
            blocks.append(("pagebreak",))
            blocks.extend(results)
            blocks.append(("pagebreak",))
    kind = "Batch Qualification Report" if d.field == "fuel" else "Lot Qualification Report"
    write_pdf(
        path,
        f"{d.supplier} -- {kind}",
        f"{d.product}, {noun} {d.code}, {d.site}. For use on {ENGINE} series engines.",
        blocks,
    )


def _declaration_docx(d: Dossier, path: Path, rng: random.Random) -> None:
    noun = "batch" if d.field == "fuel" else "lot"
    blocks: list[Block] = [
        (
            "p",
            f"{d.supplier} declares that {noun} {d.code} of {d.product} was produced at "
            f"{d.site} under its approved quality system and is supplied for use on {ENGINE} "
            "series engines, subject to Varden acceptance.",
        ),
        ("h1", "1. General"),
        *[("p", p) for p in filler.paragraphs(d.field, rng, 4)],
    ]
    if d.additives:
        blocks.append(("h1", "2. Additives"))
        blocks.append(
            (
                "table",
                DocTable(
                    "Additives added to the batch",
                    ["Additive", "Type", "Concentration"],
                    [list(a) for a in d.additives],
                ),
            )
        )
    if d.docx_tables or d.docx_prose:
        blocks.append(("h1", "3. Supplementary results"))
        blocks.extend(("table", t) for t in d.docx_tables)
        blocks.extend(("p", s) for s in d.docx_prose)
    blocks.append(("h1", "4. Quality system"))
    blocks.extend(("p", p) for p in filler.paragraphs(d.field, rng, 6))
    blocks.append(("p", f"Signed for {d.supplier}, quality manager, on {d.tested}."))
    title = (
        "Supplier Quality Declaration" if d.field == "fuel" else "Supplier Technical Declaration"
    )
    write_docx(path, f"{title} -- {d.code}", blocks)


def _review_pptx(d: Dossier, path: Path) -> None:
    noun = "Batch" if d.field == "fuel" else "Lot"
    slides: list[dict[str, Any]] = [
        {
            "title": f"{noun} {d.code} qualification review",
            "bullets": [d.supplier, d.product, f"Prepared for the {ENGINE} materials board"],
        },
        {
            "title": "Scope of the review",
            "bullets": [
                "Release documentation completeness",
                "Selected results",
                "Open points before acceptance",
            ],
        },
        {
            "title": "Timeline",
            "bullets": [
                f"Sampled: {d.sampled}",
                f"Released by the supplier laboratory: {d.tested}",
                "Board review: pending",
            ],
        },
    ]
    if d.pptx_rows:
        slides.append(
            {
                "title": "Selected results",
                "table": DocTable("", ["Property", "Result"], [list(r) for r in d.pptx_rows]),
            }
        )
    slides.append(
        {
            "title": "Open points",
            "bullets": [
                *d.pptx_bullets,
                "Full results are in the qualification report",
                "Supplier declaration received and filed",
            ],
        }
    )
    slides.append(
        {
            "title": "Next steps",
            "bullets": ["Board decision on acceptance", "Update of the supplier batch register"],
        }
    )
    write_pptx(path, slides)


def _certificate_docx(d: Dossier, path: Path) -> None:
    props = _props(d.field)
    rows = [[props[k][0], props[k][1], _with_unit(d.values[k], props[k][2])] for k in d.scan_rows]
    noun = "Batch" if d.field == "fuel" else "Lot"
    png = render_certificate(
        d.scan_lab,
        [
            f"{noun}: {d.code}",
            f"Product: {d.product}",
            f"Client: {d.supplier}",
            f"Date tested: {d.tested}",
        ],
        rows,
        seed=zlib.crc32(d.code.encode()),  # hash() is salted per process
    )
    write_docx(
        path,
        f"Scanned laboratory certificate -- {d.code}",
        [
            (
                "p",
                f"Scanned copy of the independent laboratory certificate ({d.scan_lab}), "
                "attached for the batch file.",
            ),
            ("image", png),
        ],
    )


def _fuel_log(d: Dossier, rng: random.Random) -> tuple[str, list[str], list[list[Any]]]:
    header = [
        "Sample ID",
        "Date",
        "Tank",
        "Sampling point",
        "Product temp (°C)",
        "Density at 15 °C (kg/m³)",
        "Free water (ppm)",
        "Conductivity (pS/m)",
        "Appearance",
        "Remarks",
    ]
    n_rows = 4000 if d.folder == "dossier-4" else 3000
    prefix = d.code.split("-")[0]
    has_sda = any("SDA" in a[1] for a in d.additives)
    start = date.fromisoformat(d.sampled)
    density = float(d.values["density"])
    special = {row["Sample ID"]: row for row in d.log_special}
    routine = [
        "",
        "",
        "",
        "",
        "Routine",
        "Post-receipt check",
        "Daily sump drain",
        "Pre-release check",
        "Visual OK",
    ]
    rows = []
    for n in range(1, n_rows + 1):
        sample_id = f"S-{prefix}-{n:04d}"
        row = {
            "Sample ID": sample_id,
            "Date": (start + timedelta(hours=3 * n)).isoformat(),
            "Tank": f"T-{rng.randint(1, 6)}",
            "Sampling point": rng.choice(["Tank low point", "Tank sump", "Outlet line"]),
            "Product temp (°C)": round(rng.uniform(6.0, 24.0), 1),
            "Density at 15 °C (kg/m³)": round(density + rng.uniform(-0.8, 0.8), 1),
            "Free water (ppm)": rng.randint(3, 25),
            "Conductivity (pS/m)": rng.randint(110, 480) if has_sda else rng.randint(55, 140),
            "Appearance": "Clear and bright",
            "Remarks": rng.choice(routine),
        }
        if sample_id in special:
            row.update({k: v for k, v in special[sample_id].items()})
        rows.append([row[h] for h in header])
    return "Tank sampling log", header, rows


_METALS = ["Fe", "Cu", "Ag", "Cr", "Mg", "Ni", "Ti", "Mo"]
_METAL_NOISE = {
    "Fe": (0.3, 2.4),
    "Cu": (0.1, 1.0),
    "Ag": (0.0, 0.5),
    "Cr": (0.0, 0.5),
    "Mg": (0.1, 1.0),
    "Ni": (0.0, 0.5),
    "Ti": (0.0, 0.5),
    "Mo": (0.0, 0.4),
}
_POINTS = ["Tank", "Scavenge AGB", "Scavenge No.3 bearing", "Scavenge TGB"]


def _oil_log(d: Dossier, rng: random.Random) -> tuple[str, list[str], list[list[Any]]]:
    header = [
        "Sample ID",
        "ESN",
        "Sampling point",
        "Date",
        "Oil hours",
        *[f"{m} (ppm)" for m in _METALS],
        "KV100 (mm²/s)",
        "TAN (mg KOH/g)",
        "Remarks",
    ]
    special_esns = {row["ESN"] for row in d.log_special}
    esns = sorted(
        {f"90{rng.choice('ABC')}-{rng.randint(1000, 9999)}" for _ in range(24)} | special_esns
    )
    kv100 = float(d.values["kv100"])
    start = date.fromisoformat(d.sampled)
    records: list[dict[str, Any]] = []
    for esn in esns:
        specials = [r for r in d.log_special if r["ESN"] == esn]
        special_hours = [int(r["Oil hours"]) for r in specials]
        # An engine whose special row is its "latest" sample must not run past it.
        max_hours = (
            max(special_hours) - 1
            if any(r.get("Date") for r in specials)
            else rng.randint(900, 1300)
        )
        hours = rng.randint(5, 15)
        while hours <= max_hours:
            if not any(abs(hours - h) <= 4 for h in special_hours):
                records.append(_oil_record(esn, hours, rng, kv100, start))
            hours += rng.randint(8, 12)
        for s in specials:
            record = _oil_record(esn, int(s["Oil hours"]), rng, kv100, start)
            record.update({k: v for k, v in s.items()})
            records.append(record)
    records.sort(key=lambda r: (r["ESN"], int(r["Oil hours"])))
    prefix = d.code.split("-")[0]
    rows = []
    for n, record in enumerate(records, start=1):
        record["Sample ID"] = f"OA-{prefix}-{n:04d}"
        rows.append([record.get(h, "") for h in header])
    return "Oil analysis programme", header, rows


def _oil_record(
    esn: str, hours: int, rng: random.Random, kv100: float, start: date
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "ESN": esn,
        "Sampling point": rng.choice(_POINTS),
        "Date": (start + timedelta(days=hours // 6)).isoformat(),
        "Oil hours": hours,
        "KV100 (mm²/s)": round(kv100 + rng.uniform(-0.12, 0.12), 2),
        "TAN (mg KOH/g)": round(rng.uniform(0.05, 0.6), 2),
        "Remarks": rng.choice(
            ["", "", "", "Routine", "Routine", "Top-up 0.5 qt", "Post-flight sample"]
        ),
    }
    for metal in _METALS:
        lo, hi = _METAL_NOISE[metal]
        record[f"{metal} (ppm)"] = round(rng.uniform(lo, hi), 1)
    return record


def build_dossier(d: Dossier, out: Path) -> None:
    out.mkdir(parents=True)
    rng = random.Random(f"{d.field}-{d.folder}")
    _report_pdf(
        d, out / f"{d.code}_{'Batch' if d.field == 'fuel' else 'Lot'}_Qualification_Report.pdf", rng
    )
    suffix = "Quality" if d.field == "fuel" else "Technical"
    _declaration_docx(d, out / f"{d.code}_Supplier_{suffix}_Declaration.docx", rng)
    _review_pptx(d, out / f"{d.code}_Qualification_Review.pptx")
    _certificate_docx(d, out / f"{d.code}_Laboratory_Certificate_scan.docx")
    sheet = _fuel_log(d, rng) if d.field == "fuel" else _oil_log(d, rng)
    log_name = "Tank_Sampling_Log" if d.field == "fuel" else "Oil_Analysis_Programme"
    write_xlsx(out / f"{d.code}_{log_name}.xlsx", [sheet])


# --------------------------------------------------------------- reference


def _limits_table(field: str, title: str, overrides: dict[str, str] | None = None) -> DocTable:
    props = _props(field)
    limits = FUEL_LIMITS if field == "fuel" else OIL_LIMITS
    rows = []
    for key, limit in limits:
        label, method, unit = props[key]
        rows.append([label, method, (overrides or {}).get(key, limit), unit])
    return DocTable(title, ["Property", "Method", "Limit", "Unit"], rows)


def build_fuel_reference(out: Path) -> None:
    out.mkdir(parents=True)
    rng = random.Random("fuel-reference")
    spec_body = [
        ("h1", "Foreword and revision status"),
        (
            "p",
            f"{FUEL_SPEC} is the current revision, effective 2025-03-01. It supersedes Rev C. "
            "Changes from Rev C: the flash point minimum is now 38.0 °C (Rev C: 40.0 °C) and "
            "the free water maximum is now 30 ppm (Rev C: 50 ppm).",
        ),
        ("h1", "Scope"),
        (
            "p",
            f"This specification defines the aviation turbine fuel approved for {ENGINE} "
            "series engines (TF-90A, TF-90B and TF-90C). Some limits are variant-specific; "
            "these are given in Annex B, issued as a separate scanned table.",
        ),
        *[("p", p) for p in filler.paragraphs("fuel", rng, 22)],
        ("pagebreak",),
        ("h1", "Requirements"),
        ("table", _limits_table("fuel", f"Table 1. Property limits, {FUEL_SPEC}")),
        ("h2", "Notes to Table 1"),
        (
            "p",
            "Smoke point: a fuel with a smoke point below 25.0 mm but at least 19.0 mm is "
            "acceptable only if its naphthalenes content is 1.50 % v/v or less.",
        ),
        (
            "p",
            "Water separation (MSEP): the minimum is 85 for fuel without a static dissipator "
            "additive (SDA), and 70 for fuel containing an SDA.",
        ),
        (
            "p",
            "Electrical conductivity: the 50 to 600 pS/m range applies at the point of "
            "delivery to the aircraft or depot, not at the refinery.",
        ),
        (
            "p",
            "Freezing point and aromatics: the limits in Table 1 apply to TF-90A and TF-90B. "
            "TF-90C has tighter limits; see Annex B.",
        ),
        ("h1", "Additives"),
        (
            "p",
            "Only additives listed as Approved in the Varden Approved Fuel Additives Register "
            "may be used, at or below the concentration stated there. Additives with the "
            "status Withdrawn may not be used in new batches.",
        ),
        *[("p", p) for p in filler.paragraphs("fuel", rng, 34)],
    ]
    write_pdf(
        out / "VAE-FS-201-RevD_Approved_Fuel_Specification.pdf",
        f"{FUEL_SPEC} -- Approved Fuel Specification",
        f"For {ENGINE} series engines",
        spec_body,
    )

    write_docx(
        out / "VAE-FS-201-RevC_SUPERSEDED.docx",
        "VAE-FS-201 Rev C (SUPERSEDED)",
        [
            (
                "p",
                "SUPERSEDED: this revision was replaced by Rev D, effective 2025-03-01. Kept for "
                "reference only.",
            ),
            ("table", _limits_table("fuel", "Table 1. Property limits, Rev C", FUEL_REV_C_CHANGES)),
            *[("p", p) for p in filler.paragraphs("fuel", rng, 5)],
        ],
    )

    write_docx(
        out / "VAE-FS-201_AnnexB_Variant_Limits_scan.docx",
        "VAE-FS-201 Annex B (scanned)",
        [
            ("p", "Annex B, variant-specific limits. Scanned from the controlled copy."),
            (
                "image",
                render_table_scan(
                    f"{FUEL_SPEC} -- Annex B",
                    "Variant-specific limits",
                    FUEL_VARIANT_TABLE,
                    [60, 330, 690, 990],
                    seed=11,
                ),
            ),
        ],
    )

    reg_rng = random.Random("fuel-register")
    syllables = ["Aero", "Petro", "Flo", "Sta", "Clar", "Ther", "Visc", "Kero", "Lum", "Nord"]
    types = [
        "Antioxidant",
        "Metal deactivator",
        "Static dissipator (SDA)",
        "Corrosion inhibitor",
        "Fuel system icing inhibitor (FSII)",
        "Biocide",
        "Leak detection additive",
    ]
    designed_names = {row[0] for row in FUEL_ADDITIVES_DESIGNED}
    rows: list[list[Any]] = []
    while len(rows) < 600:
        name = (
            f"{reg_rng.choice(syllables)}{reg_rng.choice(['tex', 'gard', 'line', 'sol'])} "
            f"{reg_rng.randint(10, 990)}"
        )
        if name in designed_names:
            continue
        status = reg_rng.choices(["Approved", "Withdrawn", "Pending"], [7, 2, 1])[0]
        rows.append(
            [
                name,
                reg_rng.choice(types),
                f"Supplier {reg_rng.randint(1, 80):02d}",
                status,
                f"VAE-ADD-{reg_rng.randint(1000, 9999)}",
                f"max {reg_rng.randint(2, 40)} mg/L" if status == "Approved" else "n/a",
                "",
            ]
        )
    for designed in FUEL_ADDITIVES_DESIGNED:
        rows.insert(reg_rng.randint(0, len(rows)), list(designed))
    write_xlsx(
        out / "VAE_Approved_Fuel_Additives_Register.xlsx",
        [
            (
                "Register",
                [
                    "Additive",
                    "Type",
                    "Supplier",
                    "Status",
                    "Approval ref",
                    "Approved concentration",
                    "Note",
                ],
                rows,
            ),
            (
                "Revision log",
                ["Date", "Change"],
                [
                    ["2025-06-30", "Conductex 9 withdrawn"],
                    ["2025-03-01", "Aligned with VAE-FS-201 Rev D"],
                ],
            ),
        ],
    )

    write_pptx(
        out / "TF-90_Fuel_System_Qualification_Summary.pptx",
        [
            {
                "title": f"{ENGINE} fuel system qualification summary",
                "bullets": ["Engine fuel system overview", "Qualification history", "Fuel limits"],
            },
            {
                "title": "Fuel system overview",
                "bullets": [
                    "Low-pressure pump, fuel-oil heat exchanger, high-pressure pump",
                    "Fuel metering unit and 18 fuel nozzles",
                    "Fuel filter with bypass indication",
                ],
            },
            {
                "title": "Applicable fuel specification",
                "bullets": [
                    f"{FUEL_SPEC} is the controlling specification",
                    "Variant-specific limits: see Annex B",
                    "Additives: Varden Approved Fuel Additives Register",
                ],
            },
        ],
    )


def build_oil_reference(out: Path) -> None:
    out.mkdir(parents=True)
    rng = random.Random("oil-reference")
    spec_body = [
        ("h1", "Foreword and revision status"),
        (
            "p",
            f"{OIL_SPEC} is the current revision, effective 2025-02-01, superseding Rev B. "
            "Changes from Rev B: the new-oil total acid number maximum is now 0.10 mg KOH/g "
            "(Rev B: 0.20) and the FKM elastomer swell range is now 5 to 25 % (Rev B: 5 to "
            "30 %).",
        ),
        ("h1", "Scope"),
        (
            "p",
            f"This specification defines new-oil requirements for 5 cSt synthetic turbine "
            f"oils approved for {ENGINE} series engines. Product approval status per engine "
            "variant is given in the TF-90 approved oils list. In-service condition "
            "monitoring limits are given in the VAE-LS-305 condition monitoring limits "
            "workbook.",
        ),
        *[("p", p) for p in filler.paragraphs("oil", rng, 22)],
        ("pagebreak",),
        ("h1", "New-oil requirements"),
        ("table", _limits_table("oil", f"Table 1. New-oil limits, {OIL_SPEC}")),
        ("h1", "In-service monitoring"),
        (
            "p",
            "Engine serial numbers (ESN) begin with the variant designation: 90A- is a "
            "TF-90A, 90B- is a TF-90B and 90C- is a TF-90C. Wear-metal readings are compared "
            "with the caution and alarm limits for the engine's variant, sampling point and "
            "oil-hour band.",
        ),
        *[("p", p) for p in filler.paragraphs("oil", rng, 34)],
    ]
    write_pdf(
        out / "VAE-LS-305-RevC_Approved_Turbine_Oil_Specification.pdf",
        f"{OIL_SPEC} -- Approved Turbine Oil Specification",
        f"For {ENGINE} series engines",
        spec_body,
    )

    write_docx(
        out / "VAE-LS-305-RevB_SUPERSEDED.docx",
        "VAE-LS-305 Rev B (SUPERSEDED)",
        [
            (
                "p",
                "SUPERSEDED: this revision was replaced by Rev C, effective 2025-02-01. Kept for "
                "reference only.",
            ),
            ("table", _limits_table("oil", "Table 1. New-oil limits, Rev B", OIL_REV_B_CHANGES)),
            *[("p", p) for p in filler.paragraphs("oil", rng, 5)],
        ],
    )

    approval_rows = [row[:4] for row in OIL_APPROVAL_TABLE]
    notes = [f"{row[0]}: {row[4]}." for row in OIL_APPROVAL_TABLE[1:] if row[4]]
    write_docx(
        out / "TF-90_Approved_Oils_List_scan.docx",
        "TF-90 approved oils list (scanned)",
        [
            ("p", "Approved turbine oils per engine variant. Scanned from the controlled copy."),
            (
                "image",
                render_table_scan(
                    f"{ENGINE} approved oils list",
                    f"Under {OIL_SPEC}",
                    approval_rows,
                    [60, 420, 690, 960],
                    seed=23,
                    notes=notes,
                ),
            ),
        ],
    )

    cm_rng = random.Random("oil-cm")
    floors = {
        "Fe": 4.0,
        "Cu": 2.0,
        "Ag": 1.0,
        "Cr": 1.0,
        "Mg": 2.0,
        "Ni": 1.0,
        "Ti": 1.0,
        "Mo": 1.0,
    }
    cm_rows: list[list[Any]] = []
    for variant in ["TF-90A", "TF-90B", "TF-90C"]:
        for point in _POINTS:
            for metal in _METALS:
                for band in ["0-299", "300-899", "900+"]:
                    designed = OIL_CM_DESIGNED.get((variant, point, metal, band))
                    if designed:
                        caution, alarm = designed
                    else:
                        c = floors[metal] + cm_rng.choice([0.0, 0.5, 1.0, 1.5])
                        caution, alarm = f"{c:.1f}", f"{c * 1.5:.1f}"
                    cm_rows.append(
                        [
                            variant,
                            point,
                            metal,
                            band,
                            caution,
                            alarm,
                            "Resample within 10 h",
                            "Engine inspection per AMM 79-00",
                        ]
                    )
    write_xlsx(
        out / "VAE-LS-305_Condition_Monitoring_Limits.xlsx",
        [
            (
                "WearMetalLimits",
                [
                    "Variant",
                    "Sampling point",
                    "Metal",
                    "Oil hours band",
                    "Caution (ppm)",
                    "Alarm (ppm)",
                    "Action at caution",
                    "Action at alarm",
                ],
                cm_rows,
            ),
            (
                "TrendLimits",
                ["Metal", "Max increase per 50 oil hours (ppm)"],
                [
                    ["Fe", "2.0"],
                    ["Cu", "1.0"],
                    ["Ag", "0.5"],
                    ["Cr", "0.5"],
                    ["Mg", "1.0"],
                    ["Ni", "0.5"],
                    ["Ti", "0.5"],
                    ["Mo", "0.5"],
                ],
            ),
        ],
    )

    write_pptx(
        out / "TF-90_Lubrication_System_Briefing.pptx",
        [
            {
                "title": f"{ENGINE} lubrication system briefing",
                "bullets": ["System overview", "Approved oils", "Oil change intervals"],
            },
            {
                "title": "System overview",
                "bullets": [
                    "Pressure pump, scavenge pumps, fuel-oil heat exchanger",
                    "Sampling points: tank and scavenge lines",
                    "Magnetic chip detectors",
                ],
            },
            {
                "title": "Oil change intervals (Varden)",
                "table": DocTable(
                    "",
                    ["Engine variant", "Oil change interval (oil hours)"],
                    [[v, h] for v, h in OIL_CHANGE_INTERVALS.items()],
                ),
            },
            {
                "title": "Notes",
                "bullets": [
                    "Engine-manufacturer intervals take precedence over oil-supplier advice",
                    "ESN prefix gives the engine variant (90A-, 90B-, 90C-)",
                ],
            },
        ],
    )


# ------------------------------------------------------------------- main


def _qa_records() -> list[dict[str, Any]]:
    return [
        {
            "id": q.id,
            "field": d.field,
            "dossier": d.folder,
            "code": d.code,
            "category": q.category,
            "hidden_in": q.hidden_in,
            "question": q.question,
            "sources_required": q.sources_required,
            "expert_answer": q.expert_answer,
            "key_facts": q.key_facts,
            "expect_refusal": q.expect_refusal,
            "escalation": q.escalation,
            "human_hint": q.human_hint,
            "absent_terms": q.absent_terms,
            "derived_from": q.derived_from,
        }
        for d in ALL_DOSSIERS
        for q in d.questions
    ]


def write_qa() -> None:
    (ROOT / "comparison_qa.json").write_text(
        json.dumps(_qa_records(), indent=2, ensure_ascii=False) + "\n"
    )


def main() -> None:
    if "--qa-only" in sys.argv:  # questions changed, documents didn't
        write_qa()
        return
    # Office files embed save timestamps, so a rebuild changes every file's
    # bytes -- and ingestion keys on content hash, so an already-ingested
    # corpus would be re-embedded from scratch. Overwrite only on purpose.
    if (ROOT / "comparison_qa.json").exists() and "--force" not in sys.argv:
        raise SystemExit(
            f"{ROOT} already exists; pass --force to rebuild it (this changes "
            "every file's bytes, so the next comparison run re-ingests)."
        )
    for field in ("fuel", "oil"):
        if (ROOT / field).exists():
            shutil.rmtree(ROOT / field)
    build_fuel_reference(ROOT / "fuel" / "reference")
    build_oil_reference(ROOT / "oil" / "reference")
    for d in ALL_DOSSIERS:
        build_dossier(d, ROOT / d.field / d.folder)
    (ROOT / "comparison_qa.json").write_text(
        json.dumps(_qa_records(), indent=2, ensure_ascii=False) + "\n"
    )
    n_files = sum(1 for p in ROOT.rglob("*") if p.is_file() and p.suffix != ".json")
    print(f"Built {ROOT}: {n_files} files, {len(_qa_records())} questions.")


if __name__ == "__main__":
    main()
