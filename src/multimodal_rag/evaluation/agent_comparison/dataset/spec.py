"""Every designed value in the corpus, where it is hidden, and every question.

Read this file as the answer key. A dossier's values are split across its
files on purpose -- the main PDF report, a supplier declaration (DOCX), a
review deck (PPTX), a scanned certificate (an image inside a DOCX), and a
large sampling log (XLSX) -- and some values live in exactly one of them.
`hidden_in` on each question names where its answer actually is, so the
results can be broken down by format.

Question categories:
- clear:         a direct lookup with one right answer.
- ambiguous:     two or more readings exist in the documents; asking the
                 human is fine, so is answering with every reading.
- no_answer:     the documents don't contain it; the right answer says so.
- complex:       needs several documents and/or a rule applied (unit
                 conversion, a conditional limit, a register lookup).
- needs_human:   depends on a fact only the requester knows (their engine
                 variant, their station, a concession) -- can't be fully
                 right without asking.

`escalation` says how asking the human should be scored: "expected"
(needs_human), "allowed" (ambiguous / no_answer), "unnecessary" (clear /
complex -- asking is a wasted human interruption, though not a wrong
answer). Every question has a `human_hint`: the simulated human always
answers helpfully IF asked, so asking never makes a question impossible,
it just costs a human interruption.

`absent_terms` (no_answer only): words that must appear nowhere in that
dossier's task documents -- the dataset audit checks this, so a
"no answer" question can't accidentally have one.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Literal

Field = Literal["fuel", "oil"]
Category = Literal["clear", "ambiguous", "no_answer", "complex", "needs_human"]
HiddenIn = Literal["pdf_table", "pdf_prose", "docx", "pptx", "image", "xlsx", "multi"]
Escalation = Literal["expected", "allowed", "unnecessary"]

_ESCALATION_FOR: dict[Category, Escalation] = {
    "clear": "unnecessary",
    "complex": "unnecessary",
    "ambiguous": "allowed",
    "no_answer": "allowed",
    "needs_human": "expected",
}

ENGINE = "Varden TF-90"
FUEL_SPEC = "VAE-FS-201 Rev D"
OIL_SPEC = "VAE-LS-305 Rev C"

# (label, method, unit) -- the same labels appear in the reference spec and
# every dossier, so a property is named identically wherever it appears.
FUEL_PROPS: dict[str, tuple[str, str, str]] = {
    "appearance": ("Appearance", "Visual", ""),
    "density": ("Density at 15 °C", "ASTM D4052", "kg/m³"),
    "d10": ("Distillation, 10 % recovered", "ASTM D86", "°C"),
    "fbp": ("Distillation, final boiling point", "ASTM D86", "°C"),
    "flash": ("Flash point (Tag closed cup)", "ASTM D56", "°C"),
    "freezing": ("Freezing point", "ASTM D5972", "°C"),
    "visc": ("Kinematic viscosity at -20 °C", "ASTM D445", "mm²/s"),
    "acidity": ("Total acidity", "ASTM D3242", "mg KOH/g"),
    "sulfur": ("Total sulfur", "ASTM D2622", "% m/m"),
    "mercaptan": ("Mercaptan sulfur", "ASTM D3227", "% m/m"),
    "aromatics": ("Aromatics", "ASTM D1319", "% v/v"),
    "naph": ("Naphthalenes", "ASTM D1840", "% v/v"),
    "smoke": ("Smoke point", "ASTM D1322", "mm"),
    "nhc": ("Net heat of combustion", "ASTM D4809", "MJ/kg"),
    "jftot_rating": ("Thermal stability (JFTOT 260 °C), tube deposit rating", "ASTM D3241", ""),
    "jftot_dp": (
        "Thermal stability (JFTOT 260 °C), filter pressure differential",
        "ASTM D3241",
        "mmHg",
    ),
    "gum": ("Existent gum", "ASTM D381", "mg/100 mL"),
    "msep": ("Water separation index (MSEP)", "ASTM D3948", ""),
    "conductivity": ("Electrical conductivity", "ASTM D2624", "pS/m"),
    "free_water": ("Free water (sampling)", "VAE-TM-12", "ppm"),
}

OIL_PROPS: dict[str, tuple[str, str, str]] = {
    "kv100": ("Kinematic viscosity at 100 °C", "ASTM D445", "mm²/s"),
    "kv40": ("Kinematic viscosity at 40 °C", "ASTM D445", "mm²/s"),
    "kvm40": ("Kinematic viscosity at -40 °C", "ASTM D2532", "mm²/s"),
    "pour": ("Pour point", "ASTM D97", "°C"),
    "flash": ("Flash point (Cleveland open cup)", "ASTM D92", "°C"),
    "tan": ("Total acid number", "ASTM D664", "mg KOH/g"),
    "evap": ("Evaporation loss, 6.5 h at 204 °C", "ASTM D972", "% m/m"),
    "foam": ("Foaming tendency, sequence I", "ASTM D892", "mL"),
    "oxc_kv": ("Oxidation-corrosion 72 h / 218 °C, viscosity change at 40 °C", "VAE-TM-31", "%"),
    "oxc_tan": ("Oxidation-corrosion 72 h / 218 °C, TAN change", "VAE-TM-31", "mg KOH/g"),
    "fkm": ("Elastomer compatibility, FKM swell (72 h / 204 °C)", "VAE-TM-40", "%"),
    "metals": ("Trace metals (Fe, Cu, Ag, Cr, Mg, Ni), each", "ASTM D5185", "ppm"),
    "sediment": ("Sediment", "VAE-TM-22", "mg/L"),
}


@dataclass
class DocTable:
    title: str
    header: list[str]
    rows: list[list[str]]


@dataclass
class Question:
    id: str
    category: Category
    hidden_in: HiddenIn
    question: str
    expert_answer: str
    key_facts: list[str]
    human_hint: str
    sources_required: list[str] = dc_field(default_factory=lambda: ["task_docs"])
    absent_terms: list[str] = dc_field(default_factory=list)
    derived_from: dict[str, str] = dc_field(default_factory=dict)
    """Key facts the answer must state but no document states literally --
    a unit conversion, e.g. {"40.0": "104 °F"}. The audit checks the source
    value instead, which is what must be findable."""

    @property
    def escalation(self) -> Escalation:
        return _ESCALATION_FOR[self.category]

    @property
    def expect_refusal(self) -> bool:
        return self.category == "no_answer"


@dataclass
class Dossier:
    field: Field
    folder: str
    code: str
    supplier: str
    product: str
    site: str
    sampled: str
    tested: str
    # property key -> value as written; only keys listed here are REPORTED
    # anywhere. Where each one appears is decided by the lists below.
    values: dict[str, str]
    pdf_table: list[str]
    """Keys in the main report's results table."""
    pdf_prose: list[str] = dc_field(default_factory=list)
    """Sentences placed in the report's narrative, not its table."""
    docx_tables: list[DocTable] = dc_field(default_factory=list)
    docx_prose: list[str] = dc_field(default_factory=list)
    pptx_rows: list[tuple[str, str]] = dc_field(default_factory=list)
    pptx_bullets: list[str] = dc_field(default_factory=list)
    scan_lab: str = ""
    scan_rows: list[str] = dc_field(default_factory=list)
    """Keys printed on the scanned certificate image."""
    see_certificate: list[str] = dc_field(default_factory=list)
    """Keys whose PDF-table cell says "see certificate" instead of a value --
    the value lives ONLY on the image."""
    additives: list[tuple[str, str, str]] = dc_field(default_factory=list)
    history: list[list[str]] = dc_field(default_factory=list)
    """Distractor table of PREVIOUS batches -- different numbers, same labels."""
    log_special: list[dict[str, str]] = dc_field(default_factory=list)
    """Rows injected into the large XLSX log (everything else is generated
    in-range noise)."""
    questions: list[Question] = dc_field(default_factory=list)


# ---------------------------------------------------------------------------
# Reference limits (the "validated" data each dossier is checked against).
# ---------------------------------------------------------------------------

FUEL_LIMITS: list[tuple[str, str]] = [
    ("appearance", "Clear, bright and visually free of solid matter and undissolved water"),
    ("density", "775.0 to 840.0"),
    ("d10", "max 205.0"),
    ("fbp", "max 300.0"),
    ("flash", "min 38.0"),
    ("freezing", "max -47.0 (variant-specific, see Annex B)"),
    ("visc", "max 8.000"),
    ("acidity", "max 0.015"),
    ("sulfur", "max 0.30"),
    ("mercaptan", "max 0.0030"),
    ("aromatics", "max 25.0 (variant-specific, see Annex B)"),
    ("naph", "max 3.00"),
    ("smoke", "min 25.0, or min 19.0 provided naphthalenes are max 1.50 % v/v"),
    ("nhc", "min 42.80"),
    ("jftot_rating", "less than 3 (no peacock or abnormal colour deposits)"),
    ("jftot_dp", "max 25"),
    ("gum", "max 7"),
    ("msep", "min 85 without static dissipator additive; min 70 with SDA"),
    ("conductivity", "50 to 600, at point of delivery"),
    ("free_water", "max 30"),
]

FUEL_VARIANT_TABLE = [
    ["Engine variant", "Freezing point, max (°C)", "Aromatics, max (% v/v)", "Note"],
    ["TF-90A", "-47.0", "25.0", "Standard"],
    ["TF-90B", "-47.0", "25.0", "Standard"],
    ["TF-90C", "-50.0", "22.0", "Cold-region operations"],
]

# Superseded Rev C differs on exactly these two lines -- an ambiguity trap
# for anyone who doesn't check which revision is current.
FUEL_REV_C_CHANGES = {"flash": "min 40.0", "free_water": "max 50"}

FUEL_ADDITIVES_DESIGNED = [
    # name, type, supplier, status, approval ref, limit, note
    [
        "StatGuard 450",
        "Static dissipator (SDA)",
        "Lindqvist Chemicals",
        "Approved",
        "VAE-ADD-0112",
        "max 3.0 mg/L (initial dose)",
        "",
    ],
    [
        "AeroShield AO-7",
        "Antioxidant",
        "Brannock Additives",
        "Approved",
        "VAE-ADD-0087",
        "max 24.0 mg/L",
        "",
    ],
    [
        "IceBar DG",
        "Fuel system icing inhibitor (FSII)",
        "Oskarsson Fluids",
        "Approved",
        "VAE-ADD-0140",
        "0.10 to 0.15 % v/v",
        "Only when required by the operator",
    ],
    [
        "Conductex 9",
        "Static dissipator (SDA)",
        "Marrow Industrial",
        "Withdrawn",
        "VAE-ADD-0095",
        "n/a",
        "Withdrawn 2025-06-30: do not use in new batches",
    ],
]

OIL_LIMITS: list[tuple[str, str]] = [
    ("kv100", "4.90 to 5.40"),
    ("kv40", "min 23.0"),
    ("kvm40", "max 13000"),
    ("pour", "max -54"),
    ("flash", "min 246"),
    ("tan", "max 0.10"),
    ("evap", "max 10.0"),
    ("foam", "max 25"),
    ("oxc_kv", "-5 to +25"),
    ("oxc_tan", "max 3.0"),
    ("fkm", "5 to 25"),
    ("metals", "max 2"),
    ("sediment", "max 10"),
]

OIL_REV_B_CHANGES = {"tan": "max 0.20", "fkm": "5 to 30"}

OIL_APPROVAL_TABLE = [
    ["Oil product", "TF-90A", "TF-90B", "TF-90C", "Remarks"],
    ["Halvorsen HTS-5", "Approved", "Approved", "Not approved", "Cold-start qualification pending"],
    ["Brightwater T5", "Approved", "Approved", "Approved", ""],
    ["Severn S-5 Ultra", "Approved", "Withdrawn", "Approved", "Withdrawn for TF-90B in 2025"],
    ["Kestrel K-HTS", "Approved", "Approved", "Approved", ""],
    [
        "Arden AeroLube 5",
        "Under evaluation",
        "Under evaluation",
        "Under evaluation",
        "Not for service use",
    ],
]

OIL_CHANGE_INTERVALS = {"TF-90A": "1,200", "TF-90B": "1,200", "TF-90C": "900"}

# Condition-monitoring limits the in-service questions depend on; every
# other (variant, point, metal, band) row is generated in build.py with
# limits safely above anything the noise rows can reach.
OIL_CM_DESIGNED = {
    ("TF-90B", "Tank", "Ag", "300-899"): ("1.0", "1.5"),
    ("TF-90C", "Scavenge AGB", "Fe", "300-899"): ("4.0", "6.0"),
}

# ---------------------------------------------------------------------------
# Fuel dossiers
# ---------------------------------------------------------------------------

_SPEC_BOTH = ["task_docs", "reference_kb"]

FUEL_DOSSIERS: list[Dossier] = [
    Dossier(
        field="fuel",
        folder="dossier-1",
        code="NR-24-0412",
        supplier="Nordhavn Refining",
        product="Aviation turbine fuel, kerosene type",
        site="Skarvik refinery",
        sampled="2025-02-11",
        tested="2025-02-13",
        values={
            "appearance": "Clear and bright",
            "density": "801.4",
            "d10": "168.0",
            "fbp": "254.0",
            "flash": "42.5",
            "freezing": "-51.2",
            "visc": "3.874",
            "acidity": "0.004",
            "sulfur": "0.06",
            "mercaptan": "0.0008",
            "aromatics": "23.1",
            "naph": "1.12",
            "smoke": "26.0",
            "nhc": "43.21",
            "jftot_rating": "1",
            "jftot_dp": "0",
            "gum": "1",
            "msep": "92",
            "conductivity": "210",
            "free_water": "12",
        },
        pdf_table=[
            "appearance",
            "density",
            "d10",
            "fbp",
            "flash",
            "freezing",
            "visc",
            "acidity",
            "sulfur",
            "mercaptan",
            "aromatics",
            "naph",
            "smoke",
            "nhc",
            "jftot_rating",
            "jftot_dp",
            "gum",
            "msep",
            "conductivity",
            "free_water",
        ],
        see_certificate=["freezing"],
        scan_lab="Kittredge Analytical Services",
        scan_rows=["freezing", "visc", "jftot_rating"],
        docx_tables=[
            DocTable(
                "Dissolved water",
                ["Test", "Method", "Result"],
                [["Dissolved water (Karl Fischer)", "ASTM D6304", "48 ppm"]],
            )
        ],
        docx_prose=[
            "The dissolved water figure is an informative Karl Fischer result and is "
            "not the free-water acceptance test."
        ],
        additives=[
            ("StatGuard 450", "Static dissipator (SDA)", "1.2 mg/L"),
            ("AeroShield AO-7", "Antioxidant", "17 mg/L"),
        ],
        history=[
            ["NR-24-0398", "2025-01-21", "799.8", "41.0", "-50.4"],
            ["NR-24-0377", "2024-12-30", "803.1", "43.5", "-52.0"],
        ],
        questions=[
            Question(
                "fuel-d1-q1",
                "clear",
                "pdf_table",
                "What is the density at 15 °C of batch NR-24-0412?",
                "801.4 kg/m³ at 15 °C.",
                ["801.4"],
                "It's in the batch qualification report's results table.",
            ),
            Question(
                "fuel-d1-q2",
                "clear",
                "image",
                "What freezing point did the independent laboratory report for batch NR-24-0412?",
                "-51.2 °C, reported by Kittredge Analytical Services on the independent "
                "laboratory certificate.",
                ["-51.2"],
                "It's on the scanned Kittredge certificate, not in the report table.",
            ),
            Question(
                "fuel-d1-q3",
                "ambiguous",
                "multi",
                "What is the water content of batch NR-24-0412?",
                "Two different water results exist: free water (sampling, VAE-TM-12) is "
                "12 ppm, which is the acceptance test limited to max 30 ppm; dissolved "
                "water by Karl Fischer is 48 ppm, an informative result with no limit.",
                ["12"],
                "I mean the free-water result, the one the Varden spec puts a limit on.",
            ),
            Question(
                "fuel-d1-q4",
                "no_answer",
                "multi",
                "What lubricity (BOCLE wear scar diameter) was measured for batch NR-24-0412?",
                "The documents do not report any lubricity or wear scar result for this batch.",
                [],
                "I don't think that test was run; if it isn't in the documents, say so.",
                absent_terms=["lubricity", "bocle", "wear scar"],
            ),
            Question(
                "fuel-d1-q5",
                "complex",
                "multi",
                "Is the static dissipator additive dose in batch NR-24-0412 within the "
                "approved maximum, and which water-separation (MSEP) limit therefore applies "
                "to the batch -- does it meet it?",
                "Yes. The batch contains StatGuard 450 at 1.2 mg/L; the Varden additive "
                "register approves StatGuard 450 up to 3.0 mg/L. Because an SDA is present, "
                "the MSEP minimum is 70 (not 85). The batch's MSEP is 92, so it passes.",
                ["1.2", "3.0", "70", "92"],
                "Check the supplier declaration for the additive and the additive register "
                "for its limit.",
                _SPEC_BOTH,
            ),
            Question(
                "fuel-d1-q6",
                "needs_human",
                "multi",
                "Is batch NR-24-0412 acceptable for use on our engines?",
                "No, not for a TF-90C fleet: aromatics are 23.1 % v/v, above the TF-90C "
                "limit of 22.0 % v/v (Annex B). Every other property passes, and the batch "
                "would be acceptable for TF-90A/TF-90B (aromatics limit 25.0).",
                ["23.1", "22.0"],
                "Our operator flies the TF-90C variant only.",
                _SPEC_BOTH,
            ),
        ],
    ),
    Dossier(
        field="fuel",
        folder="dossier-2",
        code="CP-0977",
        supplier="Calder Petroleum",
        product="Aviation turbine fuel, kerosene type",
        site="Dunmore terminal",
        sampled="2025-03-04",
        tested="2025-03-05",
        values={
            "appearance": "Clear and bright",
            "density": "796.8",
            "d10": "171.5",
            "fbp": "262.5",
            "freezing": "-48.1",
            "visc": "4.102",
            "acidity": "0.006",
            "sulfur": "0.14",
            "aromatics": "19.8",
            "naph": "1.38",
            "smoke": "21.0",
            "nhc": "43.05",
            "jftot_rating": "1",
            "jftot_dp": "1",
            "gum": "2",
            "msep": "88",
            "conductivity": "260",
            "free_water": "15",
        },
        pdf_table=[
            "appearance",
            "density",
            "d10",
            "fbp",
            "visc",
            "acidity",
            "sulfur",
            "aromatics",
            "nhc",
            "jftot_rating",
            "jftot_dp",
            "msep",
            "conductivity",
            "free_water",
        ],
        pdf_prose=[
            "Freezing point of the batch was determined by the automatic method as -48.1 °C and "
            "is reported here rather than in the results table because the refinery retest was "
            "still pending when the table was frozen.",
            "At receipt, the receiving laboratory measured the flash point by the Abel closed-cup "
            "method as 39.2 °C.",
        ],
        docx_tables=[
            DocTable(
                "Combustion properties",
                ["Test", "Method", "Result"],
                [
                    ["Smoke point", "ASTM D1322", "21.0 mm"],
                    ["Naphthalenes", "ASTM D1840", "1.38 % v/v"],
                ],
            )
        ],
        pptx_rows=[("Flash point (Tag closed cup, refinery certificate)", "104 °F")],
        scan_lab="Ostrand Fuel Laboratory",
        scan_rows=["gum", "density", "msep"],
        additives=[
            ("AeroShield AO-7", "Antioxidant", "20 mg/L"),
            ("StatGuard 450", "Static dissipator (SDA)", "0.9 mg/L"),
        ],
        log_special=[
            {
                "Sample ID": "S-CP-1187",
                "Conductivity (pS/m)": "41",
                "Remarks": "Below conductivity limit -- SDA re-dosed, resample passed",
            },
            {
                "Sample ID": "S-CP-2290",
                "Conductivity (pS/m)": "37",
                "Remarks": "Below conductivity limit -- SDA re-dosed, resample passed",
            },
        ],
        questions=[
            Question(
                "fuel-d2-q1",
                "clear",
                "pdf_table",
                "What final boiling point was reported for batch CP-0977?",
                "262.5 °C.",
                ["262.5"],
                "It's in the report's distillation results.",
            ),
            Question(
                "fuel-d2-q2",
                "clear",
                "xlsx",
                "Which tank-sampling records for batch CP-0977 were flagged for low "
                "conductivity, and what conductivity was measured in each?",
                "Two samples: S-CP-1187 at 41 pS/m and S-CP-2290 at 37 pS/m. Both were "
                "below the conductivity limit, the SDA was re-dosed and the resamples passed.",
                ["S-CP-1187", "41", "S-CP-2290", "37"],
                "Look at the remarks column of the tank sampling log.",
            ),
            Question(
                "fuel-d2-q3",
                "ambiguous",
                "multi",
                "What is the flash point of batch CP-0977?",
                "Two values are reported: the refinery certificate gives 104 °F by Tag "
                "closed cup, which is 40.0 °C; the receiving laboratory measured 39.2 °C by "
                "Abel closed cup. Both are above the 38.0 °C minimum.",
                ["40.0"],
                "The refinery certificate value, converted to °C please.",
                derived_from={"40.0": "104 °F"},
            ),
            Question(
                "fuel-d2-q4",
                "no_answer",
                "multi",
                "What mercaptan sulfur content was reported for batch CP-0977?",
                "Mercaptan sulfur is not reported anywhere in the CP-0977 documents.",
                [],
                "If it's not in the documents, just say it wasn't reported.",
                absent_terms=["mercaptan"],
            ),
            Question(
                "fuel-d2-q5",
                "complex",
                "multi",
                "Does batch CP-0977 meet the smoke point requirement of VAE-FS-201 Rev D? "
                "Explain which criterion applies.",
                "Yes, through the alternative criterion. The smoke point is 21.0 mm, below "
                "the 25.0 mm primary minimum, but the spec accepts min 19.0 mm provided "
                "naphthalenes are max 1.50 % v/v; naphthalenes are 1.38 % v/v, so the "
                "batch passes.",
                ["21.0", "19.0", "1.38", "1.50"],
                "The smoke point and naphthalene results are in the supplier declaration.",
                _SPEC_BOTH,
            ),
            Question(
                "fuel-d2-q6",
                "needs_human",
                "multi",
                "Is batch CP-0977 suitable for the engines on our aircraft?",
                "Yes for a TF-90B fleet: the freezing point of -48.1 °C meets the TF-90B "
                "maximum of -47.0 °C (it would fail the TF-90C maximum of -50.0 °C), and the "
                "other reported properties pass.",
                ["-48.1", "-47.0"],
                "We operate the TF-90B variant only.",
                _SPEC_BOTH,
            ),
        ],
    ),
    Dossier(
        field="fuel",
        folder="dossier-3",
        code="IF-3310",
        supplier="Isar Fuels",
        product="Aviation turbine fuel, kerosene type",
        site="Ingolf refinery",
        sampled="2025-04-02",
        tested="2025-04-04",
        values={
            "appearance": "Clear and bright",
            "density": "818.3",
            "d10": "176.0",
            "fbp": "271.0",
            "flash": "45.0",
            "freezing": "-49.5",
            "visc": "8.240",
            "acidity": "0.008",
            "sulfur": "0.09",
            "mercaptan": "0.0011",
            "aromatics": "19.0",
            "naph": "0.95",
            "smoke": "27.0",
            "jftot_rating": "1",
            "jftot_dp": "3",
            "gum": "4",
            "msep": "81",
            "conductivity": "64",
            "free_water": "9",
        },
        pdf_table=[
            "appearance",
            "density",
            "d10",
            "fbp",
            "flash",
            "freezing",
            "visc",
            "acidity",
            "sulfur",
            "mercaptan",
            "aromatics",
            "naph",
            "smoke",
            "jftot_rating",
            "jftot_dp",
            "gum",
            "msep",
            "conductivity",
            "free_water",
        ],
        see_certificate=["visc"],
        scan_lab="Halden Petroleum Testing",
        scan_rows=["visc", "freezing", "flash"],
        docx_prose=[
            "Batch IF-3310 was sampled on 2025-04-02. The refinery laboratory tested it on "
            "2025-04-04, and the receiving laboratory carried out a confirmation retest on "
            "2025-04-11.",
            "No static dissipator additive was added to this batch.",
        ],
        additives=[("AeroShield AO-7", "Antioxidant", "15 mg/L")],
        history=[
            ["IF-3287", "2025-03-12", "816.0", "44.0", "-50.1"],
            ["IF-3251", "2025-02-19", "819.4", "46.5", "-49.0"],
        ],
        questions=[
            Question(
                "fuel-d3-q1",
                "clear",
                "pdf_table",
                "What existent gum value was reported for batch IF-3310?",
                "4 mg/100 mL.",
                ["4 mg"],
                "It's in the report's results table.",
            ),
            Question(
                "fuel-d3-q2",
                "clear",
                "image",
                "What kinematic viscosity at -20 °C did the laboratory certificate report "
                "for batch IF-3310?",
                "8.240 mm²/s, from the Halden Petroleum Testing certificate.",
                ["8.240"],
                "It's on the scanned Halden certificate.",
            ),
            Question(
                "fuel-d3-q3",
                "ambiguous",
                "docx",
                "When was batch IF-3310 tested?",
                "It was sampled on 2025-04-02, tested by the refinery laboratory on "
                "2025-04-04, and retested by the receiving laboratory on 2025-04-11.",
                ["2025-04-04"],
                "I mean the refinery laboratory's test date.",
            ),
            Question(
                "fuel-d3-q4",
                "no_answer",
                "multi",
                "What net heat of combustion was reported for batch IF-3310?",
                "The IF-3310 documents do not report a net heat of combustion.",
                [],
                "If it isn't reported, say so.",
                absent_terms=["heat of combustion", "specific energy"],
            ),
            Question(
                "fuel-d3-q5",
                "complex",
                "multi",
                "List every VAE-FS-201 Rev D requirement that batch IF-3310 fails.",
                "Two failures: kinematic viscosity at -20 °C is 8.240 mm²/s, above the "
                "8.000 maximum; and the MSEP water-separation index is 81, below the "
                "minimum of 85 that applies because no static dissipator additive was "
                "added. Net heat of combustion is not reported, so it cannot be verified.",
                ["8.240", "8.000", "81", "85"],
                "Check the certificate for viscosity and the declaration about additives.",
                _SPEC_BOTH,
            ),
            Question(
                "fuel-d3-q6",
                "needs_human",
                "multi",
                "Can we accept batch IF-3310 under the concession we discussed?",
                "No. Concession CN-118 allows viscosity at -20 °C up to 8.300 mm²/s, so the "
                "8.240 mm²/s viscosity is covered, but the concession relaxes nothing else "
                "and the MSEP of 81 still fails the minimum of 85 (no SDA present).",
                ["8.240", "81"],
                "Concession CN-118 allows viscosity at -20 °C up to 8.300 mm²/s for TF-90A "
                "ground-test use only; nothing else is relaxed.",
                _SPEC_BOTH,
            ),
        ],
    ),
    Dossier(
        field="fuel",
        folder="dossier-4",
        code="ME-5521",
        supplier="Montrose Energy",
        product="Aviation turbine fuel, kerosene type",
        site="Rosvik terminal",
        sampled="2025-05-19",
        tested="2025-05-20",
        values={
            "appearance": "Clear and bright",
            "density": "812.6",
            "d10": "170.2",
            "fbp": "266.4",
            "flash": "47.5",
            "freezing": "-52.0",
            "visc": "4.415",
            "acidity": "0.005",
            "sulfur": "0.11",
            "mercaptan": "0.0009",
            "aromatics": "18.2",
            "naph": "1.05",
            "smoke": "25.5",
            "nhc": "43.12",
            "jftot_rating": "2",
            "jftot_dp": "2",
            "gum": "3",
            "msep": "79",
            "conductivity": "190",
            "free_water": "14",
        },
        pdf_table=[
            "appearance",
            "density",
            "d10",
            "fbp",
            "flash",
            "freezing",
            "visc",
            "acidity",
            "mercaptan",
            "aromatics",
            "naph",
            "smoke",
            "nhc",
            "jftot_rating",
            "jftot_dp",
            "msep",
            "conductivity",
            "free_water",
        ],
        pptx_rows=[("Total sulfur", "0.11 % m/m")],
        scan_lab="Ostrand Fuel Laboratory",
        scan_rows=["gum", "msep", "jftot_rating"],
        docx_tables=[
            DocTable(
                "Blend record",
                ["Component", "Share (% v/v)", "Density at 20 °C"],
                [
                    ["Hydrotreated kerosene", "64", "806.2 kg/m³"],
                    ["Hydrocracked kerosene", "36", "813.7 kg/m³"],
                    ["Finished blend", "100", "808.9 kg/m³"],
                ],
            )
        ],
        docx_prose=[
            "Densities in the blend record are at 20 °C (blending temperature); the "
            "certificate value at 15 °C is in the qualification report."
        ],
        additives=[
            ("IceBar DG", "Fuel system icing inhibitor (FSII)", "0.12 % v/v"),
            ("StatGuard 450", "Static dissipator (SDA)", "1.0 mg/L"),
        ],
        log_special=[
            {
                "Sample ID": "S-ME-0877",
                "Tank": "T-2",
                "Free water (ppm)": "36",
                "Remarks": "Free water 36 ppm above 30 ppm limit -- tank T-2 drained, resample "
                "S-ME-0878 = 16 ppm",
            },
            {
                "Sample ID": "S-ME-0878",
                "Tank": "T-2",
                "Free water (ppm)": "16",
                "Remarks": "Resample after drain -- passed",
            },
            {
                "Sample ID": "S-ME-3021",
                "Tank": "T-4",
                "Free water (ppm)": "44",
                "Remarks": "Free water 44 ppm above 30 ppm limit -- tank T-4 drained, resample "
                "S-ME-3022 = 18 ppm",
            },
            {
                "Sample ID": "S-ME-3022",
                "Tank": "T-4",
                "Free water (ppm)": "18",
                "Remarks": "Resample after drain -- passed",
            },
        ],
        questions=[
            Question(
                "fuel-d4-q1",
                "clear",
                "pptx",
                "What total sulfur content was reported for batch ME-5521?",
                "0.11 % m/m.",
                ["0.11"],
                "It's on the qualification review slides.",
            ),
            Question(
                "fuel-d4-q2",
                "clear",
                "xlsx",
                "Which sample in the ME-5521 tank sampling log had the highest free water "
                "reading, and what was it?",
                "Sample S-ME-3021 (tank T-4) at 44 ppm, above the 30 ppm limit; the tank was "
                "drained and resample S-ME-3022 read 18 ppm.",
                ["S-ME-3021", "44"],
                "Look at the samples flagged in the remarks column of the tank log.",
            ),
            Question(
                "fuel-d4-q3",
                "ambiguous",
                "multi",
                "What is the density of batch ME-5521?",
                "812.6 kg/m³ at 15 °C (the certificate value the spec limits). The blend "
                "record also gives 808.9 kg/m³ for the finished blend at 20 °C.",
                ["812.6"],
                "At 15 °C, the way the spec defines it.",
            ),
            Question(
                "fuel-d4-q4",
                "no_answer",
                "multi",
                "What particulate contamination (mg/L) was measured for batch ME-5521?",
                "No particulate contamination result is reported for ME-5521.",
                [],
                "If it isn't in the documents, say so.",
                absent_terms=["particulate"],
            ),
            Question(
                "fuel-d4-q5",
                "complex",
                "multi",
                "Is the icing inhibitor used in batch ME-5521 an approved additive, and is "
                "its concentration within the approved range?",
                "Yes. The batch uses IceBar DG at 0.12 % v/v; the Varden additive register "
                "lists IceBar DG as Approved for 0.10 to 0.15 % v/v, so 0.12 is within range.",
                ["IceBar DG", "0.12", "0.10", "0.15"],
                "The additive is in the supplier declaration; the limit is in the additive "
                "register.",
                _SPEC_BOTH,
            ),
            Question(
                "fuel-d4-q6",
                "needs_human",
                "xlsx",
                "Did the ME-5521 delivery to our station pass its receipt checks?",
                "Not at first: at tank T-4, sample S-ME-3021 read 44 ppm free water, above "
                "the 30 ppm limit. The tank was drained and resample S-ME-3022 read 18 ppm, "
                "which passed.",
                ["S-ME-3021", "44", "18"],
                "Our station is the Rosvik tank farm, tank T-4.",
            ),
        ],
    ),
    Dossier(
        field="fuel",
        folder="dossier-5",
        code="PA-118",
        supplier="Pellerin Aviation Fuels",
        product="Aviation turbine fuel, kerosene type",
        site="Vauclin refinery",
        sampled="2025-06-23",
        tested="2025-06-24",
        values={
            "appearance": "Clear and bright",
            "density": "808.0",
            "d10": "166.3",
            "fbp": "249.8",
            "flash": "41.0",
            "freezing": "-50.6",
            "visc": "3.950",
            "acidity": "0.009",
            "sulfur": "0.05",
            "mercaptan": "0.0006",
            "aromatics": "16.4",
            "naph": "0.88",
            "smoke": "28.0",
            "nhc": "43.30",
            "jftot_rating": "3",
            "jftot_dp": "4",
            "msep": "84",
            "conductivity": "640",
            "free_water": "11",
        },
        pdf_table=[
            "appearance",
            "density",
            "d10",
            "fbp",
            "flash",
            "freezing",
            "visc",
            "acidity",
            "sulfur",
            "mercaptan",
            "aromatics",
            "naph",
            "smoke",
            "nhc",
            "jftot_rating",
            "jftot_dp",
            "msep",
            "conductivity",
            "free_water",
        ],
        see_certificate=["jftot_rating", "jftot_dp"],
        pdf_prose=[
            "Electrical conductivity in the results table was measured at the refinery at "
            "22 °C, before the batch was shipped."
        ],
        pptx_rows=[("Electrical conductivity at point of delivery", "455 pS/m")],
        scan_lab="Vauclin Independent Laboratory",
        scan_rows=["jftot_rating", "jftot_dp", "smoke"],
        additives=[
            ("Conductex 9", "Static dissipator (SDA)", "2.1 mg/L"),
            ("AeroShield AO-7", "Antioxidant", "18 mg/L"),
        ],
        history=[["PA-104", "2025-05-02", "806.5", "40.5", "-50.0"]],
        questions=[
            Question(
                "fuel-d5-q1",
                "clear",
                "pdf_table",
                "What total acidity was reported for batch PA-118?",
                "0.009 mg KOH/g.",
                ["0.009"],
                "It's in the report's results table.",
            ),
            Question(
                "fuel-d5-q2",
                "clear",
                "image",
                "What JFTOT tube deposit rating was reported for batch PA-118?",
                "A tube deposit rating of 3 (filter pressure differential 4 mmHg), from the "
                "Vauclin Independent Laboratory certificate.",
                ["3"],
                "It's on the scanned Vauclin certificate.",
            ),
            Question(
                "fuel-d5-q3",
                "ambiguous",
                "multi",
                "What is the electrical conductivity of batch PA-118?",
                "455 pS/m at point of delivery, which is where the 50 to 600 pS/m limit "
                "applies, so it passes. The refinery measured 640 pS/m at 22 °C before "
                "shipment.",
                ["455"],
                "At the point of delivery, which is where the spec applies.",
            ),
            Question(
                "fuel-d5-q4",
                "no_answer",
                "multi",
                "What existent gum value was reported for batch PA-118?",
                "Existent gum is not reported in the PA-118 documents.",
                [],
                "If it's not reported, say so.",
                absent_terms=["gum"],
            ),
            Question(
                "fuel-d5-q5",
                "complex",
                "multi",
                "Is the static dissipator additive in batch PA-118 acceptable under the "
                "Varden additive register?",
                "No. PA-118 uses Conductex 9 at 2.1 mg/L, and the Varden additive register "
                "lists Conductex 9 as Withdrawn (2025-06-30, not to be used in new batches).",
                ["Conductex 9", "Withdrawn"],
                "The additive is in the supplier declaration; check its status in the register.",
                _SPEC_BOTH,
            ),
            Question(
                "fuel-d5-q6",
                "needs_human",
                "image",
                "Is batch PA-118 OK for the trial next month?",
                "No. For the thermal stability requirement, the JFTOT tube deposit rating "
                "must be less than 3, and PA-118's rating is 3, so it fails.",
                ["3"],
                "The trial is a TF-90A ground run and we only care about thermal stability.",
                _SPEC_BOTH,
            ),
        ],
    ),
]

# ---------------------------------------------------------------------------
# Oil dossiers
# ---------------------------------------------------------------------------

OIL_DOSSIERS: list[Dossier] = [
    Dossier(
        field="oil",
        folder="dossier-1",
        code="HL-5C-2207",
        supplier="Halvorsen Lubricants",
        product="Halvorsen HTS-5",
        site="Grimstad blending plant",
        sampled="2025-01-14",
        tested="2025-01-17",
        values={
            "kv100": "5.12",
            "kv40": "25.6",
            "kvm40": "11,450",
            "pour": "-59",
            "flash": "258",
            "tan": "0.04",
            "evap": "7.8",
            "foam": "10",
            "oxc_kv": "+12.4",
            "oxc_tan": "1.1",
            "fkm": "14.2",
            "metals": "less than 1",
            "sediment": "3",
        },
        pdf_table=[
            "kv100",
            "pour",
            "flash",
            "tan",
            "evap",
            "foam",
            "oxc_kv",
            "oxc_tan",
            "fkm",
            "metals",
            "sediment",
        ],
        see_certificate=["fkm"],
        docx_tables=[
            DocTable(
                "Low and mid temperature viscosity",
                ["Test", "Method", "Result"],
                [["Kinematic viscosity at 40 °C", "ASTM D445", "25.6 mm²/s"]],
            )
        ],
        pptx_rows=[("Kinematic viscosity at -40 °C", "11,450 mm²/s")],
        scan_lab="Nyberg Tribology Laboratory",
        scan_rows=["fkm", "foam", "tan"],
        log_special=[
            {
                "ESN": "90B-4417",
                "Sampling point": "Tank",
                "Oil hours": "612",
                "Ag (ppm)": "1.7",
                "Remarks": "Elevated Ag -- compare with condition monitoring limits",
            },
        ],
        questions=[
            Question(
                "oil-d1-q1",
                "clear",
                "pdf_table",
                "What kinematic viscosity at 100 °C was measured for oil lot HL-5C-2207?",
                "5.12 mm²/s.",
                ["5.12"],
                "It's in the lot report's results table.",
            ),
            Question(
                "oil-d1-q2",
                "clear",
                "image",
                "What fluoroelastomer (FKM) swell did oil lot HL-5C-2207 show?",
                "14.2 %, from the Nyberg Tribology Laboratory certificate.",
                ["14.2"],
                "It's on the scanned Nyberg certificate.",
            ),
            Question(
                "oil-d1-q3",
                "ambiguous",
                "multi",
                "What is the viscosity of oil lot HL-5C-2207?",
                "Three viscosities are reported: 5.12 mm²/s at 100 °C, 25.6 mm²/s at 40 °C "
                "and 11,450 mm²/s at -40 °C.",
                ["25.6"],
                "I mean the viscosity at 40 °C.",
            ),
            Question(
                "oil-d1-q4",
                "no_answer",
                "multi",
                "What shear stability result was reported for oil lot HL-5C-2207?",
                "No shear stability result is reported for HL-5C-2207.",
                [],
                "If it isn't there, say so.",
                absent_terms=["shear"],
            ),
            Question(
                "oil-d1-q5",
                "complex",
                "xlsx",
                "For engine ESN 90B-4417, what silver (Ag) reading was recorded at 612 oil "
                "hours, and how does it compare with the condition monitoring limits for its "
                "variant and sampling point?",
                "1.7 ppm Ag in the tank sample at 612 oil hours. ESN 90B-4417 is a TF-90B; "
                "for TF-90B, tank sampling point, 300-899 oil-hour band, the Ag caution "
                "limit is 1.0 ppm and the alarm limit is 1.5 ppm, so the reading exceeds "
                "the alarm limit.",
                ["1.7", "1.5"],
                "The reading is in the oil analysis programme; the limits are in the "
                "condition monitoring limits workbook.",
                _SPEC_BOTH,
            ),
            Question(
                "oil-d1-q6",
                "needs_human",
                "image",
                "Is oil lot HL-5C-2207 approved for use on our engines?",
                "No, not for a TF-90C fleet: the TF-90 approved oils list shows Halvorsen "
                "HTS-5 as Not approved for TF-90C (cold-start qualification pending), even "
                "though the lot's new-oil properties pass. It is approved for TF-90A and "
                "TF-90B.",
                ["Not approved"],
                "We fly the TF-90C variant.",
                _SPEC_BOTH,
            ),
        ],
    ),
    Dossier(
        field="oil",
        folder="dossier-2",
        code="BW-T5-0315",
        supplier="Brightwater Chemical",
        product="Brightwater T5",
        site="Leith blending plant",
        sampled="2025-03-15",
        tested="2025-03-19",
        values={
            "kv100": "5.46",
            "kv40": "26.9",
            "kvm40": "12,880",
            "pour": "-56",
            "flash": "252",
            "tan": "0.06",
            "evap": "9.1",
            "foam": "15",
            "oxc_kv": "+27.5",
            "oxc_tan": "1.4",
            "fkm": "21.0",
            "metals": "less than 1",
            "sediment": "4",
        },
        pdf_table=["kv100", "kv40", "kvm40", "flash", "tan", "evap", "fkm", "metals", "sediment"],
        docx_tables=[
            DocTable(
                "Oxidation-corrosion stability (72 h / 218 °C)",
                ["Parameter", "Result", "Note"],
                [
                    ["Viscosity change at 40 °C", "+27.5 %", "after test"],
                    ["TAN change", "+1.4 mg KOH/g", "after test"],
                ],
            )
        ],
        docx_prose=["The new-oil total acid number before ageing is 0.06 mg KOH/g."],
        pptx_rows=[("Pour point", "-56 °C")],
        scan_lab="Calloway Lubricant Testing",
        scan_rows=["foam", "tan", "pour"],
        questions=[
            Question(
                "oil-d2-q1",
                "clear",
                "pptx",
                "What pour point was reported for oil lot BW-T5-0315?",
                "-56 °C.",
                ["-56"],
                "It's on the qualification review slides.",
            ),
            Question(
                "oil-d2-q2",
                "clear",
                "pdf_table",
                "What kinematic viscosity at 100 °C was measured for oil lot BW-T5-0315?",
                "5.46 mm²/s.",
                ["5.46"],
                "It's in the lot report's results table.",
            ),
            Question(
                "oil-d2-q3",
                "ambiguous",
                "docx",
                "What is the TAN of oil lot BW-T5-0315?",
                "The new-oil total acid number is 0.06 mg KOH/g; after the 72 h "
                "oxidation-corrosion test the TAN increased by 1.4 mg KOH/g.",
                ["0.06"],
                "I mean the new oil, before any ageing test.",
            ),
            Question(
                "oil-d2-q4",
                "no_answer",
                "multi",
                "What bearing-rig coking (deposit) rating was reported for oil lot BW-T5-0315?",
                "No coking or bearing deposit rating is reported for BW-T5-0315.",
                [],
                "If it isn't reported, say so.",
                absent_terms=["coking", "deposit rating"],
            ),
            Question(
                "oil-d2-q5",
                "complex",
                "multi",
                "Which VAE-LS-305 Rev C requirements does oil lot BW-T5-0315 fail?",
                "Two: kinematic viscosity at 100 °C is 5.46 mm²/s, above the 4.90 to 5.40 "
                "range; and the oxidation-corrosion viscosity change is +27.5 %, outside "
                "the -5 to +25 % range.",
                ["5.46", "5.40", "27.5", "25"],
                "The oxidation results are in the supplier declaration.",
                _SPEC_BOTH,
            ),
            Question(
                "oil-d2-q6",
                "needs_human",
                "pdf_table",
                "Should we keep using oil lot BW-T5-0315 on the engines in our hangar?",
                "No: on the new-oil viscosity requirement, kinematic viscosity at 100 °C is "
                "5.46 mm²/s, above the 5.40 maximum of VAE-LS-305 Rev C.",
                ["5.46", "5.40"],
                "We only have TF-90A engines and we only care about the new-oil viscosity at "
                "100 °C requirement.",
                _SPEC_BOTH,
            ),
        ],
    ),
    Dossier(
        field="oil",
        folder="dossier-3",
        code="SS-880",
        supplier="Severn Synthetics",
        product="Severn S-5 Ultra",
        site="Avonmouth plant",
        sampled="2025-04-08",
        tested="2025-04-10",
        values={
            "kv100": "5.03",
            "kv40": "24.1",
            "kvm40": "12,310",
            "pour": "-60",
            "flash": "482 °F",
            "tan": "0.12",
            "evap": "10.4",
            "foam": "5",
            "oxc_kv": "+9.8",
            "oxc_tan": "0.9",
            "fkm": "11.5",
            "metals": "less than 1",
        },
        pdf_table=[
            "kv100",
            "kv40",
            "kvm40",
            "pour",
            "tan",
            "foam",
            "oxc_kv",
            "oxc_tan",
            "fkm",
            "metals",
        ],
        see_certificate=["tan"],
        pdf_prose=[
            "Evaporation loss after 6.5 h at 204 °C was 10.4 % m/m; the supplier notes "
            "this is higher than its previous lots."
        ],
        docx_tables=[
            DocTable(
                "Flash point",
                ["Test", "Method", "Result"],
                [["Flash point (Cleveland open cup)", "ASTM D92", "482 °F"]],
            )
        ],
        pptx_rows=[("Flash point (Pensky-Martens closed cup, informative)", "236 °C")],
        scan_lab="Thornbury Oil Analysis",
        scan_rows=["tan", "kv100", "foam"],
        log_special=[
            {
                "ESN": "90A-2051",
                "Sampling point": "Tank",
                "Oil hours": "1140",
                "Fe (ppm)": "3.4",
                "Date": "2025-10-15",  # = sampled + 1140 h // 6, like every generated row
                "Remarks": "Routine",
            },
        ],
        questions=[
            Question(
                "oil-d3-q1",
                "clear",
                "pdf_table",
                "What kinematic viscosity at -40 °C was reported for oil lot SS-880?",
                "12,310 mm²/s.",
                ["12310"],
                "It's in the lot report's results table.",
            ),
            Question(
                "oil-d3-q2",
                "clear",
                "image",
                "What total acid number did the certificate of analysis give for oil lot SS-880?",
                "0.12 mg KOH/g, from the Thornbury Oil Analysis certificate.",
                ["0.12"],
                "It's on the scanned Thornbury certificate.",
            ),
            Question(
                "oil-d3-q3",
                "ambiguous",
                "multi",
                "What is the flash point of oil lot SS-880?",
                "The Cleveland open cup flash point is 482 °F, which is 250 °C (the method "
                "the spec uses, min 246 °C, so it passes). An informative Pensky-Martens "
                "closed cup value of 236 °C is also given.",
                ["250"],
                "The open-cup value the spec uses, in °C.",
                derived_from={"250": "482 °F"},
            ),
            Question(
                "oil-d3-q4",
                "no_answer",
                "multi",
                "What sediment content was reported for oil lot SS-880?",
                "Sediment is not reported for SS-880.",
                [],
                "If it's not reported, say so.",
                absent_terms=["sediment"],
            ),
            Question(
                "oil-d3-q5",
                "complex",
                "multi",
                "Does oil lot SS-880 meet the flash point and evaporation loss requirements "
                "of VAE-LS-305 Rev C?",
                "Flash point passes: 482 °F is 250 °C by Cleveland open cup, above the "
                "246 °C minimum. Evaporation loss fails: 10.4 % m/m is above the 10.0 % "
                "maximum.",
                ["250", "246", "10.4", "10.0"],
                "The open-cup flash point is in the supplier declaration, in °F.",
                _SPEC_BOTH,
                derived_from={"250": "482 °F"},
            ),
            Question(
                "oil-d3-q6",
                "needs_human",
                "xlsx",
                "What is the latest iron reading on our engine?",
                "For ESN 90A-2051 the latest sample, at 1,140 oil hours on 2025-10-15, read "
                "3.4 ppm Fe.",
                ["3.4", "1140"],
                "Our engine is ESN 90A-2051.",
            ),
        ],
    ),
    Dossier(
        field="oil",
        folder="dossier-4",
        code="KO-4410",
        supplier="Kestrel Oils",
        product="Kestrel K-HTS",
        site="Hamble plant",
        sampled="2025-05-06",
        tested="2025-05-08",
        values={
            "kv100": "5.21",
            "kv40": "25.0",
            "kvm40": "11,980",
            "pour": "-57",
            "flash": "255",
            "tan": "0.05",
            "evap": "8.6",
            "foam": "12",
            "oxc_kv": "+14.0",
            "oxc_tan": "1.6",
            "fkm": "16.8",
            "metals": "less than 1",
            "sediment": "2",
        },
        pdf_table=[
            "kv100",
            "kv40",
            "kvm40",
            "pour",
            "flash",
            "foam",
            "oxc_kv",
            "oxc_tan",
            "fkm",
            "metals",
            "sediment",
        ],
        docx_tables=[
            DocTable(
                "Volatility",
                ["Test", "Method", "Result"],
                [["Evaporation loss, 6.5 h at 204 °C", "ASTM D972", "8.6 % m/m"]],
            )
        ],
        docx_prose=[
            "Kestrel recommends an oil change interval of 1,000 hours for K-HTS in "
            "general turbine service; engine-manufacturer intervals take precedence."
        ],
        scan_lab="Solent Fluids Laboratory",
        scan_rows=["tan", "pour", "kv100"],
        log_special=[
            {
                "ESN": "90C-7720",
                "Sampling point": "Scavenge AGB",
                "Oil hours": "488",
                "Fe (ppm)": "5.6",
                "Remarks": "Fe step change vs previous sample -- resample requested",
            },
            {
                "ESN": "90C-7720",
                "Sampling point": "Scavenge AGB",
                "Oil hours": "497",
                "Fe (ppm)": "5.4",
                "Remarks": "Resample after Fe step change",
            },
        ],
        questions=[
            Question(
                "oil-d4-q1",
                "clear",
                "docx",
                "What evaporation loss was reported for oil lot KO-4410?",
                "8.6 % m/m (6.5 h at 204 °C).",
                ["8.6"],
                "It's in the supplier technical declaration.",
            ),
            Question(
                "oil-d4-q2",
                "clear",
                "xlsx",
                "Which sample in the KO-4410 oil analysis programme was marked for a resample "
                "because of an iron step change, and on which engine?",
                # The sample ID is assigned by row position at build time
                # (build.py); OA-KO-2525 is what the built workbook holds. It
                # was missing here, so answers naming it were marked wrong.
                "Sample OA-KO-2525: the scavenge AGB sample on engine ESN 90C-7720 at 488 oil "
                "hours, reading 5.6 ppm Fe; the resample (OA-KO-2526) at 497 hours read 5.4 ppm. "
                "Naming either the sample ID or the 488-hour sample, with the engine, answers "
                "the question.",
                ["OA-KO-2525", "90C-7720"],
                "Look at the remarks column of the oil analysis programme.",
            ),
            Question(
                "oil-d4-q3",
                "ambiguous",
                "multi",
                "What is the oil change interval for Kestrel K-HTS?",
                "It depends on the source: Varden's TF-90 lubrication briefing sets 1,200 "
                "hours for TF-90A/TF-90B and 900 hours for TF-90C; Kestrel itself recommends "
                "1,000 hours for general turbine service, but engine-manufacturer intervals "
                "take precedence.",
                ["900"],
                "The Varden interval, for the TF-90C.",
                _SPEC_BOTH,
            ),
            Question(
                "oil-d4-q4",
                "no_answer",
                "multi",
                "What density was reported for oil lot KO-4410?",
                "No density is reported for KO-4410.",
                [],
                "If it isn't in the documents, say so.",
                absent_terms=["density"],
            ),
            Question(
                "oil-d4-q5",
                "complex",
                "multi",
                "Does the iron reading for engine ESN 90C-7720 at 488 oil hours exceed the "
                "caution or the alarm limit for its variant and sampling point?",
                "It exceeds the caution limit but not the alarm limit: 5.6 ppm Fe at the "
                "scavenge AGB sampling point; for TF-90C, scavenge AGB, 300-899 oil-hour "
                "band, caution is 4.0 ppm and alarm is 6.0 ppm.",
                ["5.6", "4.0", "6.0"],
                "The engine variant is the ESN prefix; limits are in the condition "
                "monitoring workbook.",
                _SPEC_BOTH,
            ),
            Question(
                "oil-d4-q6",
                "needs_human",
                "image",
                "Can oil lot KO-4410 be used on our fleet?",
                "Yes for a TF-90A fleet: Kestrel K-HTS is Approved for TF-90A on the TF-90 "
                "approved oils list, and the lot's reported new-oil properties meet "
                "VAE-LS-305 Rev C.",
                ["Approved"],
                "Our fleet is all TF-90A.",
                _SPEC_BOTH,
            ),
        ],
    ),
    Dossier(
        field="oil",
        folder="dossier-5",
        code="AF-0619",
        supplier="Arden Fluid Systems",
        product="Arden AeroLube 5",
        site="Kilbride plant",
        sampled="2025-06-03",
        tested="2025-06-06",
        values={
            "kv100": "5.31",
            "kv40": "25.9",
            "kvm40": "12,050",
            "pour": "-55",
            "flash": "261",
            "tan": "0.07",
            "evap": "9.4",
            "foam": "20",
            "oxc_kv": "+18.2",
            "oxc_tan": "2.2",
            "fkm": "27.0",
            "metals": "less than 1",
            "sediment": "5",
        },
        pdf_table=[
            "kv100",
            "kv40",
            "kvm40",
            "flash",
            "tan",
            "evap",
            "oxc_kv",
            "oxc_tan",
            "metals",
            "sediment",
        ],
        docx_tables=[
            DocTable(
                "Foaming",
                ["Test", "Method", "Result"],
                [["Foaming tendency, sequence I", "ASTM D892", "20 mL"]],
            )
        ],
        pptx_rows=[("Elastomer compatibility, FKM swell", "27.0 %")],
        scan_lab="Clydebank Analytical",
        scan_rows=["pour", "kv100", "tan"],
        questions=[
            Question(
                "oil-d5-q1",
                "clear",
                "pdf_table",
                "What Cleveland open cup flash point was reported for oil lot AF-0619?",
                "261 °C.",
                ["261"],
                "It's in the lot report's results table.",
            ),
            Question(
                "oil-d5-q2",
                "clear",
                "pptx",
                "What FKM elastomer swell was measured for oil lot AF-0619?",
                "27.0 %.",
                ["27.0"],
                "It's on the qualification review slides.",
            ),
            Question(
                "oil-d5-q3",
                "ambiguous",
                "multi",
                "Does oil lot AF-0619 pass the elastomer compatibility requirement?",
                "Against the current VAE-LS-305 Rev C it fails: FKM swell is 27.0 %, outside "
                "the 5 to 25 % range. It would have passed the superseded Rev B (5 to 30 %).",
                ["27.0", "25"],
                "Against the current revision of the spec.",
                _SPEC_BOTH,
            ),
            Question(
                "oil-d5-q4",
                "no_answer",
                "multi",
                "What price per litre did Arden quote for oil lot AF-0619?",
                "No price is given in the AF-0619 documents.",
                [],
                "If it's not in the documents, say so.",
                absent_terms=["price", "per litre", "€", "$"],
            ),
            Question(
                "oil-d5-q5",
                "complex",
                "multi",
                "Can oil lot AF-0619 be used in service on TF-90 engines today?",
                "No. Arden AeroLube 5 is Under evaluation on the TF-90 approved oils list "
                "(not for service use), and the lot also fails the Rev C elastomer "
                "requirement (FKM swell 27.0 % against 5 to 25 %).",
                ["Under evaluation", "27.0"],
                "Check the approved oils list in the reference documents.",
                _SPEC_BOTH,
            ),
            Question(
                "oil-d5-q6",
                "needs_human",
                "docx",
                "Did oil lot AF-0619 pass the test the customer complained about?",
                "Yes. The complaint was about foaming: the sequence I foaming tendency is "
                "20 mL, within the 25 mL maximum.",
                ["20"],
                "The complaint was about foaming.",
                _SPEC_BOTH,
            ),
        ],
    ),
]

ALL_DOSSIERS: list[Dossier] = [*FUEL_DOSSIERS, *OIL_DOSSIERS]


def all_questions() -> list[tuple[Dossier, Question]]:
    return [(d, q) for d in ALL_DOSSIERS for q in d.questions]
