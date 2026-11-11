"""Realistic boilerplate prose, so each designed value is buried in a long
document rather than sitting alone in a two-paragraph file.

Paragraphs are assembled from a sentence pool, picked by a seeded RNG, so the
corpus is identical on every build. The pools deliberately contain NO
property values, and none of any dossier's `absent_terms` (spec.py) --
filler that mentioned, say, "lubricity" would quietly give a "no answer"
question an answer. The dataset audit re-checks this against the files, so
a slip here fails the build instead of skewing results.
"""

from __future__ import annotations

import random

_FUEL_SENTENCES = [
    "Samples were drawn by trained terminal staff using the approved all-level sampling "
    "procedure and transferred into clean, epoxy-lined containers.",
    "Each sample container was sealed, labelled with the batch reference and sampling point, "
    "and logged in the chain-of-custody register before leaving site.",
    "The receiving tank was inspected internally before filling and found free of standing "
    "water and visible solid contaminants.",
    "Filtration on the transfer line uses micronic filters followed by filter-water separators, "
    "with differential pressure recorded at every shift change.",
    "Hoses and couplings used for the transfer were pressure-tested within their validity "
    "period and bonded to earth before connection.",
    "All personnel involved in product handling hold current competence records for "
    "aviation fuel quality control.",
    "Tank floating suction arrangements were checked for free movement and correct "
    "indication prior to the transfer.",
    "The batch was allowed to settle for the minimum settling period before release sampling "
    "was carried out.",
    "Visual checks were performed at each change of custody and recorded together with the "
    "product temperature.",
    "Any deviation from the sampling plan is raised as a non-conformance and reviewed by the "
    "quality manager before release.",
    "The laboratory participates in an inter-laboratory correlation scheme and its results "
    "for the last four rounds were satisfactory.",
    "Calibration certificates for the laboratory instruments were current at the time of "
    "testing and are retained in the laboratory quality file.",
    "Retained samples are kept for a minimum of ninety days in a dark, temperature-controlled "
    "store.",
    "Product movements between tanks were documented in the stock control system with "
    "opening and closing dips.",
    "Water drain-offs from tank sumps were performed daily and the results entered in the "
    "tank sampling log.",
    "The refinery operates a management system certified to an international quality "
    "standard, audited annually by an external body.",
    "Line flushing was carried out with on-specification product before the batch was "
    "routed to the receiving tank.",
    "Pipeline interfaces were cut using density and colour observations at the receiving manifold.",
    "No contamination incidents were recorded during the production, storage or transfer of "
    "the batch.",
    "Documentation for the batch, including release certificates and transfer notes, is "
    "archived for at least five years.",
    "Electrical bonding and static precautions were applied throughout the loading operation.",
    "Road and rail transfers, where used, were carried out in dedicated compartments with "
    "documented previous-cargo checks.",
    "The tank farm is protected by bunding, leak detection and a fire suppression system "
    "inspected at defined intervals.",
    "Microbiological growth monitoring is performed monthly on tank bottom samples using a "
    "culture-based test kit.",
    "Results were reviewed by the shift chemist and countersigned by the laboratory "
    "supervisor before the certificate was issued.",
    "Where a result was close to a limit, the test was repeated and both values were "
    "recorded in the laboratory information system.",
    "The quality manager verified that the certificate references match the batch and the "
    "tank from which the release sample was taken.",
    "Operators confirmed that no tank was used for any non-aviation product during the "
    "previous twelve months.",
    "The supplier's quality agreement with Varden requires notification of any process change "
    "affecting product composition.",
    "Training records for the sampling team were audited during the last supplier "
    "surveillance visit with no findings.",
    "Temperature during storage remained within the normal ambient range and no tank heating "
    "was used.",
    "Receipt testing at the airport depot follows the depot's own procedures and is reported "
    "separately where applicable.",
    "The batch was blended from refinery streams in a single operation and was not "
    "re-blended after certification.",
    "Ullage and gauging equipment was verified against a reference tape during the last "
    "maintenance campaign.",
    "Sampling points are fitted with dedicated valves and are flushed before each sample is drawn.",
    "The certificate of quality is issued only after all required tests are complete and reviewed.",
]

_OIL_SENTENCES = [
    "The lot was blended in a dedicated stainless steel vessel reserved for aviation turbine oils.",
    "Base stock and additive package receipts were verified against the approved formulation "
    "record before charging.",
    "Blending temperature and agitation time followed the approved manufacturing instruction "
    "for this product.",
    "Filling lines were flushed with product from the same lot before containers were filled.",
    "Containers were filled under a nitrogen blanket and sealed with tamper-evident closures.",
    "Each container is marked with the product name, lot number and date of manufacture.",
    "Retained samples of the lot are kept for the full shelf life plus twelve months.",
    "The laboratory performing the release tests is accredited for the methods listed in this "
    "report.",
    "Instrument calibrations were current at the time of testing and traceable to national "
    "standards.",
    "Results were reviewed and approved by the laboratory manager before release of the lot.",
    "The formulation has not changed since the product's qualification and no change "
    "notification is pending.",
    "Storage at the plant is in a heated, dry warehouse away from direct sunlight.",
    "Any container found damaged at dispatch is quarantined and excluded from the lot.",
    "The supplier operates a quality management system certified to an international "
    "aerospace quality standard.",
    "Transport to the operator's stores was by enclosed vehicle with temperature logging.",
    "Mixing with other oil brands in service is discouraged and should follow the engine "
    "manufacturer's guidance.",
    "Oil samples from engines are taken within fifteen minutes of shutdown to ensure "
    "representative wear-metal readings.",
    "Sample bottles must be clean, dry and filled to the indicated level, then labelled with "
    "the engine serial number and oil hours.",
    "Spectrometric analysis is performed by rotating disc electrode or inductively coupled "
    "plasma, depending on the laboratory.",
    "A single high reading is confirmed by a resample before maintenance action is taken.",
    "Trend analysis compares each reading with the engine's own history as well as with "
    "fixed limits.",
    "Oil consumption is monitored alongside wear metals, since dilution by top-up can mask a "
    "rising trend.",
    "Chip detector findings are recorded together with the oil analysis result for the same date.",
    "The operator's engineering team reviews the programme results weekly.",
    "Out-of-limit results are communicated to the operator by the laboratory within one "
    "working day.",
    "The oil analysis programme covers every engine in the operator's fleet that uses this "
    "product.",
    "Engine serial numbers in the programme begin with the variant designation, for example "
    "90B-xxxx is a TF-90B engine.",
    "Sampling points include the oil tank and the scavenge lines of the bearing chambers and "
    "gearboxes.",
    "Laboratory turnaround time for routine samples is normally two working days.",
    "The product data sheet and safety data sheet are supplied with every delivery.",
    "Oil top-ups must use the same approved product wherever practicable.",
    "Complaints and in-service findings are handled through the supplier's corrective action "
    "process.",
    "Shelf life is thirty-six months from the date of manufacture in unopened containers.",
    "The plant's last customer audit closed with two minor observations, both now resolved.",
    "Records of manufacture are retained for ten years.",
]

FUEL_SECTIONS = [
    "Scope and purpose",
    "Production and blending",
    "Sampling and chain of custody",
    "Storage and tank management",
    "Transfer and filtration",
    "Laboratory and test programme",
    "Quality system and training",
    "Deviations and non-conformances",
    "Distribution",
    "Records and retention",
    "Safety and environment",
    "Supplier surveillance",
]

OIL_SECTIONS = [
    "Scope and purpose",
    "Formulation and manufacture",
    "Filling and packaging",
    "Laboratory and test programme",
    "Storage and shelf life",
    "Transport",
    "In-service monitoring programme",
    "Quality system",
    "Corrective actions",
    "Records and retention",
]


def paragraphs(field: str, rng: random.Random, count: int) -> list[str]:
    pool = _FUEL_SENTENCES if field == "fuel" else _OIL_SENTENCES
    return [" ".join(rng.sample(pool, rng.randint(4, 6))) for _ in range(count)]


def section_titles(field: str) -> list[str]:
    return FUEL_SECTIONS if field == "fuel" else OIL_SECTIONS
