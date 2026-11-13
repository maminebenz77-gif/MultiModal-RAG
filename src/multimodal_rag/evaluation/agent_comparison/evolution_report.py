"""Evolution report: every tuning step of every design, as charts and tables.

Reads results/evolution/log.json and writes, next to it:
- evolution_<design>.png: each step's tuning-set correctness (bars: kept steps
  in the accent colour, dropped steps grey) with the confidently-wrong rate
  as a line, so a step that raised accuracy but also risk is visible at once;
- evolution.md: one table per design -- what changed, why, the result, and
  whether it was kept.

Scores come from the temperature-0 judge throughout: steps judged before the
judge was made deterministic were re-scored (tune.py --rescore), and that
re-scored summary is used when present.

    uv run python -m multimodal_rag.evaluation.agent_comparison.evolution_report
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .tune import EVOLUTION, LOG  # noqa: E402

_NAMES = {"langgraph": "A · LangGraph", "pydantic": "B · Pydantic AI", "hybrid": "C · Hybrid"}


def _summary(entry: dict[str, Any]) -> dict[str, Any]:
    return entry.get("summary_rescored") or entry["summary"]


def _chart(design: str, steps: list[dict[str, Any]]) -> None:
    labels = [s["name"].split("-", 1)[0] for s in steps]
    acc = [100 * _summary(s)["correctness"] for s in steps]
    risk = [100 * _summary(s)["confidently_wrong"] for s in steps]
    colours = ["#2f6fdf" if s.get("decision", "kept") == "kept" else "#c4c4c4" for s in steps]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    bars = ax.bar(labels, acc, color=colours, width=0.62)
    for b, v in zip(bars, acc, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=8)
    ax.plot(labels, risk, color="#b3261e", marker="o", linewidth=1.4, label="confidently wrong")
    ax.axhline(acc[0], color="#777", linestyle="--", linewidth=0.8)
    ax.text(len(labels) - 0.6, acc[0] + 1, "first round", fontsize=7, color="#555", ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of tuning-set answers")
    ax.set_title(
        f"{_NAMES[design]}: correctness per tuning step (blue = kept, grey = dropped)", fontsize=10
    )
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(EVOLUTION / f"evolution_{design}.png")
    plt.close(fig)


def _final_chart(log: list[dict[str, Any]]) -> None:
    """Held-out dossiers, round 1 vs tuned: correctness bars, confidently wrong dots."""
    designs = ["langgraph", "pydantic", "hybrid"]
    get = {(e["design"], e["name"]): e for e in log}
    if not all((d, "FINAL-held-out") in get for d in designs):
        return
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    for i, d in enumerate(designs):
        before = _summary(get[(d, "0-first-round-held-out")])
        after = get[(d, "FINAL-held-out")]["summary"]
        for j, (m, colour) in enumerate([(before, "#c4c4c4"), (after, "#2f6fdf")]):
            x = i * 3 + j
            ax.bar(x, 100 * m["correctness"], color=colour, width=0.9)
            ax.text(
                x,
                100 * m["correctness"] + 1.5,
                f"{100 * m['correctness']:.0f}",
                ha="center",
                fontsize=8,
            )
            ax.plot(x, 100 * m["confidently_wrong"], "o", color="#b3261e")
    ax.set_xticks([0.5, 3.5, 6.5], [_NAMES[d] for d in designs])
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of held-out answers (24 questions x 3)")
    ax.set_title(
        "Held-out dossiers: round 1 (grey) vs tuned (blue); red dots = confidently wrong",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(EVOLUTION / "final_held_out.png")
    plt.close(fig)


def main() -> None:
    log = json.loads(LOG.read_text())
    lines = ["# Tuning evolution (tuning set: 6 dossiers, 36 questions)\n"]
    for design in ("langgraph", "pydantic", "hybrid"):
        # Tuning-set steps only; held-out entries are the final comparison.
        steps = [e for e in log if e["design"] == design and e.get("split", "dev") == "dev"]
        if not steps:
            continue
        _chart(design, steps)
        lines += [
            f"\n## {_NAMES[design]}\n",
            f"![evolution](evolution_{design}.png)\n",
            "| Step | Switches | Correct | Conf. wrong | Wrong decisions | Asked when needed "
            "| $/1,000 q | Decision | Why |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for s in steps:
            m = _summary(s)
            lines.append(
                f"| {s['name']} | {', '.join(s['enhancements']) or '—'}"
                f"{' · T=0' if s.get('temperature') == 0 else ''} | {100 * m['correctness']:.0f}% "
                f"| {100 * m['confidently_wrong']:.0f}% | {100 * m['decision_wrong']:.0f}% "
                f"| {100 * (m['needs_human_asked'] or 0):.0f}% | ${m['cost_per_1000']:.2f} "
                f"| {s.get('decision', '—')} | {s.get('decision_why', s.get('note', ''))} |"
            )
    _final_chart(log)
    (EVOLUTION / "evolution.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {EVOLUTION / 'evolution.md'}")


if __name__ == "__main__":
    main()
