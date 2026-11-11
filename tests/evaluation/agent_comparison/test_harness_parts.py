from multimodal_rag.evaluation.agent_comparison.dataset.spec import ALL_DOSSIERS, all_questions
from multimodal_rag.evaluation.agent_comparison.facts import contains_fact, fact_recall
from multimodal_rag.evaluation.agent_comparison.human import SimulatedHuman
from multimodal_rag.evaluation.agent_comparison.report import code_lines

_NOTE = {"what_i_searched": "a", "what_i_found": "b", "why_not_enough": "c",
         "question_for_human": "d"}


def test_numbers_match_whole_values_only() -> None:
    assert contains_fact("rating of 3 (fail)", "3")
    assert not contains_fact("0.35 and 300", "3")
    assert contains_fact("freezing point −51.2 °C", "-51.2")  # unicode minus
    assert not contains_fact("-51.25", "-51.2")
    assert not contains_fact("pour point -56 °C", "56")
    assert contains_fact("12,310 mm²/s", "12310")


def test_fact_recall_is_a_fraction_and_none_when_nothing_to_check() -> None:
    assert fact_recall("41 and S-CP-1187", ["S-CP-1187", "41", "37"]) == 2 / 3
    assert fact_recall(None, ["1"]) == 0.0
    assert fact_recall("anything", []) is None


def test_simulated_human_redirects_once_then_skips() -> None:
    human = SimulatedHuman({"q1": "We fly the TF-90C."})

    first = human.ask("q1", "?", _NOTE)  # type: ignore[arg-type]
    second = human.ask("q1", "?", _NOTE)  # type: ignore[arg-type]

    assert (first.action, first.text) == ("reformulate", "We fly the TF-90C.")
    assert second.action == "skip"
    assert [r["action"] for r in human.as_dicts()] == ["reformulate", "skip"]


def test_dataset_shape_is_twelve_folders_and_sixty_questions_with_unique_ids() -> None:
    assert len(ALL_DOSSIERS) == 10  # + 2 reference folders = 12
    ids = [q.id for _, q in all_questions()]
    assert len(ids) == 60 and len(set(ids)) == 60
    for d in ALL_DOSSIERS:
        assert sorted(q.category for q in d.questions) == sorted(
            ["clear", "clear", "ambiguous", "no_answer", "complex", "needs_human"])


def test_code_lines_skips_docstrings_comments_and_blanks(tmp_path: object) -> None:
    assert code_lines(["usage_meter.py"]) < len(
        (code_lines.__globals__["_SRC"] / "usage_meter.py").read_text().splitlines())
