"""Unit tests for ``src.generator``. No real LLM is ever called: tests inject a fake one."""

from __future__ import annotations

import random
from collections import Counter
from unittest.mock import patch

import pytest

from src.generator import (
    BATCH_SIZE,
    QUESTION_BATCH_SCHEMA,
    DifficultyStrategy,
    EasyDifficultyStrategy,
    EasyStrategy,
    ExamGenerator,
    HardDifficultyStrategy,
    HardStrategy,
    MediumDifficultyStrategy,
    MediumStrategy,
    NoQuestionsError,
    get_strategy,
    plan_batch,
)
from src.models import NUM_OPTIONS, Exam, Question, SyllabusTopic
from src.offline_questions import QUESTION_BANK
from src.validator import validate_exam

ALL_STRATEGIES = (EasyDifficultyStrategy, MediumDifficultyStrategy, HardDifficultyStrategy)


def make_llm_question(topic_id: str, n: int, correct_index: int = 0) -> dict:
    """One well-formed question as the LLM would return it."""
    return {
        "topic_id": topic_id,
        "question_text": f"Question {n}?",
        "options": [f"Q{n} option {j}" for j in range(NUM_OPTIONS)],
        "correct_index": correct_index,
        "explanation": f"Option {correct_index} is right because ...",
    }


def correct_answer(question: Question) -> str:
    return question.options[question.correct_index]


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #
def test_strategy_base_class_is_abstract():
    with pytest.raises(TypeError):
        DifficultyStrategy()  # type: ignore[abstract]


@pytest.mark.parametrize("cls", ALL_STRATEGIES)
def test_strategy_instructions_are_non_empty(cls):
    instructions = cls().get_prompt_instructions()
    assert isinstance(instructions, str)
    assert instructions.strip()


def test_strategy_instructions_are_unique():
    instructions = [cls().get_prompt_instructions() for cls in ALL_STRATEGIES]
    assert len(set(instructions)) == len(ALL_STRATEGIES)


@pytest.mark.parametrize(
    ("cls", "keyword"),
    [
        (EasyDifficultyStrategy, "recall"),
        (MediumDifficultyStrategy, "scenario"),
        (HardDifficultyStrategy, "edge cases"),
    ],
)
def test_strategy_instructions_match_their_focus(cls, keyword):
    assert keyword in cls().get_prompt_instructions().lower()


@pytest.mark.parametrize(
    ("name", "cls"),
    [("easy", EasyDifficultyStrategy), ("medium", MediumDifficultyStrategy), ("hard", HardDifficultyStrategy)],
)
def test_get_strategy(name, cls):
    strategy = get_strategy(name)
    assert isinstance(strategy, cls)
    assert strategy.name == name


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        get_strategy("impossible")


def test_legacy_aliases_point_to_new_classes():
    assert EasyStrategy is EasyDifficultyStrategy
    assert MediumStrategy is MediumDifficultyStrategy
    assert HardStrategy is HardDifficultyStrategy


def test_prompt_contains_topics_count_and_instructions(sample_topics):
    strategy = HardDifficultyStrategy()
    prompt = strategy.build_prompt(sample_topics, 3)
    assert "Data Structures" in prompt and "Algorithms" in prompt
    assert 'id="t1"' in prompt and 'id="t2"' in prompt
    assert "exactly 3 questions" in prompt
    assert strategy.get_prompt_instructions() in prompt
    assert "solution" in prompt and "correct_answer" in prompt and "explanation" in prompt
    # The worked solution must be requested before the answer is committed to.
    assert prompt.index('"solution"') < prompt.index('"correct_answer"')


# --------------------------------------------------------------------------- #
# Strategy switching
# --------------------------------------------------------------------------- #
def test_default_strategy_is_medium():
    assert isinstance(ExamGenerator().strategy, MediumDifficultyStrategy)


def test_set_strategy_switches_strategy():
    generator = ExamGenerator(EasyDifficultyStrategy())
    hard = HardDifficultyStrategy()
    generator.set_strategy(hard)
    assert generator.strategy is hard


def test_set_strategy_rejects_non_strategy():
    with pytest.raises(TypeError):
        ExamGenerator().set_strategy("hard")  # type: ignore[arg-type]


def test_prompt_includes_distribution_avoid_list_and_language():
    topics = [SyllabusTopic(id="t1", title="הסתברות"), SyllabusTopic(id="t2", title="סטטיסטיקה")]
    prompt = EasyDifficultyStrategy().build_prompt(topics, 3, {"t1": 2, "t2": 1}, avoid=["Old question?"])
    assert '2 on id="t1"' in prompt and '1 on id="t2"' in prompt
    assert "- Old question?" in prompt
    assert "entirely in Hebrew" in prompt


class FakeLLM:
    """Stands in for ``ask_llm_json``; returns one scripted response per call."""

    def __init__(self, *responses: dict) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.kwargs: list[dict] = []

    def __call__(self, prompt: str, fallback: dict, **kwargs) -> dict:
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        return self.responses.pop(0) if self.responses else fallback


def questions(*items: dict) -> dict:
    return {"questions": list(items)}


def test_switched_strategy_drives_prompt_and_difficulty(sample_topics):
    llm = FakeLLM(questions(make_llm_question("t1", 1)), questions(make_llm_question("t1", 2)))
    generator = ExamGenerator(EasyDifficultyStrategy(), llm=llm)
    assert generator.generate_exam(sample_topics, 1).difficulty == "easy"

    generator.set_strategy(HardDifficultyStrategy())
    exam = generator.generate_exam(sample_topics, 1)

    assert exam.difficulty == "hard"
    assert {q.difficulty for q in exam.questions} == {"hard"}
    assert HardDifficultyStrategy().get_prompt_instructions() in llm.prompts[-1]
    assert EasyDifficultyStrategy().get_prompt_instructions() not in llm.prompts[-1]


# --------------------------------------------------------------------------- #
# generate_exam with a fake LLM
# --------------------------------------------------------------------------- #
def test_generate_exam_builds_valid_exam_from_llm(sample_topics):
    source = [
        make_llm_question("t1", 1, correct_index=2),
        make_llm_question("t2", 2, correct_index=0),
        make_llm_question("t1", 3, correct_index=3),
    ]
    llm = FakeLLM(questions(*source))
    generator = ExamGenerator(MediumDifficultyStrategy(), llm=llm, rng=random.Random(0))

    exam = generator.generate_exam(sample_topics, num_questions=3)

    assert len(llm.prompts) == 1
    assert "exactly 3 questions" in llm.prompts[0]
    assert llm.kwargs[0]["json_schema"] is QUESTION_BATCH_SCHEMA
    assert generator.last_llm_question_count == 3
    assert isinstance(exam, Exam)
    assert exam.difficulty == "medium"
    assert exam.topics == sample_topics
    assert [q.id for q in exam.questions] == ["q1", "q2", "q3"]
    for question, item in zip(exam.questions, source):
        assert isinstance(question, Question)
        assert question.topic_id == item["topic_id"]
        assert question.question_text == item["question_text"]
        assert len(set(question.options)) == NUM_OPTIONS
        # Options may be shuffled, but the correct answer must be preserved.
        assert sorted(question.options) == sorted(item["options"])
        assert correct_answer(question) == item["options"][item["correct_index"]]
        assert question.explanation == item["explanation"]
    assert validate_exam(exam) == (True, [])


def test_solution_first_answer_format_is_accepted(sample_topics):
    item = {
        "topic_id": "t1",
        "question_text": "2 + 2 = ?",
        "solution": "Adding two and two gives four.",
        "correct_answer": "4",
        "wrong_answers": ["3", "5", "22"],
        "explanation": "2 + 2 = 4; 22 concatenates the digits.",
    }
    exam = ExamGenerator(llm=FakeLLM(questions(item))).generate_exam(sample_topics, 1)

    question = exam.questions[0]
    assert sorted(question.options) == ["22", "3", "4", "5"]
    assert correct_answer(question) == "4"
    assert "solution" not in question.model_dump()


def test_solution_first_schema_orders_solution_before_answers():
    fields = list(QUESTION_BATCH_SCHEMA["properties"]["questions"]["items"]["properties"])
    assert fields.index("solution") < fields.index("correct_answer") < fields.index("explanation")


def test_large_exams_are_requested_in_batches(sample_topics):
    llm = FakeLLM(
        questions(*(make_llm_question("t1", n) for n in range(1, 6))),
        questions(*(make_llm_question("t2", n) for n in range(6, 11))),
        questions(*(make_llm_question("t1", n) for n in range(11, 13))),
    )
    progress = []
    exam = ExamGenerator(llm=llm).generate_exam(sample_topics, 12, on_progress=lambda d, t: progress.append((d, t)))

    assert len(exam.questions) == 12
    assert [p.count("Write exactly") for p in llm.prompts] == [1, 1, 1]
    assert "exactly 5 questions" in llm.prompts[0] and "exactly 2 questions" in llm.prompts[2]
    # Later batches tell the model which questions already exist.
    assert "Question 1?" in llm.prompts[1]
    assert progress == [(5, 12), (10, 12), (12, 12)]


def test_missing_questions_are_requested_again(sample_topics):
    llm = FakeLLM(
        questions(make_llm_question("t1", 1), {"garbage": True}, make_llm_question("t2", 2)),
        questions(make_llm_question("t1", 3)),
    )
    exam = ExamGenerator(llm=llm).generate_exam(sample_topics, 3)

    assert [q.question_text for q in exam.questions] == ["Question 1?", "Question 2?", "Question 3?"]
    assert "exactly 1 questions" in llm.prompts[1]


def test_duplicate_questions_across_batches_are_dropped(sample_topics):
    batch = questions(*(make_llm_question("t1", n) for n in range(1, 3)))
    llm = FakeLLM(batch, batch, questions(make_llm_question("t2", 3), make_llm_question("t2", 4)))
    exam = ExamGenerator(llm=llm).generate_exam(sample_topics, 4)

    assert [q.question_text for q in exam.questions] == ["Question 1?", "Question 2?", "Question 3?", "Question 4?"]


def test_short_llm_output_is_topped_up_with_offline_questions(sample_topics):
    llm = FakeLLM(questions(make_llm_question("t1", 1)))
    generator = ExamGenerator(get_strategy("easy"), llm=llm)

    exam = generator.generate_exam(sample_topics, 4)

    bank_texts = {q.question_text for q in QUESTION_BANK}
    assert len(exam.questions) == 4
    assert exam.questions[0].question_text == "Question 1?"
    assert all(q.question_text in bank_texts for q in exam.questions[1:])
    assert generator.last_llm_question_count == 1
    # One answer, then two empty batches in a row: the generator gives up on the LLM.
    assert len(llm.prompts) == 3


def test_malformed_questions_are_dropped_and_valid_ones_kept(sample_topics):
    llm = FakeLLM(
        questions(
            make_llm_question("t1", 1),
            {"garbage": True},
            {**make_llm_question("t1", 3), "options": ["a", "b", "c"]},  # too few options
            {**make_llm_question("t1", 4), "options": ["a", "A", "b", "c"]},  # not distinct
            {**make_llm_question("t1", 5), "correct_index": 7},  # out of range
            {**make_llm_question("t1", 6), "correct_index": "1"},  # wrong type
            {**make_llm_question("t1", 7), "options": ["a", "b", "c", "All of the above"]},  # catch-all
            make_llm_question("t2", 8),
        )
    )
    exam = ExamGenerator(llm=llm).generate_exam(sample_topics, 5)

    assert [q.question_text for q in exam.questions[:2]] == ["Question 1?", "Question 8?"]
    assert len(exam.questions) == 5  # topped up offline


def test_without_llm_backend_uses_real_offline_questions(sample_topics):
    exam = ExamGenerator(get_strategy("hard")).generate_exam(sample_topics, 5)
    bank_texts = {q.question_text for q in QUESTION_BANK}
    assert len(exam.questions) == 5
    assert {q.difficulty for q in exam.questions} == {"hard"}
    assert len({q.id for q in exam.questions}) == 5
    assert all(q.question_text in bank_texts for q in exam.questions)
    assert validate_exam(exam) == (True, [])


def test_default_llm_is_used_when_a_backend_is_available(sample_topics):
    response = questions(make_llm_question("t2", 1))
    with patch("src.generator.is_llm_available", return_value=True), patch(
        "src.generator.ask_llm_json", return_value=response
    ) as mock_llm:
        exam = ExamGenerator().generate_exam(sample_topics, 1)

    mock_llm.assert_called_once()
    assert exam.questions[0].question_text == "Question 1?"


def test_default_llm_is_skipped_without_backend(sample_topics):
    with patch("src.generator.ask_llm_json") as mock_llm:
        ExamGenerator().generate_exam(sample_topics, 2)
    mock_llm.assert_not_called()


def test_generate_alias_still_works(sample_topics):
    exam = ExamGenerator(get_strategy("easy")).generate(sample_topics, 2)
    assert len(exam.questions) == 2


def test_topics_without_any_material_raise_no_questions_error():
    topics = [SyllabusTopic(id="t1", title="Medieval Poetry")]
    with pytest.raises(NoQuestionsError):
        ExamGenerator().generate_exam(topics, 2)


@pytest.mark.parametrize("bad_response", [{}, {"questions": "nope"}, {"questions": []}])
def test_wrong_response_shape_falls_back_offline(sample_topics, bad_response):
    exam = ExamGenerator(llm=FakeLLM(bad_response)).generate_exam(sample_topics, 2)
    assert len(exam.questions) == 2


def test_extra_questions_are_truncated(sample_topics):
    llm = FakeLLM(questions(*(make_llm_question("t1", n) for n in range(1, 6))))
    exam = ExamGenerator(llm=llm).generate_exam(sample_topics, 2)
    assert [q.question_text for q in exam.questions] == ["Question 1?", "Question 2?"]


def test_llm_supplied_id_and_difficulty_are_overridden(sample_topics):
    first = {**make_llm_question("t1", 1), "id": "dup", "difficulty": "easy"}
    second = {**make_llm_question("t1", 2), "id": "dup", "difficulty": "easy"}
    exam = ExamGenerator(HardDifficultyStrategy(), llm=FakeLLM(questions(first, second))).generate_exam(sample_topics, 2)
    assert [q.id for q in exam.questions] == ["q1", "q2"]
    assert {q.difficulty for q in exam.questions} == {"hard"}


@pytest.mark.parametrize(
    ("raw_topic_id", "expected"),
    [("T2", "t2"), ("algorithms", "t2"), ("Data Structures", "t1"), ("unknown", "t1")],
)
def test_unknown_topic_ids_are_remapped(sample_topics, raw_topic_id, expected):
    llm = FakeLLM(questions(make_llm_question(raw_topic_id, 1)))
    exam = ExamGenerator(llm=llm).generate_exam(sample_topics, 1)
    assert exam.questions[0].topic_id == expected


def test_options_are_shuffled_but_answer_preserved(sample_topics):
    batches = [questions(*(make_llm_question("t1", n) for n in range(start, start + BATCH_SIZE))) for start in (1, 6, 11, 16)]
    exam = ExamGenerator(llm=FakeLLM(*batches), rng=random.Random(42)).generate_exam(sample_topics, 20)

    positions = {q.correct_index for q in exam.questions}
    assert len(positions) > 1, "correct answer should not always sit in the same position"
    for n, question in enumerate(exam.questions, start=1):
        assert correct_answer(question) == f"Q{n} option 0"


def test_same_seed_gives_same_option_order(sample_topics):
    response = questions(*(make_llm_question("t1", n) for n in range(1, 6)))
    first = ExamGenerator(llm=FakeLLM(response), rng=random.Random(7)).generate_exam(sample_topics, 5)
    second = ExamGenerator(llm=FakeLLM(response), rng=random.Random(7)).generate_exam(sample_topics, 5)
    assert [q.options for q in first.questions] == [q.options for q in second.questions]


def test_plan_batch_fills_the_largest_deficits_first(sample_topics):
    target = {"t1": 3, "t2": 3}
    assert plan_batch(sample_topics, target, Counter(), 4) == {"t1": 2, "t2": 2}
    assert plan_batch(sample_topics, target, Counter({"t1": 3}), 3) == {"t2": 3}


@pytest.mark.parametrize("num_questions", [0, -1, 31, 1000])
def test_rejects_out_of_range_question_count(sample_topics, num_questions):
    with pytest.raises(ValueError):
        ExamGenerator(get_strategy("easy")).generate_exam(sample_topics, num_questions)


@pytest.mark.parametrize("num_questions", ["5", 2.5, True])
def test_rejects_non_integer_question_count(sample_topics, num_questions):
    with pytest.raises(TypeError):
        ExamGenerator().generate_exam(sample_topics, num_questions)  # type: ignore[arg-type]


def test_rejects_empty_topics():
    llm = FakeLLM()
    with pytest.raises(ValueError):
        ExamGenerator(llm=llm).generate_exam([], 3)
    assert llm.prompts == []


