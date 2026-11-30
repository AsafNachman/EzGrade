"""Unit tests for ``src.offline_questions``."""

from __future__ import annotations

import random

import pytest

from src.models import NUM_OPTIONS, Question, SyllabusTopic
from src.offline_questions import QUESTION_BANK, build_offline_questions, detect_language

DEFAULT_TOPICS = (
    SyllabusTopic(id="t1", title="Data Structures", subtopics=["Arrays and linked lists", "Stacks and queues", "Hash tables"]),
    SyllabusTopic(id="t2", title="Algorithms", subtopics=["Sorting", "Binary search", "Recursion"]),
    SyllabusTopic(id="t3", title="Complexity Analysis", subtopics=["Big-O notation", "Amortized analysis"]),
)

NON_CS_TOPICS = [
    SyllabusTopic(id="t1", title="Cell Biology", subtopics=["Mitochondria", "Ribosomes", "Cell membrane"]),
    SyllabusTopic(id="t2", title="Genetics", subtopics=["DNA replication", "Mendelian inheritance"]),
    SyllabusTopic(id="t3", title="Ecology", subtopics=["Food webs", "Biomes"]),
    SyllabusTopic(id="t4", title="Evolution", subtopics=["Natural selection"]),
]


@pytest.mark.parametrize("bank_question", QUESTION_BANK, ids=lambda q: q.question_text[:40])
def test_every_bank_question_is_a_valid_question(bank_question):
    Question(
        id="q1",
        topic_id="t1",
        question_text=bank_question.question_text,
        options=list(bank_question.options),
        correct_index=0,
        explanation=bank_question.explanation,
        difficulty=bank_question.difficulty,
    )


def test_bank_question_texts_are_unique():
    texts = [q.question_text.casefold() for q in QUESTION_BANK]
    assert len(texts) == len(set(texts))


@pytest.mark.parametrize(
    ("topic_text", "should_match"),
    [("graphs and bfs", True), ("computer graphics", False), ("sorting", True), ("classification", False)],
)
def test_keywords_match_whole_words_only(topic_text, should_match):
    graph_or_sort = [q for q in QUESTION_BANK if "graph" in q.keywords or "sort" in q.keywords]
    assert any(q.matches(topic_text) for q in graph_or_sort) is should_match


@pytest.mark.parametrize("topic_text", ["מחסניות ותורים", "ומחסנית", "גרפים: BFS, DFS"])
def test_hebrew_topics_match_bank_questions(topic_text):
    assert any(q.matches(topic_text) for q in QUESTION_BANK)


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_default_topics_fill_a_full_exam_with_valid_questions(difficulty):
    questions = build_offline_questions(list(DEFAULT_TOPICS), 30, difficulty, random.Random(0))
    assert len(questions) == 30
    assert len({q.question_text for q in questions}) == 30
    assert {q.difficulty for q in questions} == {difficulty}
    assert all(q.correct_index == 0 for q in questions)


def test_requested_difficulty_comes_first():
    questions = build_offline_questions(list(DEFAULT_TOPICS), 6, "hard", random.Random(1))
    bank_by_text = {q.question_text: q.difficulty for q in QUESTION_BANK}
    assert all(bank_by_text.get(q.question_text) == "hard" for q in questions)


def test_questions_are_spread_round_robin_across_topics():
    questions = build_offline_questions(list(DEFAULT_TOPICS), 6, "medium", random.Random(2))
    assert [q.topic_id for q in questions] == ["t1", "t2", "t3", "t1", "t2", "t3"]


def test_non_cs_syllabus_gets_structure_questions():
    questions = build_offline_questions(NON_CS_TOPICS, 8, "medium", random.Random(3))
    assert len(questions) == 8
    topic_by_id = {topic.id: topic for topic in NON_CS_TOPICS}
    for question in questions:
        assert len(question.options) == NUM_OPTIONS
        topic = topic_by_id[question.topic_id]
        if question.question_text.startswith("In this course, which topic covers"):
            assert question.options[0] == topic.title
        elif "NOT part of" in question.question_text:
            assert question.options[0] not in topic.subtopics
        else:
            assert question.options[0] in topic.subtopics


def test_flat_topic_list_gets_course_order_questions():
    titles = ["Processes", "Threads", "Scheduling", "Deadlocks", "Virtual memory"]
    topics = [SyllabusTopic(id=f"t{i}", title=title) for i, title in enumerate(titles, start=1)]
    questions = build_offline_questions(topics, 10, "easy", random.Random(0))

    assert len(questions) == 4  # every topic except the last has a successor
    for question in questions:
        index = next(i for i, topic in enumerate(topics) if topic.id == question.topic_id)
        assert question.options[0] == titles[index + 1]
        assert titles[index] not in question.options


def test_too_little_material_returns_fewer_questions():
    topics = [SyllabusTopic(id="t1", title="Stacks")]
    questions = build_offline_questions(topics, 10, "easy", random.Random(0))
    assert 0 < len(questions) < 10


def test_no_material_returns_empty_list():
    assert build_offline_questions([SyllabusTopic(id="t1", title="Medieval Poetry")], 3, "easy") == []


def test_hebrew_syllabus_gets_hebrew_structure_questions():
    titles = ["אקסיומות ההסתברות", "משתנים מקריים", "תוחלת ושונות", "התפלגות משותפת", "סטטיסטיקה"]
    topics = [SyllabusTopic(id=f"t{i}", title=title) for i, title in enumerate(titles, start=1)]

    assert detect_language(topics) == "he"
    questions = build_offline_questions(topics, 3, "easy", random.Random(0))
    assert questions
    assert all("נלמד" in q.question_text and "taught" not in q.question_text for q in questions)


def test_same_seed_gives_same_questions():
    first = build_offline_questions(list(DEFAULT_TOPICS), 10, "easy", random.Random(5))
    second = build_offline_questions(list(DEFAULT_TOPICS), 10, "easy", random.Random(5))
    assert first == second
