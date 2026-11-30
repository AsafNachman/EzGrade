"""Exam generation using the Strategy pattern.

``DifficultyStrategy`` encapsulates *how* questions of a given difficulty are
requested from the LLM; ``ExamGenerator`` (the context) is agnostic to which
strategy it holds, so new difficulties are added without touching it.

Pipeline of :meth:`ExamGenerator.generate_exam`:

1. If an LLM backend is available (Gemini, or a local Ollama model), ask it for
   questions in small batches. Each batch targets the topics that are still
   under-represented and lists the questions already written, so the exam is
   balanced and free of duplicates. Missing questions are re-requested a few times.
2. Validate every returned question on its own; malformed ones are dropped
   instead of discarding the whole batch.
3. If the LLM is unavailable or produced too few questions, top up with offline
   questions (``src.offline_questions``).
4. Shuffle the options so the correct answer's position is not biased, and
   assign stable ids.
"""

from __future__ import annotations

import logging
import math
import random
import re
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import ConfigDict, ValidationError, model_validator

from src.llm_client import ask_llm_json, is_llm_available
from src.models import NUM_OPTIONS, Difficulty, Exam, Question, StrictModel, SyllabusTopic
from src.offline_questions import build_offline_questions, detect_language

logger = logging.getLogger(__name__)

MIN_QUESTIONS = 1
MAX_QUESTIONS = 30
# Small batches keep local models fast and accurate, and let the UI show progress.
BATCH_SIZE = 5
# Extra requests allowed for questions the LLM dropped or got wrong.
MAX_RETRY_BATCHES = 2
# Consecutive batches without a single usable question before giving up on the LLM.
MAX_EMPTY_BATCHES = 2
_MAX_AVOID_LIST = 40

LLMCallable = Callable[..., dict[str, Any]]
ProgressCallback = Callable[[int, int], None]

_LANGUAGE_NAMES = {"he": "Hebrew", "en": "English"}
_CATCH_ALL_OPTION_RE = re.compile(
    r"\b(?:all|none|both) of (?:the )?(?:above|these)\b|כל התשובות|אף (?:אחת|תשובה)|כל האמור|אף אחד מה",
    re.IGNORECASE,
)

# Constrains local models to the exact output structure (Ollama structured outputs).
# Field order matters: models generate fields in this order, so the worked "solution"
# comes BEFORE the answer is committed to (chain-of-thought), and the explanation after it.
QUESTION_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic_id": {"type": "string"},
                    "question_text": {"type": "string"},
                    "solution": {"type": "string"},
                    "correct_answer": {"type": "string"},
                    "wrong_answers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": NUM_OPTIONS - 1,
                        "maxItems": NUM_OPTIONS - 1,
                    },
                    "explanation": {"type": "string"},
                },
                "required": [
                    "topic_id", "question_text", "solution", "correct_answer", "wrong_answers", "explanation",
                ],
            },
        }
    },
    "required": ["questions"],
}


class NoQuestionsError(ValueError):
    """Neither the LLM nor the offline question bank produced a single question."""


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #
class DifficultyStrategy(ABC):
    """Abstract difficulty strategy.

    Subclasses supply only the difficulty-specific guidance via
    :meth:`get_prompt_instructions`; :meth:`build_prompt` is a Template Method
    shared by all of them.
    """

    name: Difficulty

    @abstractmethod
    def get_prompt_instructions(self) -> str:
        """Return the difficulty-specific guidance embedded in the LLM prompt."""

    def build_prompt(
        self,
        topics: Sequence[SyllabusTopic],
        num_questions: int,
        distribution: dict[str, int] | None = None,
        avoid: Sequence[str] = (),
    ) -> str:
        """Build the full LLM prompt for ``num_questions`` questions on ``topics``.

        Args:
            distribution: optional ``topic_id -> count``; otherwise questions are spread evenly.
            avoid: question texts already in the exam, which must not be repeated.
        """
        topic_lines = "\n".join(
            f'- id="{topic.id}" title="{topic.title}" subtopics={list(topic.subtopics)}'
            for topic in topics
        )
        if distribution:
            spread = "Write them on these topics: " + ", ".join(
                f'{count} on id="{topic_id}"' for topic_id, count in distribution.items() if count
            ) + ".\n"
        else:
            spread = "Spread them as evenly as possible across the topics.\n"
        language = _LANGUAGE_NAMES.get(detect_language(topics), "the language of the topic titles")
        avoid_block = ""
        if avoid:
            avoid_block = (
                "\nThe exam already contains these questions. Do not repeat or rephrase them:\n"
                + "\n".join(f"- {text}" for text in avoid[-_MAX_AVOID_LIST:])
                + "\n"
            )
        return (
            "You are an expert university examiner writing a multiple-choice practice exam.\n"
            "The course covers these topics (and their subtopics):\n"
            f"{topic_lines}\n\n"
            f"Write exactly {num_questions} questions. {spread}"
            f"Difficulty: {self.name.upper()}.\n"
            f"{self.get_prompt_instructions()}\n\n"
            "General rules for every question:\n"
            "- Test the subject matter itself (concepts, methods, results, calculations), "
            "never the layout of the syllabus.\n"
            "- The question is self-contained, unambiguous and factually correct.\n"
            "- Solve the question yourself in \"solution\" BEFORE writing the answers, and make "
            "\"correct_answer\" exactly the result of that solution. If the solution shows the "
            "question is flawed, change the question's numbers and solve again.\n"
            f"- {NUM_OPTIONS - 1} wrong answers: distinct from each other and from the correct "
            "answer, not equivalent to it, and each one clearly wrong.\n"
            "- All answers are similar in length and style so the correct one cannot be guessed "
            "from form.\n"
            '- Never use "all of the above" or "none of the above".\n'
            "- The explanation is final and clean (no second-guessing): it teaches why the "
            "correct answer is right AND why each wrong answer is wrong. Answers are shuffled "
            "later, so refer to them by their content, never by position (\"the first answer\").\n"
            f"- Write everything entirely in {language}; do not mix in words from other "
            "languages (standard notation and formulas are fine).\n"
            f"{avoid_block}\n"
            'Return JSON of the form {"questions": [ ... ]} where every question has, in this order:\n'
            '  "topic_id" (one of the ids above), "question_text" (string),\n'
            '  "solution" (string: your step-by-step working, not shown to the student),\n'
            '  "correct_answer" (string),\n'
            f'  "wrong_answers" (list of exactly {NUM_OPTIONS - 1} strings),\n'
            '  "explanation" (string).'
        )


class EasyDifficultyStrategy(DifficultyStrategy):
    """Basic recall: definitions, direct concepts, straightforward distractors."""

    name: Difficulty = "easy"

    def get_prompt_instructions(self) -> str:
        return (
            "Focus on basic recall: definitions, key terms, and direct, single-concept facts "
            "a student should know after one reading of the material.\n"
            "- Ask one thing per question, in short and unambiguous wording.\n"
            "- No calculations or multi-step reasoning.\n"
            "- Distractors are straightforward: clearly wrong to a student who knows the "
            "definition, but still on-topic (no joke answers)."
        )


class MediumDifficultyStrategy(DifficultyStrategy):
    """Concept application: scenario analysis, plausible distractors."""

    name: Difficulty = "medium"

    def get_prompt_instructions(self) -> str:
        return (
            "Focus on applying concepts rather than reciting them.\n"
            "- Most questions present a short, concrete scenario (a worked example, a case, "
            "a small numeric data set, or a code snippet in programming courses) and ask the "
            "student to analyse it, compute or predict an outcome, or pick "
            "the most suitable approach.\n"
            "- Each question may require one or two reasoning steps.\n"
            "- Distractors are plausible: each reflects a common misconception or a typical "
            "mistake a partially-prepared student would make."
        )


class HardDifficultyStrategy(DifficultyStrategy):
    """Complex edge cases, multi-concept synthesis, challenging distractors."""

    name: Difficulty = "hard"

    def get_prompt_instructions(self) -> str:
        return (
            "Focus on deep understanding at the level of a demanding final exam.\n"
            "- Questions synthesise several concepts or subtopics, and probe edge cases, "
            "boundary conditions, trade-offs, and exceptions to general rules.\n"
            "- Solving a question requires multi-step reasoning; the answer must not be "
            "findable by keyword matching.\n"
            "- Distractors are challenging near-misses: each is correct in a slightly "
            "different setting, or results from one subtle reasoning error.\n"
            "- Still exactly one option is unambiguously correct."
        )


# Backwards-compatible aliases for the original skeleton names.
EasyStrategy = EasyDifficultyStrategy
MediumStrategy = MediumDifficultyStrategy
HardStrategy = HardDifficultyStrategy

STRATEGY_REGISTRY: dict[Difficulty, type[DifficultyStrategy]] = {
    "easy": EasyDifficultyStrategy,
    "medium": MediumDifficultyStrategy,
    "hard": HardDifficultyStrategy,
}


def get_strategy(difficulty: str) -> DifficultyStrategy:
    """Factory: difficulty name -> strategy instance."""
    try:
        return STRATEGY_REGISTRY[difficulty]()  # type: ignore[index]
    except KeyError:
        raise ValueError(
            f"Unknown difficulty {difficulty!r}; expected one of {list(STRATEGY_REGISTRY)}"
        ) from None


# --------------------------------------------------------------------------- #
# LLM response parsing
# --------------------------------------------------------------------------- #
class GeneratedQuestion(StrictModel):
    """Shape of one question as returned by the LLM.

    Two shapes are accepted:

    * ``correct_answer`` + ``wrong_answers`` (what the prompt asks for), which are
      normalized to ``options`` with the correct answer first;
    * ``options`` + ``correct_index``.

    Extra keys (the ``solution`` scratch work, or an ``id`` / ``difficulty`` the
    model added anyway) are ignored: the generator assigns those itself.
    """

    model_config = ConfigDict(strict=True, extra="ignore", validate_assignment=True)

    topic_id: str
    question_text: str
    explanation: str
    options: list[str] | None = None
    correct_index: int | None = None
    correct_answer: str | None = None
    wrong_answers: list[str] | None = None

    @model_validator(mode="after")
    def _normalize_answers(self) -> GeneratedQuestion:
        if self.correct_answer is not None and self.wrong_answers is not None:
            self.__dict__["options"] = [self.correct_answer, *self.wrong_answers]
            self.__dict__["correct_index"] = 0
        elif self.options is None or self.correct_index is None:
            raise ValueError("needs correct_answer + wrong_answers, or options + correct_index")
        return self


def build_placeholder_questions(
    topics: Sequence[SyllabusTopic], num_questions: int, difficulty: Difficulty
) -> list[Question]:
    """Deterministic dummy questions (used as test fixtures)."""
    questions = []
    for i in range(num_questions):
        topic = topics[i % len(topics)]
        subtopic = topic.subtopics[i % len(topic.subtopics)] if topic.subtopics else topic.title
        correct_index = i % NUM_OPTIONS
        questions.append(
            Question(
                id=f"q{i + 1}",
                topic_id=topic.id,
                question_text=(
                    f"[Sample {i + 1}] Which statement about '{subtopic}' ({topic.title}) is correct?"
                ),
                options=[
                    "This is the correct statement." if j == correct_index else f"Incorrect statement #{j + 1}."
                    for j in range(NUM_OPTIONS)
                ],
                correct_index=correct_index,
                explanation="Placeholder question used as a test fixture.",
                difficulty=difficulty,
            )
        )
    return questions


def _resolve_topic_id(raw_topic_id: str, topics: Sequence[SyllabusTopic], position: int) -> str:
    """Map the LLM's ``topic_id`` onto a real topic id.

    Accepts an exact id, a case-insensitive id, or a topic *title*; anything
    else is assigned round-robin so the question is kept rather than dropped.
    """
    wanted = raw_topic_id.strip().casefold()
    for topic in topics:
        if wanted in (topic.id.casefold(), topic.title.casefold()):
            return topic.id
    logger.info("LLM used unknown topic_id %r; assigning round-robin.", raw_topic_id)
    return topics[position % len(topics)].id


def _shuffle_options(question: Question, rng: random.Random) -> Question:
    """Return a copy of ``question`` with shuffled options and an updated ``correct_index``."""
    order = list(range(NUM_OPTIONS))
    rng.shuffle(order)
    return question.model_copy(
        update={
            "options": [question.options[i] for i in order],
            "correct_index": order.index(question.correct_index),
        }
    )


def parse_llm_questions(
    raw: Any, topics: Sequence[SyllabusTopic], difficulty: Difficulty
) -> list[Question]:
    """Convert the LLM's JSON into validated :class:`Question` objects.

    Each item is validated independently; malformed items, and items with a
    catch-all option ("all of the above"), are skipped. Ids are temporary and
    are reassigned by the caller.
    """
    items = raw.get("questions") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []

    questions: list[Question] = []
    for position, item in enumerate(items):
        try:
            generated = GeneratedQuestion.model_validate(item)
            if any(_CATCH_ALL_OPTION_RE.search(option) for option in generated.options):
                raise ValueError("catch-all option such as 'all of the above'")
            questions.append(
                Question(
                    id=f"q{position + 1}",
                    topic_id=_resolve_topic_id(generated.topic_id, topics, position),
                    question_text=generated.question_text,
                    options=generated.options,
                    correct_index=generated.correct_index,
                    explanation=generated.explanation,
                    difficulty=difficulty,
                )
            )
        except (ValidationError, TypeError, ValueError) as exc:
            logger.warning("Skipping malformed LLM question #%d: %s", position + 1, exc)
    return questions


def plan_batch(
    topics: Sequence[SyllabusTopic], target: dict[str, int], have: Counter[str], size: int
) -> dict[str, int]:
    """Pick ``size`` question slots for the next batch, favouring the topics furthest below target.

    Greedy: each slot goes to the topic with the largest remaining deficit (ties keep course
    order). With ``k`` topics this is O(size * k), negligible next to an LLM call.
    """
    deficit = {topic.id: target[topic.id] - have[topic.id] for topic in topics}
    batch: dict[str, int] = {}
    for _ in range(size):
        topic_id = max(deficit, key=lambda tid: deficit[tid])
        batch[topic_id] = batch.get(topic_id, 0) + 1
        deficit[topic_id] -= 1
    return batch


def _even_targets(topics: Sequence[SyllabusTopic], num_questions: int) -> dict[str, int]:
    """Spread ``num_questions`` over the topics; the first ``remainder`` topics get one more."""
    base, remainder = divmod(num_questions, len(topics))
    return {topic.id: base + (1 if i < remainder else 0) for i, topic in enumerate(topics)}


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #
class ExamGenerator:
    """Strategy context that turns syllabus topics into an :class:`Exam`.

    The LLM function and the random generator are injectable (Dependency
    Injection) so tests can run deterministically without the network.
    """

    def __init__(
        self,
        strategy: DifficultyStrategy | None = None,
        llm: LLMCallable | None = None,
        rng: random.Random | None = None,
    ) -> None:
        """Create a generator.

        Args:
            strategy: Difficulty strategy; defaults to :class:`MediumDifficultyStrategy`.
            llm: Callable with the signature of ``ask_llm_json``. Defaults to it when an
                LLM backend is available; otherwise only offline questions are used.
            rng: Random source used to shuffle options; defaults to a fresh ``Random()``.
        """
        self.strategy: DifficultyStrategy = (
            strategy if strategy is not None else MediumDifficultyStrategy()
        )
        self._llm = llm
        self._rng = rng if rng is not None else random.Random()
        #: How many questions of the last exam came from the LLM (the rest are offline).
        self.last_llm_question_count = 0

    def set_strategy(self, strategy: DifficultyStrategy) -> None:
        """Swap the difficulty strategy at runtime."""
        if not isinstance(strategy, DifficultyStrategy):
            raise TypeError(f"strategy must be a DifficultyStrategy, got {type(strategy).__name__}")
        self.strategy = strategy

    def _active_llm(self) -> LLMCallable | None:
        if self._llm is not None:
            return self._llm
        # Resolved at call time (not import time) so tests can patch it.
        return ask_llm_json if is_llm_available() else None

    def _generate_with_llm(
        self,
        llm: LLMCallable,
        topics: Sequence[SyllabusTopic],
        num_questions: int,
        on_progress: ProgressCallback | None,
    ) -> list[Question]:
        difficulty = self.strategy.name
        target = _even_targets(topics, num_questions)
        have: Counter[str] = Counter()
        seen: set[str] = set()
        questions: list[Question] = []
        max_batches = math.ceil(num_questions / BATCH_SIZE) + MAX_RETRY_BATCHES
        empty_batches = 0

        for _ in range(max_batches):
            missing = num_questions - len(questions)
            if missing <= 0 or empty_batches >= MAX_EMPTY_BATCHES:
                break
            size = min(BATCH_SIZE, missing)
            distribution = plan_batch(topics, target, have, size) if len(topics) > 1 else None
            prompt = self.strategy.build_prompt(
                topics, size, distribution, avoid=[q.question_text for q in questions]
            )
            raw = llm(prompt, {"questions": []}, json_schema=QUESTION_BATCH_SCHEMA)

            added = 0
            for question in parse_llm_questions(raw, topics, difficulty):
                key = question.question_text.casefold()
                if key in seen or added == size:
                    continue
                seen.add(key)
                questions.append(question)
                have[question.topic_id] += 1
                added += 1
            empty_batches = 0 if added else empty_batches + 1
            if on_progress is not None:
                on_progress(len(questions), num_questions)
        return questions

    def generate_exam(
        self,
        topics: Sequence[SyllabusTopic],
        num_questions: int = 5,
        on_progress: ProgressCallback | None = None,
    ) -> Exam:
        """Generate an exam of ``num_questions`` MCQs on ``topics``.

        Uses the LLM when available and tops up with offline questions; offline
        material may be too thin to reach ``num_questions`` for some topics.

        Args:
            on_progress: optional ``callback(done, total)`` called after each LLM batch.

        Raises:
            ValueError: if ``topics`` is empty or ``num_questions`` is out of range.
            NoQuestionsError: if no question at all could be generated for ``topics``.
            TypeError: if ``num_questions`` is not an integer.
        """
        if not topics:
            raise ValueError("At least one topic is required to generate an exam.")
        if isinstance(num_questions, bool) or not isinstance(num_questions, int):
            raise TypeError("num_questions must be an integer.")
        if not MIN_QUESTIONS <= num_questions <= MAX_QUESTIONS:
            raise ValueError(f"num_questions must be between {MIN_QUESTIONS} and {MAX_QUESTIONS}.")

        difficulty = self.strategy.name
        llm = self._active_llm()
        questions = self._generate_with_llm(llm, topics, num_questions, on_progress) if llm else []
        self.last_llm_question_count = len(questions)

        if len(questions) < num_questions:
            if llm is not None:
                logger.warning(
                    "LLM produced %d of %d questions; topping up offline.", len(questions), num_questions
                )
            seen = {question.question_text.casefold() for question in questions}
            offline = build_offline_questions(topics, num_questions, difficulty, self._rng)
            questions += [q for q in offline if q.question_text.casefold() not in seen][
                : num_questions - len(questions)
            ]
        if not questions:
            raise NoQuestionsError("No questions could be generated for these topics.")

        # Ids are reassigned so they are unique and stable regardless of what the LLM returned.
        questions = [
            _shuffle_options(question, self._rng).model_copy(update={"id": f"q{i}"})
            for i, question in enumerate(questions, start=1)
        ]
        # Topics are passed as plain data: Streamlit keeps them in session_state across hot reloads,
        # where they may be instances of a stale SyllabusTopic class that pydantic would reject.
        return Exam(
            id=uuid.uuid4().hex,
            topics=[topic.model_dump() for topic in topics],
            difficulty=difficulty,
            questions=questions,
        )

    def generate(
        self,
        topics: Sequence[SyllabusTopic],
        num_questions: int = 5,
        on_progress: ProgressCallback | None = None,
    ) -> Exam:
        """Alias of :meth:`generate_exam`, kept for existing callers (``src/app.py``)."""
        return self.generate_exam(topics, num_questions, on_progress)


