"""EzGrade Streamlit UI.  Run with:  streamlit run src/app.py

Flow (a simple state machine driven by ``st.session_state.step``):
    0 Upload syllabus -> 1 Configure exam -> 2 Take exam -> 3 Results
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# `streamlit run src/app.py` only puts src/ on sys.path; add the project root so `src.*` imports work.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.generator import MAX_QUESTIONS, MIN_QUESTIONS, ExamGenerator, NoQuestionsError, get_strategy  # noqa: E402
from src.grader import WEAKNESS_THRESHOLD, grade_exam  # noqa: E402
from src.i18n import DEFAULT_LANGUAGE, LANGUAGE_LABEL, LANGUAGES, RTL_LANGUAGES, translate  # noqa: E402
from src.llm_client import (  # noqa: E402
    RECOMMENDED_OLLAMA_MODEL,
    OllamaModel,
    OllamaProvider,
    describe_backend,
    get_backend_setting,
    get_provider,
    list_ollama_models,
    reset_provider_cache,
    select_ollama_model,
    warm_up_in_background,
)
from src.models import DIFFICULTIES, Exam, ExamResult, ExamSubmission  # noqa: E402
from src.parser import format_topic_lines, parse_syllabus, parse_topic_lines  # noqa: E402
from src.storage import OPTION_LABELS, export_exam_to_markdown, list_results, save_exam, save_result  # noqa: E402
from src.validator import validate_exam  # noqa: E402

STEP_KEYS = ("step_upload", "step_configure", "step_exam", "step_results")

RTL_CSS = """
<style>
.stApp, [data-testid="stSidebar"] { direction: rtl; text-align: right; }
.stApp textarea, .stApp input { direction: rtl; text-align: right; }
.stApp code, .stApp pre { direction: ltr; text-align: left; }
/* Each line takes its direction from its first letter, so English questions read correctly. */
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3 { unicode-bidi: plaintext; }
</style>
"""

SAMPLE_SYLLABUS = """Introduction to Computer Science
Week 1: Data Structures - arrays, linked lists, stacks, queues, hash tables
Week 2: Algorithms - sorting, binary search, recursion
Week 3: Complexity Analysis - Big-O notation, amortized analysis
"""

_DEFAULT_STATE = {
    "step": 0,
    "topics": None,
    "exam": None,
    "result": None,
    "requested_questions": 0,
    "llm_question_count": 0,
    "validation_errors": [],
}


def init_state() -> None:
    for key, value in _DEFAULT_STATE.items():
        st.session_state.setdefault(key, value)
    # Kept outside _DEFAULT_STATE so "Start over" does not reset the language.
    st.session_state.setdefault("language", DEFAULT_LANGUAGE)


def t(key: str, **kwargs: object) -> str:
    return translate(st.session_state.language, key, **kwargs)


def difficulty_label(difficulty: str) -> str:
    return t(f"difficulty_{difficulty}")


def go_to(step: int) -> None:
    st.session_state.step = step
    st.rerun()


def reset() -> None:
    for key, value in _DEFAULT_STATE.items():
        st.session_state[key] = value
    st.rerun()


def answer_key(exam: Exam, question_id: str) -> str:
    return f"answer_{exam.id}_{question_id}"


def parse_uploaded_file(uploaded_file) -> list:
    suffix = Path(uploaded_file.name).suffix.lower()
    # Written to a temp file because parse_syllabus works on paths; closed before parsing (Windows locks open files).
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    try:
        return parse_syllabus(tmp_path)
    finally:
        os.unlink(tmp_path)


def model_label(model: OllamaModel) -> str:
    details = [f"{model.parameters_b:g}B" if model.parameters_b else "", f"{model.size_gb:g} GB" if model.size_gb else ""]
    return " · ".join([model.name, *filter(None, details)])


def render_model_picker(provider: OllamaProvider) -> None:
    models = list_ollama_models() or []
    names = [model.name for model in models]
    if provider.model not in names:
        return
    choice = st.selectbox(
        t("ai_model"),
        options=names,
        index=names.index(provider.model),
        format_func=lambda name: model_label(models[names.index(name)]),
        help=t("ai_model_help", recommended=RECOMMENDED_OLLAMA_MODEL),
    )
    if choice != provider.model:
        st.session_state.ollama_model = choice
        select_ollama_model(choice)
        st.rerun()


def render_engine_status() -> None:
    provider = get_provider()
    if provider is not None:
        st.success(t("llm_connected", model=provider.label))
        if isinstance(provider, OllamaProvider):
            render_model_picker(provider)
            st.caption(t("local_llm_note"))
        return

    st.warning(t("offline_mode"))
    if get_backend_setting() not in ("auto", "ollama"):
        return
    if list_ollama_models() is None:
        st.info(t("install_ollama", model=RECOMMENDED_OLLAMA_MODEL))
    else:
        st.info(t("no_ollama_models", model=RECOMMENDED_OLLAMA_MODEL))
    if st.button(t("check_again"), width="stretch"):
        reset_provider_cache()
        st.rerun()


def render_sidebar() -> None:
    with st.sidebar:
        st.title("EzGrade")
        render_engine_status()

        st.subheader(t("progress"))
        for index, step_key in enumerate(STEP_KEYS):
            marker = "▶" if index == st.session_state.step else ("✔" if index < st.session_state.step else "○")
            st.write(f"{marker} {index + 1}. {t(step_key)}")

        st.caption(t("saved_results", count=len(list_results())))
        if st.button(t("start_over"), width="stretch"):
            reset()

        st.subheader(t("settings"))
        st.radio(LANGUAGE_LABEL, options=list(LANGUAGES), format_func=LANGUAGES.get, key="language", horizontal=True)


def render_upload_step() -> None:
    st.header(t("upload_header"))
    uploaded_file = st.file_uploader(t("syllabus_file"), type=["pdf", "txt", "md"])
    pasted_text = st.text_area(t("paste_syllabus"), placeholder=SAMPLE_SYLLABUS, height=200)

    if st.button(t("extract_topics"), type="primary"):
        try:
            with st.spinner(t("extracting")):
                topics = parse_uploaded_file(uploaded_file) if uploaded_file else parse_syllabus(pasted_text)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state.topics = topics
        go_to(1)


def render_topic_editor(topics: list) -> None:
    """Let the user fix the detected topics (or type them if none were found)."""
    with st.expander(t("edit_topics"), expanded=not topics):
        # Keyed by the topic list so the text area refreshes after a new syllabus is parsed.
        text = st.text_area(
            t("edit_topics"),
            value=format_topic_lines(topics),
            height=220,
            help=t("edit_topics_help"),
            key=f"topic_editor_{hash(format_topic_lines(topics))}",
            label_visibility="collapsed",
        )
        if st.button(t("save_topics")):
            st.session_state.topics = parse_topic_lines(text)
            st.rerun()


def render_config_step() -> None:
    st.header(t("config_header"))
    topics = st.session_state.topics or []
    if not topics:
        st.warning(t("no_topics_found"))
    else:
        with st.expander(t("found_topics"), expanded=True):
            for topic in topics:
                st.markdown(f"**{topic.title}** - {', '.join(topic.subtopics) or t('no_subtopics')}")
    render_topic_editor(topics)

    titles = [topic.title for topic in topics]
    # Keyed by the titles so the selection resets when the topics are edited.
    selected_titles = st.multiselect(t("exam_topics"), titles, default=titles, key=f"selected_{hash(tuple(titles))}")
    difficulty = st.select_slider(
        t("difficulty"), options=list(DIFFICULTIES), value="medium", format_func=difficulty_label
    )
    num_questions = st.number_input(t("num_questions"), MIN_QUESTIONS, MAX_QUESTIONS, value=5)

    back_col, next_col = st.columns(2)
    if back_col.button(t("back")):
        go_to(0)
    if next_col.button(t("create_exam"), type="primary", disabled=not selected_titles):
        selected = [topic for topic in topics if topic.title in selected_titles]
        backend = describe_backend()
        progress = st.progress(0.0, text=t("generating"))

        def on_progress(done: int, total: int) -> None:
            progress.progress(min(done / total, 1.0), text=t("generating_progress", model=backend, done=done, total=total))

        generator = ExamGenerator(get_strategy(difficulty))
        try:
            with st.spinner(t("generating")):
                exam = generator.generate(selected, int(num_questions), on_progress=on_progress)
        except NoQuestionsError:
            progress.empty()
            st.error(t("no_questions"))
            return
        is_valid, errors = validate_exam(exam)
        st.session_state.exam = exam
        st.session_state.requested_questions = int(num_questions)
        st.session_state.llm_question_count = generator.last_llm_question_count if backend else len(exam.questions)
        st.session_state.validation_errors = [] if is_valid else errors
        st.session_state.result = None
        try:
            save_exam(exam)
        except OSError as exc:
            st.warning(t("save_exam_failed", error=exc))
        go_to(2)


def render_exam_step() -> None:
    exam: Exam = st.session_state.exam
    st.header(t("exam_header", difficulty=difficulty_label(exam.difficulty), count=len(exam.questions)))
    if len(exam.questions) < st.session_state.requested_questions:
        st.info(t("fewer_questions", count=len(exam.questions), requested=st.session_state.requested_questions))
    offline_count = len(exam.questions) - st.session_state.llm_question_count
    if offline_count > 0:
        st.info(t("offline_top_up", llm_count=st.session_state.llm_question_count, offline_count=offline_count))
    for error in st.session_state.validation_errors:
        st.warning(t("validation_warning", error=error))

    with st.form("exam_form"):
        for number, question in enumerate(exam.questions, start=1):
            st.radio(
                f"**Q{number}.** {question.question_text}",
                options=list(range(len(question.options))),
                # Default arg binds this question's options (avoids the late-binding closure pitfall).
                format_func=lambda i, opts=question.options: f"{OPTION_LABELS[i]}) {opts[i]}",
                index=None,
                key=answer_key(exam, question.id),
            )
        submitted = st.form_submit_button(t("submit"), type="primary")

    if submitted:
        answers = {
            question.id: st.session_state[answer_key(exam, question.id)]
            for question in exam.questions
            if st.session_state.get(answer_key(exam, question.id)) is not None
        }
        result = grade_exam(exam, ExamSubmission(exam_id=exam.id, user_answers=answers))
        st.session_state.result = result
        try:
            save_result(result)
        except OSError as exc:
            st.warning(t("save_result_failed", error=exc))
        go_to(3)


def render_results_step() -> None:
    exam: Exam = st.session_state.exam
    result: ExamResult = st.session_state.result
    st.header(t("results_header"))

    st.metric(t("total_score"), f"{result.total_score:.1f}%")

    st.subheader(t("topic_breakdown"))
    st.dataframe(
        [
            {
                t("col_topic"): score.topic_title,
                t("col_correct"): score.correct,
                t("col_total"): score.total,
                t("col_percent"): score.percentage,
                t("col_weakness"): score.is_weakness,
            }
            for score in result.topic_breakdown
        ],
        width="stretch",
    )

    st.subheader(t("weaknesses_header", threshold=f"{WEAKNESS_THRESHOLD:.0f}"))
    if result.weaknesses:
        for score in result.weaknesses:
            st.error(f"{score.topic_title}: {score.percentage:.1f}% ({score.correct}/{score.total})")
    else:
        st.success(t("no_weaknesses"))

    st.subheader(t("feedback_header"))
    for number, question in enumerate(exam.questions, start=1):
        chosen = st.session_state.get(answer_key(exam, question.id))
        with st.expander(f"Q{number}. {question.question_text}"):
            your_answer = f"{OPTION_LABELS[chosen]}) {question.options[chosen]}" if chosen is not None else "-"
            correct = question.correct_index
            st.write(f"**{t('your_answer')}:** {your_answer}")
            st.write(f"**{t('correct_answer')}:** {OPTION_LABELS[correct]}) {question.options[correct]}")
            st.write(f"**{t('explanation')}:** {question.explanation}")
            if chosen == correct:
                st.success(t("correct"))
            elif chosen is None:
                st.warning(t("unanswered"))
            else:
                st.error(t("incorrect"))

    st.download_button(
        t("download_exam"),
        data=export_exam_to_markdown(exam, include_answers=True),
        file_name=f"ezgrade_exam_{exam.id}.md",
        mime="text/markdown",
    )
    if st.button(t("another_exam")):
        go_to(1)


STEP_RENDERERS = (render_upload_step, render_config_step, render_exam_step, render_results_step)


def main() -> None:
    st.set_page_config(page_title="EzGrade", page_icon="📝", layout="centered")
    init_state()
    select_ollama_model(st.session_state.get("ollama_model"))
    warm_up_in_background()
    if st.session_state.language in RTL_LANGUAGES:
        st.markdown(RTL_CSS, unsafe_allow_html=True)
    render_sidebar()
    STEP_RENDERERS[st.session_state.step]()


if __name__ == "__main__":
    main()
