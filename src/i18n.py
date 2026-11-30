"""UI translations. Add a language by adding a dict with the same keys to ``TRANSLATIONS``."""

from __future__ import annotations

LANGUAGES: dict[str, str] = {"en": "English", "he": "עברית"}
DEFAULT_LANGUAGE = "en"
RTL_LANGUAGES = frozenset({"he"})
# Shown in both languages so a user who does not read the current one can still find it.
LANGUAGE_LABEL = "שפה / Language"

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "step_upload": "Upload syllabus",
        "step_configure": "Configure exam",
        "step_exam": "Take the exam",
        "step_results": "Results",
        "difficulty_easy": "Easy",
        "difficulty_medium": "Medium",
        "difficulty_hard": "Hard",
        "settings": "Settings",
        "llm_connected": "AI engine: {model}",
        "local_llm_note": "Runs locally on this computer, no API key needed. The first request loads the model and can take a minute.",
        "offline_mode": (
            "No AI engine found (no GEMINI_API_KEY and no local Ollama model). Topics are read by the "
            "rule-based parser, and questions come from a built-in question bank and the syllabus structure."
        ),
        "install_ollama": (
            "For AI-written questions without an API key, install [Ollama](https://ollama.com/download), "
            "then run `ollama pull {model}` in a terminal and click **Check again**."
        ),
        "no_ollama_models": (
            "Ollama is running but has no model installed. Run `ollama pull {model}` in a terminal, "
            "then click **Check again**."
        ),
        "check_again": "Check again",
        "ai_model": "Local AI model",
        "ai_model_help": (
            "Bigger models (more B = billions of parameters) write better questions but are slower. "
            "A model that fits in your GPU memory is much faster than one that does not. "
            "`{recommended}` is a good balance of speed and quality."
        ),
        "progress": "Progress",
        "saved_results": "Saved results: {count}",
        "start_over": "Start over",
        "upload_header": "1. Upload your syllabus",
        "syllabus_file": "Syllabus file",
        "paste_syllabus": "...or paste the syllabus text",
        "extract_topics": "Extract topics",
        "extracting": "Extracting topics...",
        "config_header": "2. Configure the exam",
        "found_topics": "Topics found",
        "no_topics_found": (
            "No topics were detected in this syllabus. Type the course topics below, one per line "
            "(optionally \"Topic: subtopic 1, subtopic 2\"), then click \"Save topics\"."
        ),
        "edit_topics": "Edit topics",
        "edit_topics_help": "One topic per line. Add subtopics after a colon: \"Topic: subtopic 1, subtopic 2\".",
        "save_topics": "Save topics",
        "no_questions": (
            "No questions could be created offline for these topics. Select more topics, add subtopics, "
            "or enable an AI engine (a local Ollama model or a Gemini API key)."
        ),
        "no_subtopics": "no subtopics",
        "exam_topics": "Exam topics",
        "difficulty": "Difficulty",
        "num_questions": "Number of questions",
        "back": "Back",
        "create_exam": "Generate exam",
        "generating": "Generating questions...",
        "generating_progress": "Writing questions with {model}: {done}/{total}",
        "save_exam_failed": "Could not save the exam: {error}",
        "exam_header": "3. Practice exam ({difficulty}, {count} questions)",
        "fewer_questions": (
            "Only {count} of the {requested} requested questions could be generated for these topics. "
            "Select more topics or enable an AI engine to get more."
        ),
        "offline_top_up": (
            "The AI engine wrote {llm_count} questions; the other {offline_count} come from the offline "
            "question generator."
        ),
        "validation_warning": "Validation check: {error}",
        "submit": "Submit answers",
        "save_result_failed": "Could not save the result: {error}",
        "results_header": "4. Results",
        "total_score": "Total score",
        "topic_breakdown": "Breakdown by topic",
        "col_topic": "Topic",
        "col_correct": "Correct",
        "col_total": "Total",
        "col_percent": "Percent",
        "col_weakness": "Weak topic",
        "weaknesses_header": "Weak topics (below {threshold}%)",
        "no_weaknesses": "No weak topics, well done!",
        "feedback_header": "Feedback per question",
        "your_answer": "Your answer",
        "correct_answer": "Correct answer",
        "explanation": "Explanation",
        "correct": "Correct!",
        "unanswered": "Not answered",
        "incorrect": "Incorrect",
        "download_exam": "Download exam (Markdown)",
        "another_exam": "Generate another exam",
    },
    "he": {
        "step_upload": "העלאת סילבוס",
        "step_configure": "הגדרת מבחן",
        "step_exam": "פתרון המבחן",
        "step_results": "תוצאות",
        "difficulty_easy": "קל",
        "difficulty_medium": "בינוני",
        "difficulty_hard": "קשה",
        "settings": "הגדרות",
        "llm_connected": "מנוע AI: {model}",
        "local_llm_note": "רץ מקומית על המחשב הזה, בלי מפתח API. הבקשה הראשונה טוענת את המודל ועשויה לקחת כדקה.",
        "offline_mode": (
            "לא נמצא מנוע AI (אין GEMINI_API_KEY ואין מודל Ollama מקומי). הנושאים מחולצים על ידי "
            "מפענח מבוסס-כללים, והשאלות נלקחות ממאגר שאלות מובנה וממבנה הסילבוס."
        ),
        "install_ollama": (
            "כדי לקבל שאלות שנכתבות על ידי AI בלי מפתח API, התקינו [Ollama](https://ollama.com/download), "
            "הריצו בטרמינל `ollama pull {model}` ולחצו על **בדיקה חוזרת**."
        ),
        "no_ollama_models": (
            "Ollama פועל אבל לא מותקן בו אף מודל. הריצו בטרמינל `ollama pull {model}` "
            "ולחצו על **בדיקה חוזרת**."
        ),
        "check_again": "בדיקה חוזרת",
        "ai_model": "מודל AI מקומי",
        "ai_model_help": (
            "מודלים גדולים יותר (יותר B = מיליארדי פרמטרים) כותבים שאלות טובות יותר אבל איטיים יותר. "
            "מודל שנכנס לזיכרון כרטיס המסך מהיר בהרבה ממודל שלא נכנס. "
            "`{recommended}` הוא איזון טוב בין מהירות לאיכות."
        ),
        "progress": "התקדמות",
        "saved_results": "תוצאות שמורות: {count}",
        "start_over": "להתחיל מחדש",
        "upload_header": "1. העלאת הסילבוס",
        "syllabus_file": "קובץ סילבוס",
        "paste_syllabus": "...או הדביקו את טקסט הסילבוס",
        "extract_topics": "חילוץ נושאים",
        "extracting": "מחלצים נושאים...",
        "config_header": "2. הגדרת המבחן",
        "found_topics": "הנושאים שנמצאו",
        "no_topics_found": (
            "לא זוהו נושאים בסילבוס הזה. הקלידו את נושאי הקורס למטה, נושא בכל שורה "
            "(אפשר גם \"נושא: תת-נושא 1, תת-נושא 2\"), ולחצו על \"שמירת נושאים\"."
        ),
        "edit_topics": "עריכת נושאים",
        "edit_topics_help": "נושא בכל שורה. תתי-נושאים אחרי נקודתיים: \"נושא: תת-נושא 1, תת-נושא 2\".",
        "save_topics": "שמירת נושאים",
        "no_questions": (
            "לא ניתן ליצור שאלות במצב אופליין עבור הנושאים האלה. בחרו נושאים נוספים, הוסיפו תתי-נושאים, "
            "או הפעילו מנוע AI (מודל Ollama מקומי או מפתח Gemini)."
        ),
        "no_subtopics": "אין תתי-נושאים",
        "exam_topics": "נושאים למבחן",
        "difficulty": "רמת קושי",
        "num_questions": "מספר שאלות",
        "back": "חזרה",
        "create_exam": "יצירת מבחן",
        "generating": "יוצרים שאלות...",
        "generating_progress": "כותבים שאלות עם {model}: {done}/{total}",
        "save_exam_failed": "לא ניתן לשמור את המבחן: {error}",
        "exam_header": "3. מבחן תרגול ({difficulty}, {count} שאלות)",
        "fewer_questions": (
            "נוצרו רק {count} מתוך {requested} השאלות שביקשתם עבור הנושאים האלה. "
            "בחרו נושאים נוספים או הפעילו מנוע AI כדי לקבל יותר שאלות."
        ),
        "offline_top_up": (
            "מנוע ה-AI כתב {llm_count} שאלות; {offline_count} השאלות האחרות הגיעו ממחולל השאלות האופליין."
        ),
        "validation_warning": "בדיקת תקינות: {error}",
        "submit": "הגשת תשובות",
        "save_result_failed": "לא ניתן לשמור את התוצאה: {error}",
        "results_header": "4. תוצאות",
        "total_score": "ציון כולל",
        "topic_breakdown": "פירוט לפי נושא",
        "col_topic": "נושא",
        "col_correct": "נכונות",
        "col_total": "סה״כ",
        "col_percent": "אחוז",
        "col_weakness": "נקודת חולשה",
        "weaknesses_header": "נקודות חולשה (מתחת ל-{threshold}%)",
        "no_weaknesses": "אין נקודות חולשה, כל הכבוד!",
        "feedback_header": "משוב לכל שאלה",
        "your_answer": "התשובה שלך",
        "correct_answer": "התשובה הנכונה",
        "explanation": "הסבר",
        "correct": "נכון!",
        "unanswered": "לא נענתה",
        "incorrect": "לא נכון",
        "download_exam": "הורדת המבחן (Markdown)",
        "another_exam": "יצירת מבחן נוסף",
    },
}


def translate(language: str, key: str, **kwargs: object) -> str:
    """Look up ``key`` in ``language`` (falling back to English) and fill in ``kwargs``."""
    template = TRANSLATIONS.get(language, {}).get(key) or TRANSLATIONS["en"][key]
    return template.format(**kwargs)
