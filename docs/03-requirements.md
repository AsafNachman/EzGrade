# Requirements

**System:** EzGrade turns a course syllabus into a multiple-choice practice exam, grades it, and shows the student's weak topics.
**Users:** students preparing for a course exam. Secondary actor: the AI engine (a local model served by Ollama, or Google Gemini).
**Backlog:** [docs/backlog.md](backlog.md) (every task has a title and a priority; the GitHub Projects board is created from it).

## 1. User stories

The MVP has three user stories. **US2 is the central story**: it is the reason the system exists.

### US1 - Extract the course topics from a syllabus

> As a **student**, I want to **upload my course syllabus and get the list of course topics**, so that **I can choose what to practice without typing the topics myself**.

Acceptance tests:

| ID | Given | When | Then |
| --- | --- | --- | --- |
| AT1.1 | A PDF, TXT or MD syllabus, or pasted text | I click "Extract topics" | The "Configure exam" screen opens and lists the topics, each with its subtopics |
| AT1.2 | A syllabus with administrative sections (grading, bibliography, lecturer, requirements, credits) | Topics are extracted | None of those sections appears as a topic |
| AT1.3 | A Hebrew syllabus with a "נושאי הקורס" section of bullet points | Topics are extracted | Each bullet becomes a topic, written in Hebrew |
| AT1.4 | No AI engine is available | Topics are extracted | Topics still come from the rule-based parser, and the sidebar says the app is in offline mode |
| AT1.5 | A file or text with no recognizable topics | Topics are extracted | A message says no topics were found, and I can type topics in the topic editor |
| AT1.6 | Extracted topics | I edit them in "Edit topics" (one per line, `Topic: subtopic, subtopic`) and click "Save topics" | The list shows my edited topics |
| AT1.7 | An empty file or empty text | I click "Extract topics" | An error message is shown and nothing else changes |

### US2 - Generate a practice exam (central story) ★

> As a **student**, I want to **choose topics, a difficulty level and a number of questions and get a multiple-choice exam on them**, so that **I can test myself on exactly the material I need to study**.

Acceptance tests:

| ID | Given | When | Then |
| --- | --- | --- | --- |
| AT2.1 | Topics are selected, difficulty "Medium", 5 questions, an AI engine is available | I click "Generate exam" | An exam with 5 questions opens; each has exactly 4 different options and exactly one correct answer |
| AT2.2 | Several topics are selected | The exam is generated | Every question belongs to one of the selected topics, and the questions are spread across the topics (no topic gets 2 more questions than another, unless the AI failed for it) |
| AT2.3 | A Hebrew syllabus | The exam is generated | The questions, options and explanations are in Hebrew |
| AT2.4 | Generation is running | I wait | A progress bar shows how many questions are ready, and the name of the AI model |
| AT2.5 | The AI engine is unavailable or returns invalid output | I click "Generate exam" | An exam is still created from offline questions, and a note says how many questions are offline questions |
| AT2.6 | No topic is selected | I look at the "Generate exam" button | The button is disabled |
| AT2.7 | The same exam | I read the questions | No question appears twice, and no option is "all of the above" / "none of the above" |
| AT2.8 | A team member who knows the subject reviews 30 generated questions | Each answer key is checked | At least 90% are correct (metric O2; checked manually) |

### US3 - Get a grade and see my weak topics

> As a **student**, I want to **submit my answers and get a score, a per-topic breakdown and explanations**, so that **I know which topics to study before the real exam**.

Acceptance tests:

| ID | Given | When | Then |
| --- | --- | --- | --- |
| AT3.1 | An exam where I answered every question | I click "Submit answers" | The total score is the percentage of correct answers |
| AT3.2 | An exam with several topics | I submit | A table shows correct / total / percentage for every topic |
| AT3.3 | A topic where I scored below 70% | I submit | The topic is listed under "weak topics" |
| AT3.4 | All topics at 70% or above | I submit | A message says there are no weak topics |
| AT3.5 | Questions I did not answer | I submit | They count as wrong and are marked "unanswered" in the feedback |
| AT3.6 | The results screen | I open a question's feedback | I see my answer, the correct answer, and an explanation |
| AT3.7 | The results screen | I click "Download exam" | A Markdown file with the questions, answers and explanations is downloaded |

Most acceptance tests are also covered by automated tests in [`tests/`](../tests) (for example `test_hebrew_topic_section_with_bullets_ignores_metadata_and_bibliography` for AT1.2-AT1.3, `test_without_llm_backend_uses_real_offline_questions` for AT2.5, `test_wrong_topic_is_flagged_as_weakness` for AT3.3). AT2.8 and the full flow are checked by hand.

### Supporting stories (already implemented, not part of the MVP scope)

- As a student, I want to **choose which local AI model writes the questions**, so that I can trade quality for speed on my computer.
- As a Hebrew-speaking student, I want the **interface in Hebrew**, so that it is comfortable to use.

## 2. Use case: Generate a practice exam (US2)

| | |
| --- | --- |
| **Primary actor** | Student |
| **Secondary actor** | AI engine (local Ollama model or Gemini) |
| **Goal** | Get a multiple-choice exam on chosen course topics |
| **Preconditions** | The student uploaded a syllabus and the topic list is shown (US1) |
| **Postcondition (success)** | An exam with the requested number of valid questions is shown and saved locally |
| **Trigger** | The student clicks "Generate exam" |

**Main flow**

1. The student selects the topics to include (all are selected by default).
2. The student chooses a difficulty (easy / medium / hard) and a number of questions (1-30).
3. The student clicks "Generate exam".
4. The system splits the requested questions evenly across the selected topics and asks the AI engine for a batch of up to 5 questions.
5. The AI engine returns questions in the required structure: topic, question, worked solution, correct answer, three wrong answers, explanation.
6. The system validates each question (known topic, 4 distinct options, no "all of the above"), drops invalid ones and duplicates, and updates the progress bar.
7. Steps 4-6 repeat until the exam has the requested number of questions.
8. The system shuffles the answer options, validates the whole exam and saves it.
9. The system shows the exam (step 3 of the app).

**Alternative flow A - the AI engine is unavailable or keeps failing** (branches from step 4 or 7)

- 4a. No AI engine is reachable (no Gemini key, Ollama not running or no model installed), or after the retry limit the AI returned fewer questions than requested.
- 4b. The system fills the missing questions from the offline question bank and from questions built from the syllabus structure, in the syllabus language.
- 4c. The use case continues at step 8; the exam screen shows a note that says how many questions came from the AI and how many are offline questions.

**Exception - no question can be produced:** if neither the AI nor the offline sources produce any question for the selected topics, the system shows an error and the student stays on the configure screen to choose other topics.

## 3. Non-functional requirements

| ID | Requirement |
| --- | --- |
| NFR1 | Works without an API key and without internet (local model or offline mode) |
| NFR2 | No personal data is collected; exams and results are stored only in the local `data/` folder |
| NFR3 | Generating 5 questions with the recommended local model on an 8 GB GPU takes at most 90 seconds (metric O4) |
| NFR4 | Any AI failure (network, invalid JSON, wrong structure) falls back to offline behavior instead of crashing |
| NFR5 | Interface in English and Hebrew, with right-to-left layout in Hebrew |
| NFR6 | Automated tests run without any AI engine (`python -m pytest`) |
