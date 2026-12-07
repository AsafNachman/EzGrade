# Project Proposal: EzGrade - from a course syllabus to a practice exam

**Team:** Asaf Nachman, Roi Hatamov, Ilai Sformes, Eliran Keinan, Yuval Mitrani, Salah Jaber

## 1. Problem and need

**Who:** university and college students preparing for a course exam.

**Situation:** in the weeks before an exam, a student wants to check what they actually know, topic by topic. Past exams are often unavailable, outdated (the syllabus changed), or come without solutions. Re-reading slides feels productive but does not show what the student cannot yet solve.

**What is hard or missing:** practice material that (a) matches *this* course's topics, (b) is at a chosen difficulty, (c) is checked immediately with an explanation, and (d) shows which topics are weak, so the remaining study time goes where it is needed. Creating such material by hand takes hours.

**Why it matters:** active self-testing ("retrieval practice") is one of the most effective study methods, but students skip it when there is no ready material.

**The need (independent of any solution):** *a quick way to get reliable, course-specific practice questions and a per-topic picture of one's weak spots.*

## 2. Proposed solution

EzGrade is a web app where a student uploads the course syllabus (PDF or text). The system extracts the course topics, the student picks topics, a difficulty and a number of questions, and the system writes a multiple-choice practice exam. After submitting, the student gets a score, a per-topic breakdown, the weak topics (below 70%) and an explanation for every question.

It answers the need because the syllabus is something every student has, so the questions follow the official course topics without manual work. This is an initial proposal and may change as we test it.

## 3. Users and stakeholders

| Who | Role | What they need |
| --- | --- | --- |
| Students | Main users | Relevant, correct questions; fast results; free; their data stays private |
| Lecturers / teaching assistants | Indirect (they write the syllabus; their course is the subject) | Questions that stay within the course scope; no misuse for graded work |
| The college | Indirect | Privacy and academic integrity policies are respected |
| AI model providers (Google Gemini, open models served by Ollama) | Dependency | Use within their license and terms of use |
| Course instructor (of this project) | Evaluates the project | A documented engineering process |
| Our team | Builds and maintains the system | A scope that fits the semester |

## 4. Current state and alternatives

| Alternative | What it offers | What is missing |
| --- | --- | --- |
| Past exams in student drives | Real exam questions | Often outdated, no solutions, not per topic |
| Quizlet / Anki | Good for memorization, progress tracking | Cards are written by hand; not generated from the syllabus |
| ChatGPT / Gemini chat | Can write questions on request | Needs prompt writing each time; no exam flow, grading or weak-topic report; answers are not checked; course content is sent to an external service |
| Document-based AI tools (e.g. NotebookLM) | Quizzes from uploaded documents | Needs an account; not built around the syllabus topics and a weak-topic report |
| Textbook exercises | Reliable | Not aligned with this course's syllabus or chosen difficulty |

**Why switch:** one flow from syllabus to graded exam, scoped to the course topics, with a weak-topic report, free, and able to run fully on the student's own computer without an account or API key.

## 5. Goal, objectives and metrics

**Goal:** help a student find their weak course topics quickly using practice questions generated from the syllabus.

Objectives for the first version, measured on a test set of **5 public syllabi** (at least 2 in Hebrew and 2 in English, from different fields). The metrics were chosen before measuring; the target date is the final submission.

| # | Objective | Metric | Target |
| --- | --- | --- | --- |
| O1 | Topics are found correctly | Share of the syllabus's main topics that appear in the extracted list; non-topic items (grading, bibliography...) in the list | ≥ 80% found, ≤ 1 non-topic item per syllabus |
| O2 | Questions are correct | Share of generated questions whose marked answer is correct and unique, checked by a team member who knows the subject (30 questions) | ≥ 90% |
| O3 | Questions are on topic | Share of questions that match the topic they are assigned to | ≥ 90% |
| O4 | Fast enough to use | Time to generate a 5-question exam with the recommended local model on a GPU with 8 GB | ≤ 90 seconds |
| O5 | Useful to students | Classmates (5+) who try it and say they would use it again before an exam | ≥ 4 of 5 |

## 6. The first version and its boundaries

**Includes:** upload a syllabus (PDF/text) and extract topics (editable); configure and generate a multiple-choice exam (topics, easy/medium/hard, 1-30 questions); take it and get a score, per-topic breakdown, weak topics and explanations; English and Hebrew interface.

**Assumption tested:** *a syllabus alone gives an AI model enough context to write correct, on-topic practice questions that point a student to their weak topics.* We check it with O1-O3 (manual review of generated topics and questions) and O5 (short feedback from classmates).

**Postponed to later versions:** user accounts and progress tracking across sessions; open (non-multiple-choice) questions; using lecture notes or slides as extra context; sharing exams with classmates; automatic second-pass checking of answers by another model; scanned PDFs (OCR).

**Not meant to do:** replace official exams or grade real coursework; answer graded assignments; store personal or college data.

## 7. Feasibility, constraints and risks

**Feasibility:** the team knows Python; the stack (Streamlit UI, Pydantic models, pypdf, local models through Ollama) is free and documented. A working prototype of the main flow already runs, so the version is feasible within the semester.

| Risk / constraint | Impact | Mitigation |
| --- | --- | --- |
| The AI writes wrong answer keys or off-topic questions | Students learn wrong things | Structured JSON output with validation; the model must write a solution before choosing the answer; explanations shown for every answer; manual review in testing (O2, O3) |
| Local models need a strong computer (GPU) | Slow or unusable on weak laptops | Model choice in the app with a recommended small model; optional Gemini; an offline mode without AI |
| Syllabi have very different formats; PDF text extraction is imperfect (e.g. Hebrew words glued together) | Wrong or missing topics | Section-aware parser for English and Hebrew; AI refinement; the student can edit the topics |
| Dependence on external services (Gemini) | Quotas, terms changes, privacy | Local engine is the default; Gemini is optional |
| Budget | No paid services | Only free tools and free models |
| Adoption | Students keep using ChatGPT | Simpler flow and weak-topic report; tested with O5 |

## 8. Business model and use of AI

**Business model:** EzGrade is free and open source and runs on the student's own computer, so it has no running cost to cover. We choose to create value without selling it: a study tool for students. If a college later wanted it for all students, it could host one shared model server; that is out of scope.

**Role of AI:** AI is a component of the system, not an autonomous agent. It is used in two steps: (1) refining the topic list extracted from the syllabus, and (2) writing the questions, answer options and explanations. The rest (parsing, grading, weak-topic analysis, storage) is ordinary code.

**Checking AI results:** every response must match a strict JSON schema and pass validation (4 distinct options, one correct answer, a known topic); invalid output is discarded or retried; the model writes a worked solution before choosing the answer; when the AI is unavailable or fails, the app falls back to rule-based topics and offline questions and tells the user. The student can edit the topics before generating.

**Costs:** local models are free (only electricity); Gemini has a free tier. **Data and privacy:** syllabi are public course documents; the app stores no personal data; results stay in a local folder. With the default local engine, nothing leaves the computer; with Gemini, the syllabus text is sent to Google.

## 9. Open questions

- Do students actually study better with it than with a chat tool? (Needs a real comparison; O5 is only a first signal.)
- Which is the smallest local model that still reaches O2? We have only tried a few models so far.
- How well does it work for non-technical courses (humanities, law) and for scanned PDFs?
- Can answer correctness be checked automatically (for example with a second model) at an acceptable speed?
- Do lecturers object to their syllabus being used this way, and should the app say so?
