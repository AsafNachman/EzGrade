# System design

Related documents: [proposal](01-proposal.md) · [requirements](03-requirements.md) · [backlog](backlog.md) · [main screen sketch](ui-sketch.png)

## 1. Architecture

EzGrade is a single-process Python application with a layered architecture. Each layer only calls the layer below it:

```
┌──────────────────────────────────────────────────────────────┐
│ Presentation   app.py (Streamlit UI) · i18n.py (EN / HE)     │
├──────────────────────────────────────────────────────────────┤
│ Application    parser.py · generator.py · grader.py          │
│ logic          offline_questions.py · validator.py           │
├──────────────────────────────────────────────────────────────┤
│ AI access      llm_client.py ── Gemini API / local Ollama    │
├──────────────────────────────────────────────────────────────┤
│ Data           models.py (Pydantic) · storage.py (data/*.json)│
└──────────────────────────────────────────────────────────────┘
```

The UI is a simple state machine with four steps: *Upload syllabus → Configure exam → Take the exam → Results*. All data passed between components is a typed, validated Pydantic model (`SyllabusTopic`, `Exam`, `Question`, `ExamSubmission`, `ExamResult`), so invalid AI output fails at the boundary instead of reaching the UI.

### Components and responsibilities

| Component | Responsibility | Stories |
| --- | --- | --- |
| `app.py` - Streamlit UI | Screens for the 4 steps, sidebar (AI engine status, model choice, progress, language), progress bar, session state | all |
| `i18n.py` | English and Hebrew texts for the interface | all |
| `parser.py` - syllabus parser | Reads text from PDF/TXT/MD; splits it into sections and classifies them (topics / administrative / other); extracts topics and subtopics from lists, schedules and headings; sends this draft to the AI to refine it | US1 |
| `generator.py` - exam generator | Splits the questions across topics, asks the AI for batches of questions, validates them, removes duplicates, retries, tops up with offline questions, shuffles options | US2 |
| `offline_questions.py` | Built-in question bank and questions built from the syllabus structure, used without AI or to fill gaps | US2 |
| `validator.py` | Sanitizes input text and checks an exam (distinct options, valid answer index, known topics) | US1, US2 |
| `grader.py` | Total score, per-topic breakdown, weak topics (below 70%), feedback per question | US3 |
| `llm_client.py` - AI access | Chooses the AI engine (Gemini if a key exists, else a local Ollama model, else none); sends prompts with a JSON schema; never raises - returns fallback data on any failure | US1, US2 |
| `models.py` | Shared strict data models | all |
| `storage.py` | Saves exams and results as JSON files in `data/`; exports an exam to Markdown | US3 |

### The AI component

The AI is a **component, not an autonomous agent**: the application decides every step, and the model is called for two well-defined tasks with a fixed output structure:

1. **Topic refinement** (US1): input - the syllabus text and the rule-based topic draft; output - `{"topics": [{"title", "subtopics"}]}`.
2. **Question writing** (US2): input - topics, difficulty instructions, the number of questions per topic and the questions already written; output - a list of `{topic_id, question_text, solution, correct_answer, wrong_answers[3], explanation}`. The `solution` field comes *before* the answer, so the model works the problem out before committing to an answer.

With a local engine, Ollama enforces the JSON schema while the model writes (constrained decoding). Every result is then validated by Pydantic and `validator.py`. On any failure the system falls back to offline behavior (NFR4).

## 2. Design pattern: Strategy

**Where:** two places in the core.

- **Difficulty levels** - `DifficultyStrategy` (abstract) with `EasyDifficultyStrategy`, `MediumDifficultyStrategy` and `HardDifficultyStrategy`. Each strategy provides its own prompt instructions; `ExamGenerator` holds a strategy and calls it without knowing which one it is (`set_strategy` can replace it at runtime). `get_strategy("medium")` is a small factory that maps the UI choice to a strategy.
- **AI engines** - `LLMProvider` (abstract) with `GeminiProvider` and `OllamaProvider`, both implementing `generate(prompt, json_schema)`. `get_provider()` picks the first available engine (Gemini → Ollama → none).

**Why Strategy fits:**

- The *algorithm* (how to build a prompt, which engine answers it) varies, while the *workflow* around it (batching, validation, fallback) stays the same. Strategy puts each variation in its own class, so the generator has no `if difficulty == ...` or `if engine == ...` branches.
- **Open/closed:** adding an "exam-like" difficulty or another engine (e.g. an OpenAI-compatible server) means adding one class, without changing `ExamGenerator`, the parser or the UI.
- **Testability:** tests inject a fake engine into `ExamGenerator` (dependency injection), so the generator's logic is tested without any real AI.

**Alternative considered:** a single function with `if/elif` per difficulty and per engine. It is shorter at first but mixes concerns, and every new difficulty or engine changes tested code.

## 3. Design alternatives for the core: generating the exam

The core of the system is turning selected topics into a set of correct questions (US2). We compared two designs.

**Alternative A - one free-text request.** Send one prompt ("write N questions on these topics") to a cloud chat model and parse the text answer (for example lines like `Q1.`, `A)`, `Answer: B`).

**Alternative B - batched structured generation with validation and fallback (chosen).** Ask for at most 5 questions per request in a JSON schema, assigning each batch to the topics that have the fewest questions so far. Validate every question, drop duplicates, retry a limited number of times, and fill any gap with offline questions. The engine is pluggable (local Ollama by default, Gemini optional).

| Criterion | A: one free-text request | B: batched, structured, validated (chosen) |
| --- | --- | --- |
| Output reliability | Text formats vary; parsing breaks easily | JSON schema enforced while generating, plus validation |
| Correct answer keys | Model often picks the answer before reasoning | "Solution first" field; in our tests wrong keys dropped from 3 of 5 to 0 of 5 |
| Balance across topics | Not controlled; some topics get no questions | Planned per batch (largest deficit first) |
| Large exams (20-30 questions) | Long answers get cut off or repeat | Small batches; duplicates removed |
| Failure handling | All-or-nothing | Partial results kept; retries; offline top-up |
| Progress feedback | None until the end | Progress bar after each batch |
| Works without internet / API key | No | Yes (local model or offline mode) |
| Speed | One request; fast on a cloud model | Several requests; slower on a weak computer (mitigated by model choice) |
| Implementation effort | Low | Higher (planner, validation, retry logic, tests) |

**Decision: Alternative B.** Correct questions are the product's core value (objective O2), and the system must work without an API key or internet (NFR1). B costs more effort and more requests, but it is the only option that controls correctness, topic balance and failures. To limit the speed cost, the user can choose a smaller local model in the sidebar.

## 4. Diagrams

All diagrams are in [`docs/diagrams/`](diagrams). The `.mmd` files are the Mermaid sources of the images.

- **Use case diagram** - [use-case.png](diagrams/use-case.png) ([source](diagrams/use-case.mmd))
- **Class diagram** - [class-diagram.png](diagrams/class-diagram.png) ([source](diagrams/class-diagram.mmd))
- **Sequence diagram** for the central story (upload → topics → generate exam) - [sequence.png](diagrams/sequence.png) ([source](diagrams/sequence.mmd))

![Use case diagram](diagrams/use-case.png)

![Class diagram](diagrams/class-diagram.png)

![Sequence diagram](diagrams/sequence.png)

## 5. Main screen

The main screen is the "Configure exam" step, where the central story starts: [ui-sketch.png](ui-sketch.png).

![Main screen sketch](ui-sketch.png)

## 6. Decision and task allocation

**Decisions:** Python + Streamlit for a fast single-page UI; Pydantic for strict data models; Strategy for difficulties and AI engines; Alternative B for exam generation; a local model (Ollama) as the default engine so no API key or payment is needed, with Gemini as an option.

**Task allocation** (the "Done so far" column follows the commit history on GitHub):

| Team member | Responsible for | Done so far |
| --- | --- | --- |
| Asaf Nachman | Team coordination; architecture; AI access (`llm_client.py`); syllabus parser; offline questions; Hebrew interface; documentation | Project skeleton and data models, proposal, local AI engine and model picker, parser rewrite, offline questions, i18n, README |
| Eliran Keinan | Exam generator and difficulty strategies (`generator.py`) | Exam generator with the Strategy pattern and its tests |
| Yuval Mitrani | Grading and results (`grader.py`), UI updates | First parser version, grader and its tests, app and README updates |
| Salah Jaber | _to be filled in by the team_ | Proposal updates |
| Roi Hatamov | _to be filled in by the team_ | _to be filled in_ |
| Ilai Sformes | _to be filled in by the team_ | _to be filled in_ |
