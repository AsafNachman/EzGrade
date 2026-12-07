# EzGrade 🎓

AI-powered study & exam generator: turns any course syllabus into a customized multiple-choice practice exam, grades your answers with detailed explanations, and shows the topics you need to work on.

**Team:** Asaf Nachman, Roi Hatamov, Ilai Sformes, Eliran Keinan, Yuval Mitrani, Salah Jaber

**Who it is for:** university and college students preparing for a course exam, who want course-specific practice questions and a clear picture of their weak topics.

**Current state:** a working MVP. All three user stories work end to end: syllabus to topics, topics to exam (central story), and exam to grade and weak topics. It runs with a free local AI model, with Gemini, or without AI (offline mode), and has 239 automated tests. Next: measuring the success metrics on 5 public syllabi (see the backlog).

## Documentation

| Document | Contents |
| --- | --- |
| [Proposal](docs/01-proposal.md) | Problem, users, alternatives, objectives and metrics, first version, risks, AI use, open questions |
| [Requirements](docs/03-requirements.md) | User stories (central story marked), acceptance tests, use case |
| [Design](docs/04-design.md) | Architecture, components, design pattern, design alternatives, task allocation |
| [Backlog](docs/backlog.md) | All tasks with priority and status |
| [AI usage](docs/ai-usage.md) | AI tools and model versions used, and where their output was wrong |
| Diagrams | [Use case](docs/diagrams/use-case.png) · [Class](docs/diagrams/class-diagram.png) · [Sequence](docs/diagrams/sequence.png) |
| [Main screen sketch](docs/ui-sketch.png) | The "Configure exam" screen |

## How it works

1. **Upload a syllabus** (PDF, .txt, .md, or pasted text) and EzGrade extracts the course topics and subtopics.
2. **Configure an exam**: choose topics, a difficulty (easy / medium / hard) and the number of questions.
3. **Take the exam**: an interactive multiple-choice exam written by an AI engine (Gemini or a local model).
4. **Get results**: a total score, a per-topic breakdown, your weak topics (below 70%), and an explanation for every question.

## Getting started

### 1. Install

Requires [Python](https://www.python.org/downloads/) 3.10 or newer and Git.

**Windows (PowerShell):**

```powershell
git clone https://github.com/AsafNachman/EzGrade.git
cd EzGrade
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
git clone https://github.com/AsafNachman/EzGrade.git
cd EzGrade
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The commands call the virtual environment's Python directly, so you don't need to activate it (on Windows, activating with `.venv\Scripts\Activate.ps1` is often blocked by the PowerShell execution policy). If you do activate it, you can drop the `.venv\Scripts\` / `.venv/bin/` prefix from the commands below.

### 2. Install a local AI model (recommended, free, no API key)

1. Install [Ollama](https://ollama.com/download) and make sure it is running (it starts automatically after installation).
2. Download the recommended model (about 5 GB):
   ```bash
   ollama pull qwen3:8b
   ```

Skipping this step is fine: the app still works without AI (see "AI engine" below), and its sidebar tells you how to install a model.

### 3. Run the app

```powershell
.venv\Scripts\python -m streamlit run src/app.py      # macOS / Linux: .venv/bin/python -m streamlit run src/app.py
```

The app opens in your browser at http://localhost:8501. The first request to a local model loads it into memory and can take a minute.

### AI engine

EzGrade uses an LLM to read syllabi and write questions. It picks the first available engine:

1. **Google Gemini**, if `GEMINI_API_KEY` is set. Get a free key at [Google AI Studio](https://aistudio.google.com/apikey):
   ```bash
   export GEMINI_API_KEY="your-key"        # Windows (PowerShell): $env:GEMINI_API_KEY="your-key"
   ```
2. **A local model served by [Ollama](https://ollama.com)**: free, private, works offline, no key. EzGrade finds the Ollama server automatically.
3. **No engine**: the app still works, using the rule-based parser and offline questions described below. The sidebar shows how to install Ollama and a model, and a **Check again** button to pick it up without restarting.

#### Choosing a local model

When Ollama has more than one model installed, choose one in the sidebar under **Local AI model**. Models are listed from fastest to smartest, with their size in billions of parameters (B) and on disk (GB). By default EzGrade picks one automatically (a well-known chat model family under 30B); set `OLLAMA_MODEL` to change the default.

Bigger models write better questions and make fewer mistakes in the answer key, but they are slower. Speed depends mostly on whether the model fits in your GPU memory (VRAM): a model that does not fit runs partly on the CPU and is several times slower.

| Model | Download | Speed | Quality | Good for |
| --- | --- | --- | --- | --- |
| `qwen3:4b` | ~2.5 GB | fastest | basic, weaker Hebrew | laptops without a GPU |
| `qwen3:8b` (recommended) | ~5 GB | fast | good math and Hebrew | GPUs with 8 GB or more |
| `gemma3:12b` | ~8 GB | medium | very good Hebrew | GPUs with 12 GB or more |
| `qwen3:14b` | ~9 GB | medium | best math of the list | GPUs with 12 GB or more |

Install any of them with `ollama pull <model>`, then click **Check again** in the sidebar (or reload the page).

| Variable | Meaning |
| --- | --- |
| `EZGRADE_LLM` | `auto` (default), `gemini`, `ollama` or `none` |
| `GEMINI_MODEL` | Gemini model (default `gemini-2.5-flash`) |
| `OLLAMA_HOST` | Ollama server (default `http://127.0.0.1:11434`) |
| `OLLAMA_MODEL` | Default local model, e.g. `qwen3:8b` (the sidebar can still switch it) |
| `OLLAMA_NUM_CTX` | Local model context window in tokens (default 8192) |

### How topics are found

The rule-based parser runs first, needs no AI, and works on syllabi in English and Hebrew:

- It splits the document into sections by their headers ("Course topics:", "Course schedule", "נושאי הקורס:", "## Week 2", ...) and classifies each one as a topic list, administrative content (grading, bibliography, lecturer, requirements, learning outcomes, ...) or other.
- List items in topic sections become topics (bullets, numbered lists, schedule tables, `Week N:` lines); nested items and inline lists (`Graphs: BFS, DFS`) become subtopics.
- Without a topic section, it reads weekly headings and numbered outlines outside the administrative sections, then known computer-science concepts in free text.

When an AI engine is available, it gets the rule-based topics as a draft and refines them (fixing PDF artifacts, adding subtopics from the learning outcomes). You can always edit the topics on the "Configure exam" step, or type them if none were found.

### How questions are written

With an AI engine, questions are requested in batches of 5, balanced across the selected topics, without repeats. The model must write a worked solution *before* it commits to the correct answer, which noticeably reduces wrong answer keys on calculation questions. Without an AI engine (or to top up when the model returns too few questions), offline questions are used: a built-in bank of computer-science questions matched by keyword, plus questions built from the syllabus structure, in the syllabus language. The app tells you when an exam contains offline questions or fewer questions than requested.

### Language

The interface is available in English (default) and Hebrew. Switch it under **Settings** in the sidebar.

### Run the tests

```powershell
.venv\Scripts\python -m pytest      # macOS / Linux: .venv/bin/python -m pytest
```

The tests never call a real LLM (Gemini or Ollama), so no key or model is needed.

## Project structure

```
src/
  app.py         Streamlit user interface
  parser.py      Syllabus -> list of topics
  generator.py   Topics -> multiple-choice exam
  offline_questions.py  Question bank used when no AI engine is available
  i18n.py        UI translations (Hebrew / English)
  grader.py      Answers -> score, weak topics and feedback
  validator.py   Input sanitization and exam quality checks
  llm_client.py  Fail-safe LLM access (Gemini or local Ollama)
  models.py      Shared Pydantic data models
  storage.py     Saving exams/results and Markdown export
tests/           pytest unit tests
docs/            Proposal, requirements, design, backlog, AI usage, diagrams, UI sketch
```
