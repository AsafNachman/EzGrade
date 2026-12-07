# Product backlog

Every task has a title and a priority. Priorities: **P1** = needed for the MVP / central story, **P2** = important, **P3** = nice to have.
Status: Done / In progress / To do. Stories refer to [03-requirements.md](03-requirements.md) (US1-US3).

> The live board is kept in GitHub Projects: _link to be added_ (this file is the source the board was created from).

## MVP

| # | Task | Story | Priority | Status |
| --- | --- | --- | --- | --- |
| 1 | Project skeleton: data models, module stubs, test setup | - | P1 | Done |
| 2 | Read text from PDF / TXT / MD files and pasted text | US1 | P1 | Done |
| 3 | Rule-based topic extraction (sections, lists, weekly schedule, English + Hebrew) | US1 | P1 | Done |
| 4 | AI refinement of the extracted topics (JSON schema) | US1 | P2 | Done |
| 5 | Topic editor on the "Configure exam" screen | US1 | P2 | Done |
| 6 | Difficulty strategies (easy / medium / hard prompts) | US2 | P1 | Done |
| 7 | Question generation in batches, balanced across topics, no duplicates | US2 | P1 | Done |
| 8 | "Solution first" answer format to reduce wrong answer keys | US2 | P1 | Done |
| 9 | Offline question bank and fallback when no AI engine is available | US2 | P1 | Done |
| 10 | Exam validation (4 distinct options, one correct answer, known topic) | US2 | P1 | Done |
| 11 | Local AI engine through Ollama, no API key needed | US2 | P1 | Done |
| 12 | Model picker in the sidebar, install instructions when no model exists | US2 | P2 | Done |
| 13 | Grading: total score, per-topic breakdown, weak topics (< 70%) | US3 | P1 | Done |
| 14 | Feedback per question with explanation | US3 | P1 | Done |
| 15 | Save exams and results locally; export exam to Markdown | US3 | P3 | Done |
| 16 | Hebrew / English interface (right-to-left support) | - | P2 | Done |
| 17 | Progress bar while questions are generated | US2 | P3 | Done |

## Documentation and process

| # | Task | Priority | Status |
| --- | --- | --- | --- |
| 18 | Proposal covering all 9 points | P1 | Done |
| 19 | Requirements: user stories, acceptance tests, use case | P1 | Done |
| 20 | Design document, use case / class / sequence diagrams, UI sketch | P1 | Done |
| 21 | Create the GitHub Projects board from this backlog and link it | P1 | To do |
| 22 | Sprint notes (`docs/sprints.md`) | P1 | To do |
| 23 | Review every change through a pull request with a short review note | P1 | To do |

## Evaluation (metrics O1-O5 in the proposal)

| # | Task | Priority | Status |
| --- | --- | --- | --- |
| 24 | Collect 5 public syllabi (2+ Hebrew, 2+ English, different fields) | P1 | To do |
| 25 | Measure topic extraction (O1) on the 5 syllabi | P1 | To do |
| 26 | Review 30 generated questions for correctness and topic match (O2, O3) | P1 | To do |
| 27 | Compare local models (speed and correctness, O4) and update the recommended model | P2 | To do |
| 28 | Short feedback session with 5 classmates (O5) | P2 | To do |

## Later (postponed, not in the MVP)

| # | Task | Priority | Status |
| --- | --- | --- | --- |
| 29 | Automatic second-pass check of answer keys by another model | P2 | To do |
| 30 | Progress tracking across sessions | P3 | To do |
| 31 | Open (non-multiple-choice) questions | P3 | To do |
| 32 | Use lecture notes or slides as extra context | P3 | To do |
| 33 | OCR for scanned PDFs | P3 | To do |
