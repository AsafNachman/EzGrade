# Use of AI tools

The course requires AI tools during development and disclosure of the tool and model version. Every AI output below was checked against the requirements before it was added (reading it, running the automated tests, and running the app by hand). No personal or college data was entered into AI tools; we used public syllabi and invented examples.

## AI tools used during development

| Who | Tool and model | Used for | How the output was checked |
| --- | --- | --- | --- |
| Asaf Nachman | Cursor (AI coding assistant), model Claude Opus 5.5 | Rewriting the syllabus parser, the local AI engine (Ollama) client and model picker, batched question generation, the offline question bank, tests, README; first drafts of the proposal, requirements, design document, diagrams (Mermaid) and the UI sketch | Code: 239 automated tests, full manual run of the app on a real Hebrew syllabus. Documents: read and corrected by the team against the assignment and the code |
| _other team members_ | _tool and model version_ | _what it was used for_ | _how it was checked_ |

## Where the AI output was wrong or needed correction

| Where | What went wrong | How we found it | Fix |
| --- | --- | --- | --- |
| Original topic extraction | Course metadata ("course scope in hours", "course requirements") and bibliography entries were shown as topics | Manual test with a real syllabus | Section-aware parser that skips administrative sections |
| Generated questions (runtime, local model `gemma4:26b`) | 3 of 5 answer keys were wrong on calculation questions | Solving the questions by hand | The model must write a worked solution before choosing the answer; afterwards 5 of 5 were correct |
| Generated questions (runtime) | Explanations referred to "option B" although options are shuffled | Reading the results screen | Prompt rule: refer to answers by content, never by position |
| Generated questions (runtime) | One question gave a probability table that sums to 2 (invalid premise) | Manual review | Not fixed yet; planned: second-pass check (backlog #29) and manual review (AT2.8) |
| AI-written code | The local model was reloaded on every request because the warm-up call used a different context size, making the first request ~1 minute slower | Timing the app, `ollama ps` | Same options for warm-up and requests |
| AI-written code | Exam creation failed after Streamlit reloaded the code during a session (stale data-model class) | Manual end-to-end run | Topics are passed to the exam as plain data |

## AI inside the product

| Engine | Model | Role |
| --- | --- | --- |
| Ollama (local, default) | Chosen by the user in the sidebar; recommended `qwen3:8b`; tested with `gemma4:26b` (Ollama 0.40.19) | Topic refinement and question writing |
| Google Gemini (optional, needs `GEMINI_API_KEY`) | `gemini-2.5-flash` | Same roles |

How the product checks AI results, its costs and privacy are described in [01-proposal.md](01-proposal.md) section 8 and [04-design.md](04-design.md) section 1.
