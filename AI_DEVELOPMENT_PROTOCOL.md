# AI-assisted development protocol

AI use is expected in this course. The goal is to use it the way a careful engineer uses a collaborator: to navigate, generate hypotheses, explain unfamiliar code, draft small changes, and critique results. AI output is not evidence.

## The evidence rule

Every technical claim in a submission must be supported by at least one of:

- a repository file and symbol;
- a test or runtime trace;
- an experiment with a preserved baseline;
- repository documentation or a cited paper.

“The AI said so” is never sufficient.

## Required workflow

### 1. Orient before prompting

Record:

```bash
git remote -v
git rev-parse HEAD
git status --short
rg --files | sed -n '1,120p'
```

Read `README`, installation instructions, the license, and contribution guidance. Write your own three-sentence guess about the system before asking AI.

### 2. Ask for a map, not an answer

Good initial prompts include:

- “Trace audio from the public API to the model input. Cite the files and symbols I should inspect.”
- “Where is phrase completion decided? Give me search terms and competing hypotheses.”
- “Which configuration values determine frame rate or context length? Do not guess; identify evidence.”
- “Propose three minimal experiments that distinguish these two explanations.”

### 3. Verify the map

Open every cited file. Search for the named symbols. Run the smallest relevant example or test. Record corrections when the AI invents a path, symbol, dependency, or behavior.

### 4. Make one controlled change

Preserve a baseline, change one independent variable, log the environment, and define the metric before running the experiment. Prefer a small wrapper, configuration change, instrumentation patch, or test over rewriting core code.

### 5. Ask AI to challenge the conclusion

Before submission, ask:

- “What alternative explanation fits these results?”
- “What confound have I failed to control?”
- “Which claim in my draft is stronger than my evidence?”

Accept or reject each important suggestion with a reason.

## What students submit

- `EXPERIMENT.md`, using the common template.
- A small patch, script, or notebook.
- Generated figures or short audio examples when relevant.
- `AI_LOG.md` with the most consequential prompts, incorrect suggestions, and student corrections.
- Exact repository URL and commit SHA.

## Short oral check

For major assignments, students should be prepared to explain one upstream function, one design decision, one experimental result, and one AI-generated suggestion they rejected.

