# Project Guidelines — PEFT Study (`peft_study_starter`)

## 1. Repository & Layer Responsibilities
- **`src/`**: Reusable, modular Python code (data loading, PEFT/fine-tuning logic, evaluation metrics, plotting utilities). Keep notebooks free of heavy business logic.
- **`configs/`**: Experiment configurations, hyperparameters, model/dataset identifiers, and evaluation settings (YAML/JSON).
- **`notebooks/`**: Numbered, reproducible Google Colab execution notebooks (`01_...`, `02_...`, `03_...`) that invoke `src/` and `configs/`.
- **`results/`**: Tracked summary tables (CSV/JSON), benchmark metrics, and publication-ready figures (PNG/PDF/SVG).
- **`paper/`**: Manuscript source files, outlines, tables, and notes.
- **External Storage (Not in Git)**:
  - **Hugging Face**: Model weights, PEFT/LoRA/DoRA adapters, and processed/curated datasets (with clear model/dataset cards).
  - **Google Drive**: Large raw/intermediate files, training checkpoints, full run logs, and backup archives.
  - **Google Workspace**: Collaborative drafting, review notes, and experiment/literature tracking sheets—always reconciled with `results/` and `paper/`.

## 2. Reproducibility & Experiment Rules
- Fix random seeds explicitly across Python, NumPy, PyTorch, and CUDA/Colab runs, and record them in experiment logs/configs.
- Log model identifiers, PEFT method/hyperparameters, dataset splits, evaluation metrics, and timestamps/run IDs for every run.
- Do not hardcode secrets, tokens, or local-only absolute paths inside `src/` or `notebooks/`; use environment variables or config files.

## 3. Git & File Hygiene
- Never commit large binary checkpoints, raw/large datasets, virtual environments, cache directories, or API keys/tokens.
- Keep `results/` focused on reproducible summary metrics and figures referenced by the manuscript.
- Verify that local OneDrive sync has completed before running Git or `sync_to_github` operations.

## 4. Manuscript & Claim Verification
- Every numerical metric, table entry, or experimental claim in `paper/` must trace directly to an output file in `results/` and its corresponding config/run.
- Clearly distinguish empirical findings from theoretical expectations, methodological assumptions, or literature context.
- Maintain consistent terminology, notation, and citation/reference formatting across sections.

## 5. Agent Behavior in Antigravity
- Propose a concise plan and list affected files before making multi-file edits or running destructive/shell commands.
- Make minimal, targeted changes aligned with the existing codebase structure and `requirements.txt`.
- Summarize modified files, assumptions, and verification steps after completing a task.