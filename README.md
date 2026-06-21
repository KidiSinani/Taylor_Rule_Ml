# Taylor Rule vs. ML Reaction Function

Replicates and extends the classic comparison of the OLS-estimated Taylor (1993)
rule against ML-based reaction functions (Random Forest, XGBoost) for the US
effective Fed Funds Rate.

## Setup

```bash
cd Taylor_Rule_ML
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You'll need a free FRED API key (https://fred.stlouisfed.org/docs/api/api_key.html).
Set it as an environment variable:

```bash
export FRED_API_KEY="your_key_here"
```

## Workflow (run from VS Code integrated terminal, not the extension's GUI panel —
see note below)

Open a Claude Code session in this directory:

```bash
claude
```

Then delegate to the subagents in order:

```
Use data-pipeline to pull and prepare the FRED data.
Use model-builder to fit the OLS Taylor rule, Random Forest, and XGBoost models.
Use backtest-validator to check for lookahead bias and overfitting.
Use report-writer to produce the final report.
```

Use `numbers-runner` any time you want a script re-run without flooding the
main session with output:

```
Use numbers-runner to run src/run_pipeline.py and tell me if anything's wrong.
```

## Why terminal, not the VS Code extension panel

Custom subagents in `.claude/agents/` are currently NOT recognized by the
VS Code extension's Task tool (only built-in agent types work there as of
mid-2026) — this is a known open bug. Run `claude` in the integrated terminal
(`` Ctrl+` ``) for custom subagents to actually trigger. You can still use the
extension panel for diffing/editing files side by side in the same window.

## Project structure

```
Taylor_Rule_ML/
├── CLAUDE.md              # project context, loaded every session
├── .claude/agents/        # subagent definitions
├── data/
│   ├── raw/                # untouched FRED pulls
│   └── processed/          # cleaned/merged data + model predictions
├── src/                    # pipeline code (data, models, evaluation)
├── notebooks/              # exploration only — not the source of truth
├── reports/
│   ├── assumptions.md      # every non-obvious choice, logged
│   └── taylor_rule_ml_report.md   # final paper-style writeup
└── figures/                # plots referenced by the report
```

## Output

A short (1500-2500 word) applied-econ style report in `reports/`, covering
data, methodology, results, and an honest discussion of where/why ML diverges
from the textbook Taylor rule — built for a portfolio piece, not a journal
submission, but written at that level of rigor.
