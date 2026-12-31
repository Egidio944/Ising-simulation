# Use of generative AI

I used an AI assistant as a tutor to learn Python, Git, pytest and the project structure.
All code was run locally; results in this repository come from local executions, not from AI.

Errors found and corrected during development:
- IndentationError in test files (fixed by correcting indentation).
- `accept_move` returned `np.bool_` instead of Python `bool` (fixed with `bool(...)`).
- `plot_scan` failed when the output directory did not exist (fixed with `mkdir(parents=True, exist_ok=True)`).
- `pyproject.toml` lost the `version` field during an edit (restored).

Verification: every change was checked with `python -m pytest`; the test suite now has 30 passing tests.
Limitations: AI suggestions were treated as drafts and verified against tests and course notes.