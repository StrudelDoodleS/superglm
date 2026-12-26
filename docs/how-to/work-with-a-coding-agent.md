# Work with a coding agent

`superglm` ships built-in instructions for coding agents — Claude Code, Codex, Cursor and other tools that read the Agent Skills format. Two skills sit inside the installed package as plain text files, so they always match the version you have installed:

- `superglm` for building, checking and handing over models.
- `superglm-editor` for opening the browser editor and applying recorded adjustments.

## Install the skills in a project

Run this command from your project folder after installing `superglm` into a project `.venv` or an active conda environment:

```bash
uvx library-skills --claude --yes --skill superglm --skill superglm-editor
```

It links both skills into `.agents/skills/` (read by Codex, Cursor and other Agent Skills tools) and `.claude/skills/` (read by Claude Code), and finishes with `Installed 4 skill target(s).` Naming `--skill` keeps skills from `superglm`'s own dependencies out of your project. On Windows without permission to create symbolic links, use `library-skills install --copy`.

If `superglm` lives in a virtual environment outside the project folder or in a plain Python install, `library-skills` finds no environment, prints `No changes needed.` and exits with code 0. Copy the skills directly with the Python that has `superglm` installed instead (replace `.claude/skills` with `.agents/skills` for Codex or Cursor, and re-run after upgrading `superglm`):

```bash
python -c "import shutil, superglm, pathlib; shutil.copytree(pathlib.Path(superglm.__file__).parent / '.agents/skills', '.claude/skills', dirs_exist_ok=True)"
```

Start a fresh session in your coding agent afterwards so it loads the new skills.

## What to ask for

Once the skills are installed, ask in plain language:

- "Build a claim-frequency model from this table and write a one-page report."
- "Test whether this new column improves held-out predictions."
- "Open this fitted model in the browser editor so I can review the curves."
- "Apply +10% to these regions, check the predictions, and save the edited model with its record."

## What the skills guide an agent to do

- Hold rows back before the first fit, keeping repeated customers on the same side.
- Supply exposure once, never as both an offset and a sample weight.
- Judge every modelling change on held-out rows rather than training deviance.
- Inspect levels with zero or few claims and report how each was handled.
- List the assumptions it made in the handover report.

## What they do not do

The skills do not decide commercial adjustments and do not prove that a model is sound. Read the handover report, inspect the checks and review every curve yourself before relying on the model.

## Privacy and data handling

The skills are local text files and send nothing anywhere. Your coding agent still sends whatever it reads — including any rows, tables or summaries you ask it to inspect — to its model provider. Whether your data may be sent to that provider is for your organisation to settle.

## Update, check and remove

When installed as links with `uvx library-skills`, upgrading `superglm` in the same Python environment updates the skills automatically. Because the link paths contain the Python version, switching to a new Python version breaks them; re-run the install command above to repair them.

Check whether installed links are up to date (exits with code 1 if anything needs updating):

```bash
uvx library-skills --claude --check
```

Remove both skills from the project:

```bash
uvx library-skills remove --claude --yes superglm superglm-editor
```

## Next steps

- [Recommended workflows](recommended-workflows.md)
- [Editing a fitted model](../tutorials/edit-a-model-in-the-browser.md)
- [Validation and model comparison](compare-models-on-holdout.md)
