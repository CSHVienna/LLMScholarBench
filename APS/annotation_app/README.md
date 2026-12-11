# Author annotation app

Manual annotation of **inferred gender**, **inferred ethnicity**, supporting **profile URL** and **image URL**, and free-text **notes** for the authors in
`data/annotations/authors_manual_evaluation_valid.xlsx` (Sheet1; options come from the `gender` / `ethnicity` tabs).
Stdlib-only Python: no pandas/openpyxl needed.

```bash
# from APS
python3 code/annotation_app/server.py --annotator <your-name>   # then open http://localhost:8765
```

On VSCode Remote the port is forwarded automatically (or add it in the *Ports* tab). Every change autosaves to
`results/annotations/authors_manual_evaluation_annotations.json` (source of truth, with metadata) and a `.csv` mirror;
re-running the server resumes from those files. Options: `--xlsx`, `--out_dir`, `--out_name`, `--port`.

Search panes embed Google via `igu=1`. If Google shows a consent wall or blocks the frame, use **Popup** mode
(two browser windows that follow along) or the ↗ buttons.
Clicking a result *inside* a pane usually fails: most sites forbid being framed. Ctrl/⌘-click to open it in a new tab,
and use the ↺ button to get back to the results.

**Claude mode** (`Claude` button or `⇧A`) replaces the search panes with a research chat. The prompt is pre-filled with
the author's name, ORCID and APS record, and asks for a final JSON block that **Apply suggestion** copies into the form.
Check what it fills in against the cited sources before you keep it.
- **↗ claude.ai** opens the same prompt in a new claude.ai chat. It works with your Claude account and needs no setup.
  claude.ai can't be shown inside the page because it blocks iframes.
- **Ask Claude** runs it in the page through the API, with web search and fetch. Run `pip install anthropic` and export
  `ANTHROPIC_API_KEY` first (plus `ANTHROPIC_WORKSPACE_ID` if the key is not scoped to a workspace). Each call is billed. Every answer is logged with its prompt and parsed JSON in `results/annotations/claude_answers.json`; full transcripts go to `results/annotations/claude_transcripts/<id>.json`.
  Options: `--claude_model` (default `claude-opus-5-5`), `--claude_effort` (default `medium`).

**Start screen.** Opening the app shows three tasks; ← Tasks returns to it from every page. Both perceived passes
(`/perceived.html?pass=blind|name`) save to their own files in `results/annotations/` (`authors_perceived_<pass>_annotations.json`
+ `.csv`, with `perceived_gender`, `perceived_ethnicity`, `notes`), so the full annotations are never changed. Each shows
the authors in its own fixed shuffled order.
- **Full annotation** (`/?task=full`): this page.
- **Perceived, blind**: the authors with a *found* gender or ethnicity, with what the full annotation offered except the
  documented evidence: name, alternative names, publication record, the full name (`Name:` line of the notes) and photo
  found in the full annotation, and which person the full-pass Claude research identified (profile domain and names).
  No ORCID, profile pages (which may state pronouns or birthplace), the rest of the notes, or full-annotation labels.
  Its Claude pane may search the web to confirm who the person is; pronouns, titles, gendered family and job words,
  and places of origin in its answers are masked (`[they]`, `[parent]`, `[place]`), and only the sites consulted are listed.
- **Perceived, name only**: all authors, showing only the name the inference tools were given (the pipeline's longest
  name variant, exported by `notebooks/gt_evaluation.ipynb` to `results/annotations/tool_input_names.csv`, with the
  first and last name as the pipeline split it). Instead of Claude, two Google searches are shown one above the other:
  `<first name> gender name` and `<last name> lastname` (editable; ↗ opens a search in a new tab).

Unmasked Claude transcripts of the blind pass stay on disk (`claude_answers_perceived_blind.json`,
`claude_transcripts_perceived_blind/`). Option: `--claude_blind_effort` (default `medium`).

Keys: `←/→` navigate · `N` next to-do · `1–4` gender · first letter = ethnicity (`A`sian, `B`lack, `L`atino, `M`ENA, `H`awaiian/PI, `I`ndigenous, `W`hite, `U`nknown) · `F/P/C` gender based on found/perceived/can't tell (`⇧F/⇧P/⇧C` for ethnicity) · `⇧W/⇧I/⇧B` web/images/both · `⇧A` Claude · `/` notes.

**Based on**: every label records whether it was *found* (the person's own words: pronouns, bio) or *perceived* (photo, name, background knowledge), or *can't tell* (= unknown). Authors annotated before this field existed show as partial until both bases are set.
