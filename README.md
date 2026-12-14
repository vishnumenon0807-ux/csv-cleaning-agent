# csv-cleaning-agent

Cleans messy CSV and Excel files. It profiles the file, plans a cleaning recipe
(with simple rules, or with an LLM for the parts that need world knowledge),
asks you to confirm anything risky, applies the recipe, checks the result, and
tries again if the checks fail.

The output is a cleaned file plus a recipe: a short YAML list of cleaning
steps. Next month's export can be cleaned with the same recipe in seconds, with
no LLM, no cost and the same result every time.

```
csv-clean run orders.csv --region IN
csv-clean apply cleaned/orders.recipe.yaml orders_march.csv
```

## Why it works this way

- The LLM never writes code and never sees your rows. It reads a profile of
  each column (counts, formats, and values only for non-personal columns) and
  picks steps from a fixed list of 17 operations. Plain Python runs them.
- Nothing disappears silently. Values that can't be converted go to an issues
  file with their row number and original text. Dropped rows go to a rejected
  file with the reason.
- Merges that change meaning (Madras → Chennai, cancld → cancelled) wait for a
  person to confirm, in the terminal or the web UI.
- A recipe is reviewable like code: put it in git, review it in a pull request,
  run it in a scheduled job.

## Install

Python 3.10 or newer.

```
pip install -e .                 # CLI and rule planner
pip install -e ".[web]"          # + website and JSON API (FastAPI)
pip install -e ".[ui]"           # + simpler Streamlit interface
pip install -e ".[openai]"       # + LLM planner via OpenAI (also: anthropic, google, ollama)
pip install -e ".[all]"          # everything
```

## Use it

### Clean a file

```
csv-clean run orders.csv --region IN
```

`--region` is the country for phone numbers written without a country code
(IN, US, GB...). Steps that need a look are shown one at a time:

```
Step 5: standardise 13 values in city
  Why: The same value was spelled several ways; the most common spelling is kept.
  Check: merges 4 different spellings in city
    1. 'Hyderbad' -> 'Hyderabad'
    2. 'Mumabi' -> 'Mumbai'
    3. 'Chenai' -> 'Chennai'
    4. 'Calcutta' -> 'Calcuta'
  Enter = accept all, r = reject step, or numbers to reject (e.g. 2,4): 4
```

`--yes` accepts everything without asking. Outputs go to `cleaned/` next to the
input (or `--out-dir`):

| File | What |
|---|---|
| `orders.cleaned.csv` | the cleaned table (`--format xlsx` for Excel) |
| `orders.recipe.yaml` | the steps, to reuse or edit |
| `orders.report.md` / `.json` | what each step changed, checks, review decisions |
| `orders.issues.csv` | values that could not be converted, with row numbers |
| `orders.rejected.csv` | rows removed, with the reason |

### With an LLM

```
export OPENAI_API_KEY=...
csv-clean run orders.csv --region IN --llm openai:gpt-4.1-mini
csv-clean run orders.csv --llm anthropic:claude-sonnet-4-5
csv-clean run orders.csv --llm ollama:qwen2.5:7b        # fully local, nothing leaves the machine
```

The LLM starts from the rule-based recipe and adds what rules can't know: old
and new place names, abbreviations (Dlvd, RTO), values in the wrong unit, and
allowed-value checks. If its reply is not valid JSON, refers to a column that
doesn't exist, or produces a result that fails the checks, the problem is sent
back and it tries again (3 attempts by default). If it still fails, the
rule-based recipe is used and the report says so.

### Re-run a recipe on a new file

```
csv-clean apply cleaned/orders.recipe.yaml orders_march.csv --strict
```

If the new file is missing columns the recipe needs, it stops with a clear
error (`--allow-missing-columns` skips those steps instead). New columns pass
through untouched and are listed as a warning. Exit codes: 0 ok, 1 a check
failed (with `--strict`), 2 could not run. That makes it usable in scheduled
jobs and CI.

### Write or edit a recipe by hand

```
csv-clean plan orders.csv --region IN -o orders.recipe.yaml
# edit the YAML
csv-clean apply orders.recipe.yaml orders.csv
```

### Run without this package installed

```
csv-clean export-script orders.recipe.yaml -o clean_orders.py
python clean_orders.py input.csv output.csv      # needs only pandas
```

The script gives byte-for-byte the same output as `csv-clean apply` (there is a
test for this).

### Website

```
csv-clean web                    # http://127.0.0.1:8000
```

Drop a file on the page (or click "Try with sample data"), untick any merge
that's wrong, then see every change before downloading: changed cells show the
old value struck through in red next to the new value in blue. Downloads: the
cleaned CSV or Excel file, the recipe, the report, the values that couldn't be
converted, the removed rows, and a standalone Python script. A second page
applies a saved recipe to next month's file.

The page loads nothing from outside the server (the font is bundled), and works
on phones.

To share it with a team on your network:

```
CSV_CLEAN_TOKEN=pick-a-secret csv-clean web --host 0.0.0.0
```

| Setting | Default | What it does |
|---|---|---|
| `CSV_CLEAN_TOKEN` | none | every API call needs `Authorization: Bearer <token>`; the page asks for it |
| `CSV_CLEAN_MAX_MB` | 200 | largest upload |
| `CSV_CLEAN_JOB_TTL_HOURS` | 6 | uploads and results are deleted after this |
| `CSV_CLEAN_DATA_DIR` | system temp | where jobs are stored |
| `CSV_CLEAN_WORKERS` | 2 | files cleaned at the same time |

Or with Docker:

```
docker build -t csv-cleaning-agent .
docker run -p 8000:8000 -e CSV_CLEAN_TOKEN=pick-a-secret csv-cleaning-agent
```

### JSON API

The website is built on a JSON API that other systems can call. Interactive
docs are at `/docs` on a running server.

```
# start a job (planner=llm and model=openai:gpt-4.1-mini for the LLM planner)
curl -F file=@orders.csv -F region=IN -F auto=true http://127.0.0.1:8000/api/jobs
# check it
curl http://127.0.0.1:8000/api/jobs/<id>
# if status is needs_review, answer it: "accept", "reject" or {"steps": {"5": {"reject_pairs": [3]}}}
curl -H "Content-Type: application/json" -d '"accept"' http://127.0.0.1:8000/api/jobs/<id>/review
# download
curl -OJ http://127.0.0.1:8000/api/jobs/<id>/files/cleaned_csv
# clean a new file with a saved recipe, in one call
curl -F recipe=@orders.recipe.yaml -F file=@march.csv http://127.0.0.1:8000/api/apply
```

### Streamlit interface

```
csv-clean ui
```

A simpler single-user interface with the same features, if you prefer Streamlit.

### From Python

```python
from csv_cleaning_agent import CleaningAgent, RulePlanner, LLMPlanner, Recipe, apply_recipe, load_table

agent = CleaningAgent(RulePlanner(region="IN"))
status = agent.start("orders.csv")
if status.status == "needs_review":
    print(status.review_items)
    status = agent.resume(status.thread_id, "accept")   # or {"steps": {5: {"reject_pairs": [3]}}}
result = agent.result(status.thread_id)                 # result.df, result.issues, result.rejected
agent.save(status, "cleaned/")

# Re-run later without planning
result = apply_recipe(Recipe.load("cleaned/orders.recipe.yaml"), load_table("march.csv", sample_rows=10**12).df)
```

## Privacy

Private mode is on by default. Columns that look like personal data (names,
emails, phone numbers, addresses, dates of birth, PAN, Aadhaar and similar IDs,
bank details) are detected from the header or the values. For those the planner
sees only formats and counts, for example `+99 99999 99999: 100`, never the
values. Feedback sent back to an LLM after a failed check follows the same rule.
Detection can miss things, so hide other columns yourself:

```
csv-clean run staff.csv --hide salary,notes
```

`--show-values` turns private mode off. With the rule planner or Ollama, nothing
leaves your machine at all.

## What it handles

Reading: UTF-8 (with or without BOM), UTF-16, Windows cp1252; comma, semicolon,
tab and pipe delimiters; title rows above the header; rows with too many fields
(skipped and counted); Excel workbooks; large files (profiled from a random
sample, while duplicates are counted over the whole file).

Operations a recipe can use:

- table: `rename_columns`, `drop_columns`, `drop_duplicate_rows`, `drop_empty_rows`, `drop_rows_where_missing`
- text: `strip_whitespace`, `standardise_missing`, `change_case`, `map_values`, `regex_replace`
- types: `parse_numbers` (currency symbols, thousands separators, European decimals, percentages, accounting negatives), `parse_dates` (mixed formats, day/month order decided from the data), `normalise_phone` (E.164 via libphonenumber), `parse_booleans`
- values: `fill_missing`, `scale_where` (e.g. amounts entered in paise), `flag_outliers` (reports only)

Checks a recipe can include: `not_null`, `unique`, `type`, `allowed_values`,
`in_range`, `matches`.

## Benchmark

`benchmarks/run_benchmark.py` makes clean order data (`sample_data.py`), corrupts it (mixed date
formats, currency strings, spelling variants, duplicates, placeholders), cleans
it, and compares every cell with the original. Cells the corruption blanked out
are excluded, since nobody can recover them.

Rule planner, 2,000 rows (the same file, cleaned once):

| Column | Accuracy |
|---|---|
| customer_name | 100% |
| order_date | 100% |
| phone | 100% |
| amount_inr | 98.0% |
| status | 85.9% |
| city | 75.2% |
| overall | 93.2% |

Every remaining error needs knowledge rules don't have: Calcuta/Kovai/CBE are
Kolkata/Coimbatore, Dlvd/RTO are delivered/returned, and 2% of amounts were
entered in paise. That is the LLM planner's job; run
`python benchmarks/run_benchmark.py --llm <provider:model>` to measure a model.
The full pipeline on 103,000 rows takes about 9 seconds.

## Limits

- `apply` loads the whole file into memory. Fine for millions of rows on a
  normal laptop; for bigger data, split the file or export the script and run
  it in chunks.
- The rule planner can't know that Madras is Chennai. Use an LLM, or add the
  pairs to the recipe by hand once; they are reused from then on.
- Smaller local models sometimes return invalid recipes. The retry loop and
  the fallback to rules handle that, but larger models plan better.
- A saved recipe knows the values it was made from. Case and spacing variants
  of those are fixed in new files; a new spelling it has never seen (say "CBE")
  is left alone and reported by the "only has expected values" check.
- The test suite uses a scripted model in place of a real LLM, so provider
  integrations are exercised through LangChain's interface, not against live APIs.

## Project layout

```
csv_cleaning_agent/
  io.py          load CSV/Excel: encodings, delimiters, title rows, bad rows, sampling
  profile.py     per-column profile; personal-data detection and private mode
  runtime.py     cleaning functions shared by the engine and exported scripts
  ops.py         the 17 operations (typed with Pydantic)
  recipe.py      recipe format, YAML, checks, static validation
  engine.py      apply a recipe; issues and rejected rows
  planners.py    RulePlanner and LLMPlanner
  validation.py  run checks, build feedback for the planner
  agent.py       the LangGraph graph: profile, plan, review, apply, validate
  report.py      write outputs and the Markdown report
  export.py      recipe -> standalone script
  cli.py         csv-clean command
  web/           FastAPI website and JSON API (server.py, static/)
  app.py         Streamlit interface
csv_cleaning_agent/sample_data.py  test data with a known answer (data/make_messy.py runs it)
benchmarks/run_benchmark.py  accuracy against that answer
docs/how-it-works.md         design walkthrough
tests/                       72 tests
```

## Development

```
pip install -e ".[dev]"
python -m pytest
```

GitHub Actions runs the tests and the benchmark on Ubuntu and Windows with
Python 3.10, 3.12 and 3.13.

## Licence

MIT
