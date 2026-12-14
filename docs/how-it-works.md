# How it works

This walks through one run of `csv-clean run orders.csv --llm openai:gpt-4.1-mini --region IN`,
step by step, with the file that does each part and the reasons behind the design.

## The idea in one paragraph

An LLM is good at knowing that Madras is Chennai and that "RTO" means returned.
It is bad at doing the same thing to a million rows consistently, it costs money
per call, and it should not see customer data. So the LLM never touches rows.
It writes a short plan (a recipe) from a summary of the file, ordinary Python
runs the plan, and checks decide whether the plan worked. The plan is saved, so
the next file needs no LLM at all.

## 1. Load the file (`io.py`)

Real exports are messy before you even get to the data: Excel on Windows writes
cp1252 or UTF-8 with a byte-order mark, European locales use semicolons, reports
put a title and a "generated on" line above the header, and some rows have an
extra comma.

- Encoding: check for a BOM, then try UTF-8, then cp1252, then latin-1 (which
  never fails).
- Delimiter: parse the first 60 records with each candidate (`, ; \t |`) and
  pick the one that gives the same field count on most rows. Quoted commas
  (`"12, MG Road"`) are handled because this uses the csv module, not a split.
- Header row: the first row with that field count. Rows above it are kept as
  `preamble` and shown in the report.
- Bad rows: pandas' default behaviour with an extra field is to shift columns
  silently, which corrupts data. Reading the header separately and passing the
  column names explicitly makes pandas report those rows instead; they are
  counted and the first five are kept as examples.
- Every cell is read as text, unchanged, so `007` keeps its zeros and `NA` stays
  visible as the string "NA" for the profiler.
- Big files: the planner doesn't need every row to understand a column, so
  profiling uses a uniform random sample of 100,000 rows (each row gets a random
  key; the smallest keys are kept across chunks). The duplicate count still covers
  the whole file by hashing every row.

## 2. Profile it (`profile.py`)

One compact entry per column: missing count and which placeholders were used
(`NA`, `-`, `?`), whitespace problems, how much parses as a number before and
after removing `₹`/`Rs.`/commas, how much parses as a date, date evidence
(how many dates only work day-first, like 25/03, and how many only month-first),
value shapes (`+91 98765 43210` becomes `+99 99999 99999`), outliers, and for
low-cardinality columns the values and groups of similar spellings.

Personal data: each column is checked by header (`customer name`, `Phone No.`,
`email`, `PAN`...) and by values (email pattern, PAN pattern, Aadhaar pattern,
phone pattern with at least 10 digits). In private mode those columns keep their
counts and shapes but lose their values. This profile is the only thing an LLM
ever sees.

## 3. Plan a recipe (`planners.py`, `ops.py`, `recipe.py`)

A recipe is a list of operations chosen from 17 fixed types, plus checks. Each
operation is a Pydantic model, so a recipe that names an unknown operation, a
wrong argument or a wrong type fails validation before anything runs.

The rule planner turns the profile into a baseline recipe:

- snake_case headers, drop columns that are entirely empty
- trim whitespace, turn every placeholder into a real missing value
- dates: day-first or month-first decided by the evidence counts; strptime
  formats built from the value shapes (`99-aaa-9999` becomes `%d-%b-%Y`)
- numbers: parse when at least 90% are numeric once symbols are removed; whole
  numbers become integers; outliers get flagged (reported, not changed)
- IDs stay text and get a uniqueness check
- phones become E.164 when a region is given
- spelling variants that look alike are merged into the most common spelling
- drop exact duplicate rows last, after cleaning has made near-duplicates exact

The LLM planner sends the rule recipe and the profile to the model, with a
catalogue of operations generated from the Pydantic models, and asks for the
full recipe back as JSON. Its job is what rules can't do: Madras → Chennai,
Dlvd → delivered, amounts that are 100 times too big, allowed-value checks.
Plain JSON in the reply (instead of provider-specific tool calling) means any
LangChain chat model works, including small local ones through Ollama.

Before a recipe is accepted, `Recipe.problems()` walks the steps and tracks the
column names as they get renamed or dropped, so a step that refers to a column
that doesn't exist at that point is caught without running anything.

## 4. The graph (`agent.py`)

```
START -> profile -> plan --(invalid, attempts left)--> plan
                      |
                    review   (interrupt() when a step needs a person)
                      |
                    apply -> validate --(checks failed, LLM, attempts left)--> plan
                                |
                              finish -> END
```

This is where LangGraph earns its place over a plain function:

- Loops. An invalid reply (no JSON, wrong schema, unknown column) goes back to
  `plan` with the error as feedback. Failed checks after applying also go back to
  `plan`, with the failing values (or only their shapes, for personal-data
  columns). After three attempts the rule recipe is used and the report says so.
  The rule planner never loops, since it would give the same answer.
- Human review. `review` calls `interrupt()` with the steps that need a person:
  merges of different words, dropping columns that have data, scaling values,
  custom regex, ambiguous date order with no evidence. The graph's state is saved
  by the checkpointer, so the run can resume later with the person's decision.
  The CLI asks in the terminal; the web UI shows a table of merges with tick
  boxes. Case-only merges (pune → Pune) don't ask. Approved steps are
  remembered, so a re-plan only asks about new steps.
- State is plain JSON (profile, recipe, checks). DataFrames stay in an
  in-memory cache keyed by thread id, so checkpoints stay small and serialisable.

## 5. Apply (`engine.py`, `runtime.py`)

Each step runs in order. The engine records, per step, how many cells changed,
how many values failed to convert, how many rows were dropped, and how long it
took. Failed values become missing in the output and go to the issues table with
their row number and original text. Dropped rows go to the rejected table with
the reason. If one step crashes, the error is recorded and the rest still run.

Before applying a saved recipe to a new file, the engine compares columns:
missing ones stop the run (or skip their steps with `--allow-missing-columns`),
new ones pass through and are listed as a warning. That is what makes it safe
to run monthly.

Two details worth knowing:

- Dates are parsed ISO-first. With `dayfirst=True`, pandas' mixed-format parser
  reads `2025-08-10` as 8 October. Trying ISO 8601 first, then the recipe's
  formats, then the mixed fallback avoids that.
- The cleaning functions live in `runtime.py`, which only imports pandas.
  `export.py` copies that file's source into the standalone script, so the script
  and the engine run the same code. A test checks their outputs are identical.

## 6. Validate (`validation.py`)

Three kinds of checks: the recipe's own expectations (unique, type, allowed
values, range, pattern, not null), conversion failure rates (over 2% of a
column failing is an error, under is a warning), and leftovers (placeholders or
padded whitespace still present). Errors can trigger a re-plan; warnings are
reported.

## 7. Outputs (`report.py`)

Cleaned table (CSV or Excel), recipe YAML, Markdown and JSON reports, issues
CSV and rejected CSV. The report lists every step with why it ran and what it
changed, every check, and every review decision, so someone who wasn't there
can see what happened to their data.

## 8. The website (`web/server.py`, `web/static/`)

A FastAPI app serves one HTML page and a JSON API. Cleaning runs in a small
thread pool so the request returns at once; the page polls `/api/jobs/{id}`.
When the graph pauses for review, the job's status becomes `needs_review` and
its `review_items` are the interrupt's payload; `POST /api/jobs/{id}/review`
resumes the same LangGraph thread with the person's decision.

When a job finishes, the server works out a before/after view: each output row
knows its source row number (the engine keeps it), and renamed columns are
mapped back to their original names, so every cell can be shown next to what
the file had.

For shared use: an optional bearer token (compared in constant time), an upload
size limit checked while streaming, and a sweep that deletes jobs older than the
retention limit on every request. The front end is plain JavaScript with no build
step, and every value from a file is inserted with `textContent`, so a cell
containing HTML can't run in the page.

## Measuring it (`benchmarks/run_benchmark.py`)

`sample_data.py` makes a clean table and a corrupted copy, so there is a right
answer for every cell. Rules alone get 93% of recoverable cells right; every
miss is a world-knowledge case (city aliases, status codes) or a unit error,
which is the part the LLM is for. Run the benchmark with `--llm` to measure a
specific model.

## Choices that were considered and rejected

- Letting the LLM write pandas code: more flexible, but you can't review it
  easily, it can do anything to the data, and the result is different every run.
- Sending rows to the LLM: better context for rare cases, but a privacy problem
  for most companies and expensive on large files.
- Native structured output (tool calling): more reliable on big hosted models,
  but behaves differently per provider and many local models lack it. JSON in
  text plus schema validation plus the retry loop works everywhere.
