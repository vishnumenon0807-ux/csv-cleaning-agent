"""FastAPI website and JSON API.

Start it with:  csv-clean web            (http://127.0.0.1:8000)
For a team:     CSV_CLEAN_TOKEN=some-secret csv-clean web --host 0.0.0.0

Settings (environment variables):
    CSV_CLEAN_TOKEN          if set, every API call needs it (Authorization: Bearer <token>)
    CSV_CLEAN_MAX_MB         largest upload accepted, in MB (default 200)
    CSV_CLEAN_JOB_TTL_HOURS  uploads and results are deleted after this many hours (default 6)
    CSV_CLEAN_DATA_DIR       where jobs are stored (default: a folder in the system temp dir)
    CSV_CLEAN_WORKERS        cleaning runs at the same time (default 2)
    OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY   for the LLM planner

API, for scripts and other systems:
    POST   /api/jobs                 upload a file and start cleaning (multipart form)
    POST   /api/jobs/sample          start cleaning generated sample data
    GET    /api/jobs/{id}            status, review items, results
    POST   /api/jobs/{id}/review     send review decisions (JSON)
    GET    /api/jobs/{id}/files/{k}  download: cleaned_csv, cleaned_xlsx, recipe, report,
                                     report_json, issues, rejected, script
    DELETE /api/jobs/{id}            delete a job and its files now
    POST   /api/apply                apply a saved recipe to a file (multipart form)
"""
from __future__ import annotations

import hmac
import importlib.util
import os
import random
import secrets
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..agent import CleaningAgent
from ..engine import CleanResult, SchemaError, apply_recipe, write_table
from ..export import recipe_to_script
from ..io import load_table
from ..planners import LLMPlanner, RulePlanner
from ..recipe import Recipe
from ..report import save_outputs
from ..validation import Check, validate

STATIC = Path(__file__).with_name("static")
ALLOWED_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls"}
PREVIEW_ROWS = 60
PROVIDERS = {"openai": "langchain_openai", "anthropic": "langchain_anthropic",
             "google_genai": "langchain_google_genai", "ollama": "langchain_ollama"}


@dataclass
class Settings:
    token: str | None = None
    max_mb: float = 200
    ttl_hours: float = 6
    data_dir: Path = Path(tempfile.gettempdir()) / "csv-cleaning-agent-web"
    workers: int = 2

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            token=os.environ.get("CSV_CLEAN_TOKEN") or None,
            max_mb=float(os.environ.get("CSV_CLEAN_MAX_MB", 200)),
            ttl_hours=float(os.environ.get("CSV_CLEAN_JOB_TTL_HOURS", 6)),
            data_dir=Path(os.environ.get("CSV_CLEAN_DATA_DIR")
                          or Path(tempfile.gettempdir()) / "csv-cleaning-agent-web"),
            workers=int(os.environ.get("CSV_CLEAN_WORKERS", 2)),
        )


@dataclass
class Job:
    id: str
    dir: Path
    filename: str
    kind: str                         # "clean" or "apply"
    created: float = field(default_factory=time.time)
    status: str = "queued"            # queued, running, needs_review, done, failed
    error: str | None = None
    agent: CleaningAgent | None = None
    run: Any = None                   # agent RunStatus
    recipe: Recipe | None = None
    result: CleanResult | None = None
    checks: list[Check] = field(default_factory=list)
    source: dict = field(default_factory=dict)
    planner: str = ""
    review_log: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    changes: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


# ---------------- helpers ----------------

def _plain(v):
    if v is None or (not isinstance(v, (list, dict, str)) and pd.isna(v)):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def _records(df: pd.DataFrame, limit: int) -> dict:
    head = df.head(limit)
    return {"columns": [str(c) for c in head.columns],
            "rows": [[_plain(v) for v in row] for row in head.itertuples(index=False)],
            "total": len(df)}


def _changes(job: Job) -> dict:
    """Before/after view of the first rows: each output cell with its original value."""
    result, recipe = job.result, job.recipe
    raw = load_table(job.dir / job.filename, sheet=recipe.source.sheet, sample_rows=10 ** 12).df
    back: dict[str, str] = {}
    for op in recipe.ops:
        if op.op == "rename_columns":
            for p in op.pairs:
                back[p.to] = back.get(p.from_, p.from_)
    cols = list(result.df.columns)
    out_rows = []
    for i, src_row in enumerate(result.source_rows[:PREVIEW_ROWS]):
        cells = []
        for c in cols:
            after = _plain(result.df.iloc[i][c])
            original_col = back.get(c, c)
            before = (raw.iloc[src_row - 1][original_col]
                      if original_col in raw.columns and src_row - 1 < len(raw) else None)
            after_text = "" if after is None else str(after)
            cells.append({"before": before, "after": after,
                          "changed": (before or "") != after_text})
        out_rows.append({"row": src_row, "cells": cells})
    changed = sum(c["changed"] for r in out_rows for c in r["cells"])
    return {"columns": [{"name": c, "original": back.get(c, c)} for c in cols],
            "rows": out_rows, "changed_cells": changed}


def _finish(job: Job) -> None:
    """Write every output file for a finished job."""
    stem = Path(job.filename).stem.split("__", 1)[-1]
    paths = save_outputs(job.dir / "out", stem, job.recipe, job.result, job.checks, job.source,
                         job.planner, job.review_log, job.notes, "csv")
    files = {"cleaned_csv": paths["cleaned"], "recipe": paths["recipe"], "report": paths["report"],
             "report_json": paths["report_json"]}
    files["cleaned_xlsx"] = str(write_table(job.result.df, job.dir / "out" / f"{stem}.cleaned.xlsx"))
    script = job.dir / "out" / f"clean_{stem}.py"
    script.write_text(recipe_to_script(job.recipe, script.name), encoding="utf-8")
    files["script"] = str(script)
    for k in ("issues", "rejected"):
        if k in paths:
            files[k] = paths[k]
    job.files = files
    job.changes = _changes(job)


def _job_json(job: Job, base: str) -> dict:
    out: dict[str, Any] = {"id": job.id, "kind": job.kind, "status": job.status,
                           "filename": job.filename.split("__", 1)[-1], "error": job.error,
                           "planner": job.planner, "created": job.created}
    if job.status == "needs_review" and job.run is not None:
        out["review_items"] = job.run.review_items
    if job.status == "done" and job.result is not None:
        r = job.result
        out.update({
            "summary": {k: v for k, v in r.summary().items() if k not in ("steps",)},
            "steps": r.summary()["steps"],
            "checks": [c.to_dict() for c in job.checks],
            "notes": job.notes,
            "review_log": job.review_log,
            "recipe_yaml": job.recipe.to_yaml(),
            "changes": job.changes,
            "issues": _records(r.issues, 200),
            "rejected": _records(r.rejected, 100),
            "files": {k: f"{base}/api/jobs/{job.id}/files/{k}" for k in job.files},
        })
    return out


# ---------------- app ----------------

def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, Job] = {}
    pool = ThreadPoolExecutor(max_workers=settings.workers, thread_name_prefix="clean")

    app = FastAPI(title="CSV cleaning agent", version=__version__,
                  description="Clean messy CSV and Excel files. See /docs for the API.")
    app.state.settings, app.state.jobs, app.state.pool = settings, jobs, pool

    # ---- housekeeping ----
    def sweep() -> None:
        cutoff = time.time() - settings.ttl_hours * 3600
        for jid in [j for j, job in jobs.items() if job.created < cutoff
                    and job.status not in ("queued", "running")]:
            job = jobs.pop(jid)
            shutil.rmtree(job.dir, ignore_errors=True)

    def auth(request: Request) -> None:
        sweep()
        if not settings.token:
            return
        header = request.headers.get("authorization", "")
        given = header[7:] if header.lower().startswith("bearer ") else request.query_params.get("token", "")
        if not hmac.compare_digest(given.encode(), settings.token.encode()):
            raise HTTPException(401, "This server needs an access token. Ask whoever runs it.")

    def get_job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job. Finished jobs are deleted after "
                                     f"{settings.ttl_hours:g} hours.")
        return job

    async def save_upload(upload: UploadFile, folder: Path, allowed=ALLOWED_SUFFIXES) -> str:
        name = Path(upload.filename or "upload.csv").name
        if Path(name).suffix.lower() not in allowed:
            raise HTTPException(400, f"{name}: use one of {', '.join(sorted(allowed))}")
        limit = settings.max_mb * 1024 * 1024
        stored = f"{secrets.token_hex(4)}__{name}"
        size = 0
        with open(folder / stored, "wb") as f:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    f.close()
                    shutil.rmtree(folder, ignore_errors=True)
                    raise HTTPException(413, f"File is larger than {settings.max_mb:g} MB.")
                f.write(chunk)
        if size == 0:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(400, f"{name} is empty.")
        return stored

    def new_job(filename: str, kind: str, folder: Path) -> Job:
        job = Job(id=folder.name, dir=folder, filename=filename, kind=kind)
        jobs[job.id] = job
        return job

    def new_folder() -> Path:
        folder = settings.data_dir / secrets.token_hex(8)
        folder.mkdir(parents=True)
        return folder

    # ---- background work ----
    def after_run(job: Job) -> None:
        run = job.run
        if run.status == "needs_review":
            job.status = "needs_review"
            return
        job.recipe = run.recipe
        job.result = job.agent.result(run.thread_id)
        job.checks = run.checks
        job.review_log = run.state.get("review_log", [])
        job.notes = run.state.get("notes", [])
        job.source = job.agent._sources.get(run.thread_id, {})
        _finish(job)
        job.status = "done"

    def run_clean(job: Job, options: dict) -> None:
        with job.lock:
            job.status = "running"
            try:
                region = options.get("region") or None
                if options.get("planner") == "llm":
                    planner = LLMPlanner(options.get("model") or "openai:gpt-4.1-mini", region=region)
                else:
                    planner = RulePlanner(region=region)
                job.planner = planner.name
                job.agent = CleaningAgent(planner, private=options.get("private", True),
                                          hide_columns=set(options.get("hide") or []))
                job.run = job.agent.start(job.dir / job.filename, auto_approve=options.get("auto", False))
                after_run(job)
            except Exception as e:
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"

    def run_resume(job: Job, decision: Any) -> None:
        with job.lock:
            job.status = "running"
            try:
                job.run = job.agent.resume(job.run.thread_id, decision)
                after_run(job)
            except Exception as e:
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"

    # ---- pages ----
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # ---- API ----
    @app.get("/api/config")
    def config():
        return {"version": __version__, "needs_token": bool(settings.token), "max_mb": settings.max_mb,
                "ttl_hours": settings.ttl_hours,
                "llm_providers": [p for p, mod in PROVIDERS.items()
                                  if importlib.util.find_spec(mod) is not None]}

    @app.post("/api/jobs", dependencies=[Depends(auth)], status_code=202)
    async def create_job(request: Request, file: UploadFile = File(...), planner: str = Form("rules"),
                         model: str = Form(""), region: str = Form(""), private: bool = Form(True),
                         hide: str = Form(""), auto: bool = Form(False)):
        if planner not in ("rules", "llm"):
            raise HTTPException(400, "planner must be 'rules' or 'llm'")
        folder = new_folder()
        stored = await save_upload(file, folder)
        job = new_job(stored, "clean", folder)
        options = {"planner": planner, "model": model.strip(), "region": region.strip().upper(),
                   "private": private, "auto": auto,
                   "hide": [c.strip() for c in hide.split(",") if c.strip()]}
        pool.submit(run_clean, job, options)
        return _job_json(job, str(request.base_url).rstrip("/"))

    @app.post("/api/jobs/sample", dependencies=[Depends(auth)], status_code=202)
    def sample_job(request: Request, auto: bool = False):
        from ..sample_data import make_clean, make_messy
        folder = new_folder()
        rng = random.Random(7)
        stored = "sample__orders_messy.csv"
        make_messy(make_clean(300, rng), rng).to_csv(folder / stored, index=False)
        job = new_job(stored, "clean", folder)
        pool.submit(run_clean, job, {"planner": "rules", "region": "IN", "private": True, "auto": auto})
        return _job_json(job, str(request.base_url).rstrip("/"))

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    def job_status(job_id: str, request: Request):
        return _job_json(get_job(job_id), str(request.base_url).rstrip("/"))

    @app.post("/api/jobs/{job_id}/review", dependencies=[Depends(auth)], status_code=202)
    async def review(job_id: str, request: Request):
        job = get_job(job_id)
        if job.status != "needs_review":
            raise HTTPException(409, f"This job is {job.status}, not waiting for review.")
        decision = await request.json()
        if not (decision in ("accept", "reject") or isinstance(decision, dict)):
            raise HTTPException(400, 'Send "accept", "reject" or {"steps": {...}}.')
        job.status = "queued"
        pool.submit(run_resume, job, decision)
        return _job_json(job, str(request.base_url).rstrip("/"))

    @app.get("/api/jobs/{job_id}/files/{kind}", dependencies=[Depends(auth)])
    def download(job_id: str, kind: str):
        job = get_job(job_id)
        if kind not in job.files:
            raise HTTPException(404, f"No {kind} file for this job.")
        path = Path(job.files[kind])
        return FileResponse(path, filename=path.name)

    @app.delete("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    def delete(job_id: str):
        job = get_job(job_id)
        jobs.pop(job_id, None)
        shutil.rmtree(job.dir, ignore_errors=True)
        return {"deleted": job_id}

    @app.post("/api/apply", dependencies=[Depends(auth)])
    async def apply(request: Request, recipe: UploadFile = File(...), file: UploadFile = File(...),
                    allow_missing_columns: bool = Form(False)):
        folder = new_folder()
        rname = await save_upload(recipe, folder, {".yaml", ".yml"})
        stored = await save_upload(file, folder)
        job = new_job(stored, "apply", folder)
        job.planner = "saved recipe"
        try:
            job.recipe = Recipe.load(folder / rname)
        except Exception as e:
            jobs.pop(job.id, None)
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(400, f"That recipe could not be read: {e}")
        try:
            loaded = load_table(folder / stored, sheet=job.recipe.source.sheet, sample_rows=10 ** 12)
            job.result = apply_recipe(job.recipe, loaded.df, allow_missing_columns=allow_missing_columns)
        except SchemaError as e:
            jobs.pop(job.id, None)
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(422, str(e))
        job.source = loaded.info.to_dict()
        job.checks = validate(job.recipe, job.result, {"column_profiles": {}})
        _finish(job)
        job.status = "done"
        return _job_json(job, str(request.base_url).rstrip("/"))

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    return app


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn
    uvicorn.run(create_app(), host=host, port=port)
