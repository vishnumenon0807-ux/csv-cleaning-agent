import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from csv_cleaning_agent.web import Settings, create_app  # noqa: E402


@pytest.fixture
def make_client(tmp_path):
    def make(**kwargs):
        settings = Settings(data_dir=tmp_path / "jobs", **kwargs)
        return TestClient(create_app(settings))
    return make


@pytest.fixture
def client(make_client):
    return make_client()


def wait(client, job_id, until=("needs_review", "done", "failed"), headers=None):
    for _ in range(300):
        job = client.get(f"/api/jobs/{job_id}", headers=headers).json()
        if job["status"] in until:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job stuck in {job['status']}")


ORDERS = ("Sales report;;;\nOrder ID;City;Amount;Status\n"
          "1;Madras;₹1,200.50;Delivered\n2;chennai;Rs. 300;delivered\n3;Pune;450;DELIVERED\n"
          "3;Pune;450;DELIVERED\n").encode("utf-8")


def test_home_page_and_static_files(client):
    page = client.get("/")
    assert page.status_code == 200 and "Clean up a messy spreadsheet" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/api/config").json()["needs_token"] is False


def test_sample_job_review_and_downloads(client):
    job = client.post("/api/jobs/sample").json()
    job = wait(client, job["id"])
    assert job["status"] == "needs_review"
    city = next(it for it in job["review_items"] if "city" in it["description"])
    typo = next(p for p in city["pairs"] if p["needs_review"])
    r = client.post(f"/api/jobs/{job['id']}/review",
                    json={"steps": {str(city["step"]): {"reject_pairs": [typo["index"]]}}})
    assert r.status_code == 202
    job = wait(client, job["id"], until=("done", "failed"))
    assert job["status"] == "done", job["error"]
    assert job["summary"]["rows_out"] == 300
    assert any("accepted except" in r["decision"] for r in job["review_log"])
    assert job["changes"]["changed_cells"] > 0
    first = job["changes"]["rows"][0]
    assert {"before", "after", "changed"} <= set(first["cells"][0])
    for kind in ("cleaned_csv", "cleaned_xlsx", "recipe", "report", "script"):
        res = client.get(job["files"][kind].replace("http://testserver", ""))
        assert res.status_code == 200 and len(res.content) > 0, kind
    assert "def clean(path)" in client.get(f"/api/jobs/{job['id']}/files/script").text


def test_upload_with_title_row_and_semicolons(client):
    r = client.post("/api/jobs", files={"file": ("orders.csv", ORDERS, "text/csv")},
                    data={"planner": "rules", "auto": "true"})
    assert r.status_code == 202
    job = wait(client, r.json()["id"])
    assert job["status"] == "done", job["error"]
    assert job["summary"]["rows_out"] == 3
    names = [c["name"] for c in job["changes"]["columns"]]
    assert names == ["order_id", "city", "amount", "status"]
    amount = [r["cells"][2] for r in job["changes"]["rows"]]
    assert amount[0] == {"before": "₹1,200.50", "after": 1200.5, "changed": True}


def test_rejects_bad_uploads(make_client):
    client = make_client(max_mb=0.001)
    r = client.post("/api/jobs", files={"file": ("notes.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 400 and ".csv" in r.json()["error"]
    r = client.post("/api/jobs", files={"file": ("empty.csv", b"", "text/csv")})
    assert r.status_code == 400 and "empty" in r.json()["error"]
    r = client.post("/api/jobs", files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 2000, "text/csv")})
    assert r.status_code == 413
    r = client.post("/api/jobs", files={"file": ("a.csv", b"a\n1\n", "text/csv")}, data={"planner": "magic"})
    assert r.status_code == 400


def test_llm_without_provider_fails_with_a_message(client):
    r = client.post("/api/jobs", files={"file": ("orders.csv", ORDERS, "text/csv")},
                    data={"planner": "llm", "model": "nosuchprovider:model", "auto": "true"})
    job = wait(client, r.json()["id"])
    assert job["status"] == "failed" and job["error"]


def test_token_protects_everything_but_the_page(make_client):
    client = make_client(token="s3cret")
    assert client.get("/").status_code == 200
    assert client.get("/api/config").json()["needs_token"] is True
    assert client.post("/api/jobs/sample").status_code == 401
    assert client.post("/api/jobs/sample", headers={"Authorization": "Bearer wrong"}).status_code == 401
    auth = {"Authorization": "Bearer s3cret"}
    job = client.post("/api/jobs/sample?auto=true", headers=auth).json()
    job = wait(client, job["id"], headers=auth)
    url = f"/api/jobs/{job['id']}/files/cleaned_csv"
    assert client.get(url).status_code == 401
    assert client.get(url + "?token=s3cret").status_code == 200    # download links in the page


def test_apply_saved_recipe(client):
    job = client.post("/api/jobs/sample?auto=true").json()
    job = wait(client, job["id"])
    recipe = client.get(f"/api/jobs/{job['id']}/files/recipe").content
    from csv_cleaning_agent.sample_data import make_clean, make_messy
    import random
    rng = random.Random(99)
    data = make_messy(make_clean(50, rng), rng).to_csv(index=False).encode("utf-8")
    r = client.post("/api/apply", files={"recipe": ("r.yaml", recipe), "file": ("next.csv", data)})
    assert r.status_code == 200, r.json()
    assert r.json()["status"] == "done" and r.json()["summary"]["rows_out"] == 50

    missing = make_messy(make_clean(10, rng), rng).drop(columns=["status"]).to_csv(index=False).encode()
    r = client.post("/api/apply", files={"recipe": ("r.yaml", recipe), "file": ("next.csv", missing)})
    assert r.status_code == 422 and "missing columns" in r.json()["error"]
    r = client.post("/api/apply", files={"recipe": ("r.yaml", recipe), "file": ("next.csv", missing)},
                    data={"allow_missing_columns": "true"})
    assert r.status_code == 200

    r = client.post("/api/apply", files={"recipe": ("r.yaml", b"ops: [{op: explode}]"), "file": ("n.csv", data)})
    assert r.status_code == 400 and "recipe" in r.json()["error"]


def test_review_only_when_waiting_and_delete(client):
    job = client.post("/api/jobs/sample?auto=true").json()
    job = wait(client, job["id"])
    assert client.post(f"/api/jobs/{job['id']}/review", json="accept").status_code == 409
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 200
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404


def test_old_jobs_are_deleted(make_client, tmp_path):
    client = make_client(ttl_hours=0)
    job = client.post("/api/jobs/sample?auto=true").json()
    # With a zero-hour limit the job is removed by the first request after it finishes.
    for _ in range(300):
        if client.get(f"/api/jobs/{job['id']}").status_code == 404:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("job was never deleted")
    assert not any((tmp_path / "jobs").iterdir())
