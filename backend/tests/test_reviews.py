"""ST-08a: human review of REVIEW inspections (store + API)."""
import dataclasses
import sqlite3

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.settings import load_settings
from app.db.store import InspectionStore
from app.main import create_app
from app.schemas.inspection import BBox, Detection, Status
from test_store import make


def box(cls, conf, x1):
    return Detection(class_name=cls, confidence=conf, bbox=BBox(x1=x1, y1=20, x2=x1 + 40, y2=60))


GOOD = [box("screw_long", 0.9, 10), box("screw_short", 0.9, 60), box("nut", 0.9, 110), box("nut", 0.9, 160),
        box("washer", 0.9, 210), box("washer", 0.9, 260)]
NO_WASHERS = [d for d in GOOD if d.class_name != "washer"]
UNSURE = NO_WASHERS + [box("washer", 0.45, 210), box("washer", 0.45, 260)]  # both washers below accept: REVIEW


class Fake:
    name = "fake:test"
    class_names = []

    def __init__(self):
        self.dets = GOOD

    def detect(self, bgr):
        return list(self.dets)


def png():
    return cv2.imencode(".png", np.full((300, 400, 3), 110, dtype=np.uint8))[1].tobytes()


@pytest.fixture
def env(tmp_path):
    settings = dataclasses.replace(load_settings(), data_dir=tmp_path / "images", db_path=tmp_path / "h.db")
    fake = Fake()

    def client():
        return TestClient(create_app(settings, lambda e: fake), raise_server_exceptions=False)
    return client, fake, settings


def inspect(c, fake, dets):
    fake.dets = dets
    r = c.post("/inspect", data={"product": "screw_bag"}, files={"file": ("a.png", png(), "image/png")})
    assert r.status_code == 200
    return r.json()


def a_review_inspection(c, fake):
    done = inspect(c, fake, UNSURE)
    assert done["result"]["status"] == "REVIEW", done["result"]["findings"]  # the fixture must really give REVIEW
    return done["inspection_id"]


BODY = {"decision": "confirm_fail", "reviewer": "Asha", "note": "washer missing"}


# ---- store -----------------------------------------------------------------------
def test_store_keeps_every_review_newest_first_and_never_touches_the_status(tmp_path):
    store = InspectionStore(tmp_path / "t.db")
    store.add(make(1, status=Status.REVIEW, codes=["UNCERTAIN_PART"]))
    iid = f"{1:032x}"
    first = store.add_review(iid, "unsure", "Asha", "")
    second = store.add_review(iid, "confirm_pass", "Ben", "looks fine")
    got = store.reviews_for(iid)
    assert [r.review_id for r in got] == [second.review_id, first.review_id]
    assert store.get(iid).result.status == Status.REVIEW            # the system's verdict is unchanged
    assert store.search().items[0].latest_review == "confirm_pass"  # the newest opinion is the one shown


def test_store_reviewed_filter(tmp_path):
    store = InspectionStore(tmp_path / "t.db")
    store.add(make(1, status=Status.REVIEW))
    store.add(make(2, status=Status.REVIEW))
    store.add_review(f"{1:032x}", "unsure", "Asha")
    assert [r.inspection_id for r in store.search(reviewed=True).items] == [f"{1:032x}"]
    assert [r.inspection_id for r in store.search(reviewed=False).items] == [f"{2:032x}"]
    assert store.search().total == 2


def test_store_rejects_a_review_for_a_missing_inspection(tmp_path):
    store = InspectionStore(tmp_path / "t.db")
    with pytest.raises(sqlite3.IntegrityError):
        store.add_review("f" * 32, "unsure", "Asha")


def test_deleting_an_inspection_deletes_its_reviews(tmp_path):
    store = InspectionStore(tmp_path / "t.db")
    store.add(make(1, status=Status.REVIEW))
    store.add_review(f"{1:032x}", "unsure", "Asha")
    store.delete(f"{1:032x}")
    assert store.reviews_for(f"{1:032x}") == []


# ---- API -------------------------------------------------------------------------
def test_review_is_stored_listed_and_survives_a_restart(env):
    client, fake, _ = env
    c = client()
    iid = a_review_inspection(c, fake)
    r = c.post(f"/inspections/{iid}/review", json=BODY)
    assert r.status_code == 201
    out = r.json()
    assert out["decision"] == "confirm_fail" and out["reviewer"] == "Asha" and out["inspection_id"] == iid
    again = client()  # restart
    listed = again.get(f"/inspections/{iid}/reviews").json()
    assert [x["review_id"] for x in listed] == [out["review_id"]]
    assert again.get("/inspections").json()["items"][0]["latest_review"] == "confirm_fail"
    assert again.get(f"/inspections/{iid}").json()["result"]["status"] == "REVIEW"  # verdict untouched


def test_only_review_inspections_can_be_reviewed(env):
    client, fake, _ = env
    c = client()
    passed = inspect(c, fake, GOOD)["inspection_id"]
    failed = inspect(c, fake, NO_WASHERS)["inspection_id"]
    for iid, status in ((passed, "PASS"), (failed, "FAIL")):
        r = c.post(f"/inspections/{iid}/review", json=BODY)
        assert r.status_code == 409 and r.json()["error"]["code"] == "not_reviewable" \
            and status in r.json()["error"]["message"]
        assert c.get(f"/inspections/{iid}/reviews").json() == []


@pytest.mark.parametrize("body", [
    {**BODY, "decision": "maybe"}, {**BODY, "reviewer": ""}, {**BODY, "reviewer": "   "},
    {**BODY, "reviewer": "x" * 81}, {**BODY, "note": "n" * 501}, {"decision": "unsure"}, {"reviewer": "A"}])
def test_invalid_review_bodies_are_422_and_store_nothing(env, body):
    client, fake, _ = env
    c = client()
    iid = a_review_inspection(c, fake)
    r = c.post(f"/inspections/{iid}/review", json=body)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    assert c.get(f"/inspections/{iid}/reviews").json() == []


def test_reviewer_and_note_are_trimmed_and_note_is_optional(env):
    client, fake, _ = env
    c = client()
    iid = a_review_inspection(c, fake)
    r = c.post(f"/inspections/{iid}/review", json={"decision": "unsure", "reviewer": "  Asha  "})
    assert r.status_code == 201 and r.json()["reviewer"] == "Asha" and r.json()["note"] == ""


@pytest.mark.parametrize("iid", ["nope", "../etc", "0" * 32])
def test_unknown_or_hostile_ids_are_404(env, iid):
    client, _, _ = env
    c = client()
    assert c.post(f"/inspections/{iid}/review", json=BODY).status_code == 404
    assert c.get(f"/inspections/{iid}/reviews").status_code == 404


def test_reviewed_filter_over_http_and_newest_review_wins(env):
    client, fake, _ = env
    c = client()
    reviewed = a_review_inspection(c, fake)
    waiting = a_review_inspection(c, fake)
    c.post(f"/inspections/{reviewed}/review", json={**BODY, "decision": "unsure"})
    c.post(f"/inspections/{reviewed}/review", json={**BODY, "decision": "confirm_pass"})
    done = c.get("/inspections", params={"reviewed": "true"}).json()
    assert [i["inspection_id"] for i in done["items"]] == [reviewed] \
        and done["items"][0]["latest_review"] == "confirm_pass"
    todo = c.get("/inspections", params={"reviewed": "false", "status": "REVIEW"}).json()
    assert [i["inspection_id"] for i in todo["items"]] == [waiting] and todo["items"][0]["latest_review"] is None
    assert c.get("/inspections", params={"reviewed": "perhaps"}).status_code == 422


def test_deleting_an_inspection_removes_its_reviews_over_http(env):
    client, fake, _ = env
    c = client()
    iid = a_review_inspection(c, fake)
    c.post(f"/inspections/{iid}/review", json=BODY)
    assert c.delete(f"/inspections/{iid}").status_code == 204
    assert c.get(f"/inspections/{iid}/reviews").status_code == 404