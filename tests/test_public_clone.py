from pathlib import Path

from fastapi.testclient import TestClient

from deepbridge.api.app import create_app


def test_backend_starts_truthfully_without_private_medical_data(tmp_path: Path) -> None:
    client = TestClient(
        create_app(project_root=tmp_path, database_path=tmp_path / "state.sqlite3")
    )

    assert client.get("/api/health").json()["case_count"] == 0
    assert client.get("/api/cases").json() == []
    assert client.get("/api/cases/case_00000000000000000000").status_code == 404


def test_incomplete_public_state_is_refused(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "case_manifest.json").write_text("[]\n", encoding="utf-8")

    try:
        create_app(project_root=tmp_path, database_path=tmp_path / "state.sqlite3")
    except RuntimeError as exc:
        assert "state_incomplete" in str(exc)
    else:
        raise AssertionError("incomplete provenance state must not be accepted")
