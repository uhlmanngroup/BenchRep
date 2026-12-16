from hashlib import sha256
from io import BytesIO
from urllib.error import URLError

import pytest

from benchrep.architecture.data import downloads


@pytest.mark.parametrize("known_size", [True, False])
def test_single_file_progress_counts_bytes(tmp_path, monkeypatch, known_size):
    data = b"x" * (1024 * 1024 + 7)  # Include a partial final chunk.
    response = BytesIO(data)
    response.status = 200
    response.headers = {"Content-Length": str(len(data))} if known_size else {}
    monkeypatch.setattr(downloads, "urlopen", lambda url, timeout: response)
    file = downloads.DatasetFile("https://example.org/data", tmp_path / "data")

    # Inspect Rich's counters independently of terminal formatting.
    progress = downloads.Progress(disable=True)
    monkeypatch.setattr(downloads, "Progress", lambda *columns: progress)
    downloads.ensure_dataset_file(file, download=True)
    assert file.path.read_bytes() == data
    (task,) = progress.tasks
    assert task.total == (len(data) if known_size else None)
    assert task.completed == len(data)

    downloads.ensure_dataset_file(file, download=True)
    assert len(progress.tasks) == 1  # A cache hit starts no new transfer.


def test_quiet_download_and_batch_suppress_individual_bars(tmp_path, monkeypatch, capsys):
    def open_url(url, timeout):
        response = BytesIO(b"data")
        response.status = 200
        response.headers = {"Content-Length": "4"}
        return response

    monkeypatch.setattr(downloads, "urlopen", open_url)
    files = [downloads.DatasetFile(f"https://example.org/{i}", tmp_path / str(i)) for i in range(3)]
    downloads.ensure_dataset_file(files[0], download=True, show_progress=False)
    assert not capsys.readouterr().out

    downloads.ensure_dataset_files(files[1:], download=True)
    output = capsys.readouterr().out
    assert "Preparing dataset files" in output
    assert "Downloading" not in output


def test_transient_failure_retries_then_reuses_cache(tmp_path, monkeypatch):
    response = BytesIO(b"data")
    response.status = 200
    response.headers = {"Content-Length": "4"}
    attempts = iter([URLError(ConnectionResetError()), response])
    delays = []

    def open_url(url, timeout):
        result = next(attempts)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(downloads, "urlopen", open_url)
    monkeypatch.setattr(downloads, "sleep", delays.append)
    file = downloads.DatasetFile("https://example.org/data", tmp_path / "data")
    downloads.ensure_dataset_files([file], download=True, show_progress=False)
    assert delays == [1]
    assert downloads.ensure_dataset_file(file, download=False).read_bytes() == b"data"


def test_failed_replacement_preserves_cache(tmp_path, monkeypatch):
    file = downloads.DatasetFile(
        "https://example.org/data", tmp_path / "data", sha256(b"expected").hexdigest()
    )
    file.path.write_bytes(b"old")
    response = BytesIO(b"wrong")
    response.status = 200
    response.headers = {}
    monkeypatch.setattr(downloads, "urlopen", lambda url, timeout: response)

    with pytest.raises(OSError, match="SHA-256 mismatch"):
        downloads.ensure_dataset_file(file, download=True)
    assert file.path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [file.path]
