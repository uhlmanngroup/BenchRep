"""Cache the remote files a dataset needs before its first sample is read.

For individually downloadable images, fetch the metadata first, select the
samples, then request only their files. For a dataset distributed as a ZIP,
cache the archive as one file. The dataset handles extraction and indexing.

Keep the mapping from samples to paths in the dataset. Several samples can
share one file, and one sample can require several files.
"""

from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from rich.progress import (
    BarColumn,
    DownloadColumn,
    FileSizeColumn,
    Progress,
    TaskProgressColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)


@dataclass(frozen=True, slots=True)
class DatasetFile:
    """Describe one file to cache. Creating this object performs no I/O.

    Parameters
    ----------
    url : str
        Direct HTTP or HTTPS download URL.
    path : Path
        Destination including the filename. Build this under the dataset's
        cache root and preserve any directories needed to distinguish files
        with the same name, such as images from different plates.
    sha256 : str, optional
        Expected lowercase hexadecimal SHA-256 digest. Without a digest,
        any nonempty cached file at this path is reused, even if the URL changes.
    """

    url: str
    path: Path
    sha256: str | None = None


def _valid(path: Path, sha256: str | None) -> bool:
    """Without a checksum we can only check that the file is nonempty."""
    if not path.stat().st_size:
        return False
    if sha256 is None:
        return True
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == sha256


def _download(file: DatasetFile, *, show_progress: bool) -> None:
    """Stage on the same filesystem so a failed transfer preserves the cache."""
    if not file.url.startswith(("https://", "http://")):
        raise ValueError(f"Expected an HTTP(S) URL, got {file.url!r}.")

    file.path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=file.path.parent) as tmp:
        partial = Path(tmp) / file.path.name
        with urlopen(file.url, timeout=60) as response, partial.open("wb") as output:
            if response.status != 200:
                raise OSError(f"Unexpected HTTP status {response.status} for {file.url}")
            length = response.headers.get("Content-Length")
            expected = int(length) if length is not None else None
            if show_progress:
                # Without a total we can still report bytes received and transfer speed.
                columns = (
                    (BarColumn(), TaskProgressColumn(), DownloadColumn(), TimeRemainingColumn())
                    if expected is not None
                    else (FileSizeColumn(),)
                )
                with Progress("{task.description}", *columns, TransferSpeedColumn()) as progress:
                    task = progress.add_task(f"Downloading {file.path.name}", total=expected)
                    while chunk := response.read(256 * 1024):
                        output.write(chunk)
                        progress.advance(task, len(chunk))
            else:
                copyfileobj(response, output)

        if expected is not None and partial.stat().st_size != expected:
            raise OSError(f"Downloaded size does not match Content-Length for {file.url}")
        if not _valid(partial, file.sha256):
            raise OSError(f"Empty file or SHA-256 mismatch for {file.url}")
        partial.replace(file.path)


def ensure_dataset_file(file: DatasetFile, *, download: bool, show_progress: bool = True) -> Path:
    """Return a usable local file, fetching it only when necessary.

    Parameters
    ----------
    file : DatasetFile
        Source, destination and optional checksum for one file.
    download : bool
        Pass the dataset's download flag through here. False restricts the
        lookup to the cache. True allows missing or invalid files to be fetched.
    show_progress : bool, default True
        Show bytes received and transfer speed during downloads. When the server
        reports a file size, also show percentage and estimated time remaining.
        Cache hits are silent.

    Returns
    -------
    Path
        The original destination, ready to open.

    Raises
    ------
    FileNotFoundError
        The file is absent and downloading is disabled.
    ValueError
        A download is needed and the URL does not use HTTP or HTTPS.
    OSError
        A cached file is invalid and downloading is disabled, or a transfer,
        integrity check or filesystem operation fails.

    Notes
    -----
    Transient connection failures and selected HTTP errors are retried up
    to three times. A download replaces the destination only after passing
    the size and optional checksum checks.
    """
    if file.path.is_file():
        if _valid(file.path, file.sha256):
            return file.path
        if not download:
            raise OSError(f"Invalid cached dataset file: {file.path}")
    elif not download:
        raise FileNotFoundError(f"Missing dataset file: {file.path}. Set download=True.")

    # Retry after 1, 2 and 4 seconds. Permanent errors fail immediately.
    for attempt in range(4):
        try:
            _download(file, show_progress=show_progress)
            break
        except OSError as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            retryable = isinstance(reason, (ConnectionError, TimeoutError)) or (
                isinstance(exc, HTTPError) and exc.code in {408, 429, 500, 502, 503, 504}
            )
            if not retryable or attempt == 3:
                exc.add_note(f"While preparing dataset file {file.path}")
                raise
            sleep(2**attempt)
    return file.path


def ensure_dataset_files(
    files: Sequence[DatasetFile],
    *,
    download: bool,
    max_workers: int = 8,
    show_progress: bool = True,
) -> None:
    """Ensure a batch of files is cached before returning to the dataset.

    Parameters
    ----------
    files : Sequence[DatasetFile]
        One entry per destination. If several crops share a source image,
        request that image once and reuse its path for each crop.
    download : bool
        Allow missing or invalid files to be fetched, as in
        ``ensure_dataset_file``.
    max_workers : int, default 8
        Maximum number of files being checked or downloaded concurrently.
        This is independent of the data loader's worker count.
    show_progress : bool, default True
        Display progress by file, including cache hits.

    Raises
    ------
    ValueError
        Two entries have the same destination or the worker count is invalid.

    Notes
    -----
    The function returns ``None``. Read each file from its declared ``path``
    because completion order can differ from sample order. Errors from
    ``ensure_dataset_file`` propagate to the caller, and successfully cached
    files remain available for the next run.
    """
    if len({file.path for file in files}) != len(files):
        raise ValueError("Dataset files must have distinct destination paths.")

    # Keep at most max_workers requests in flight, even for large screens.
    remaining = iter(files)
    with (
        ThreadPoolExecutor(max_workers=max_workers) as executor,
        Progress(disable=not show_progress) as progress,
    ):
        task = progress.add_task("Preparing dataset files", total=len(files))
        pending = set()
        while True:
            for file in islice(remaining, max_workers - len(pending)):
                # The batch already has one progress bar for all workers.
                pending.add(
                    executor.submit(
                        ensure_dataset_file, file, download=download, show_progress=False
                    )
                )
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            progress.advance(task, len(done))
