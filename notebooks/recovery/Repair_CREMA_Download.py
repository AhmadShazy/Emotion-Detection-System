# Repair interrupted downloads, then resume development media in this runtime.
# This changes only the downloader; actor splits, labels and models stay fixed.
import ast, hashlib, json, pathlib, sys

downloader_path = pathlib.Path('/content/emotion_accuracy/training/crema.py')
original_source = downloader_path.read_text(encoding='utf-8')
replacement = r'''
class DownloadIntegrityError(ValueError):
    """A completed response did not match the official file metadata."""


def download(url, path, expected_sha=None, expected_size=None, *, attempts=5):
    """Reuse verified files and retry interrupted bodies before atomic promotion."""
    if attempts < 1:
        raise ValueError("Download attempts must be positive")
    path = Path(path)
    if path.exists() and (expected_size is None or path.stat().st_size == expected_size):
        if expected_sha is None or digest(path) == expected_sha:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    temporary = path.with_suffix(path.suffix + ".part")
    # Adapter retries cover opening the request/status codes, but not failures
    # raised later while iter_content consumes a streamed response body.
    retryable = (requests.exceptions.ChunkedEncodingError,
                 requests.exceptions.ContentDecodingError,
                 requests.exceptions.ConnectionError,
                 requests.exceptions.Timeout, DownloadIntegrityError)
    with session:
        for attempt in range(1, attempts + 1):
            try:
                with session.get(url, stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    # Restart only this incomplete file; never append partial bytes.
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
                if expected_size is not None and temporary.stat().st_size != expected_size:
                    raise DownloadIntegrityError(f"Incomplete media download: {path.name}")
                if expected_sha is not None and digest(temporary) != expected_sha:
                    raise DownloadIntegrityError(f"Media checksum mismatch: {path.name}")
            except retryable as error:
                temporary.unlink(missing_ok=True)
                # Certificate errors require investigation, not repeated requests.
                if isinstance(error, requests.exceptions.SSLError):
                    raise
                if attempt == attempts:
                    raise RuntimeError(
                        f"Download failed for {path.name} after {attempts} attempts. "
                        "Rerun this stage to reuse verified files."
                    ) from error
                delay = min(2 ** attempt, 30)
                print(f"Retry {path.name}: {type(error).__name__}; "
                      f"attempt {attempt + 1}/{attempts} in {delay}s", flush=True)
                time.sleep(delay)
            else:
                temporary.replace(path)
                return
'''.strip()

# Replace the old function (or the same repair on a rerun) without changing other code.
tree = ast.parse(original_source)
nodes = [node for node in tree.body
         if isinstance(node, (ast.FunctionDef, ast.ClassDef))
         and node.name in {'download', 'DownloadIntegrityError'}]
assert any(isinstance(node, ast.FunctionDef) and node.name == 'download' for node in nodes)
lines = original_source.splitlines(keepends=True)
start, end = min(node.lineno for node in nodes) - 1, max(node.end_lineno for node in nodes)
updated_source = ''.join(lines[:start]) + replacement + '\n' + ''.join(lines[end:])
if 'import time\n' not in updated_source:
    assert 'import re\n' in updated_source
    updated_source = updated_source.replace('import re\n', 'import re\nimport time\n', 1)
compile(updated_source, str(downloader_path), 'exec')
temporary_source = downloader_path.with_suffix('.py.tmp')
temporary_source.write_text(updated_source, encoding='utf-8')
temporary_source.replace(downloader_path)
print('Downloader repaired: up to 5 complete-file attempts; verified files are reused.', flush=True)
print('Downloader SHA256:', hashlib.sha256(updated_source.encode()).hexdigest(), flush=True)

manifest_path = pathlib.Path(DATA, 'manifest.json')
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
    media = [row[kind] for row in manifest['rows'] if row['split'] != 'test'
             for kind in ['audio', 'video']]
    present = sum(pathlib.Path(DATA, item['path']).is_file()
                  and pathlib.Path(DATA, item['path']).stat().st_size == item['bytes']
                  for item in media)
    print(f'Existing complete-size media: {present}/{len(media)}; checksums rechecked below.', flush=True)

run_checked([sys.executable, '-u', '-m', 'training.crema', '--root', DATA,
             '--per-actor', str(PER_ACTOR), '--download-media'])
pathlib.Path(DATA, 'environment.json').write_text(json.dumps(versions, indent=2))
print('Development media verified. Download stage completed.', flush=True)
