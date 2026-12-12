# CREMA-D interrupted-download recovery

The 5 October 2026 full-data run stopped after its progress output reached
4,200/12,426 files. The first failure was `ConnectionResetError`, propagated
through `urllib3.ProtocolError` as `requests.exceptions.ChunkedEncodingError`
while consuming `response.iter_content`. The final `RuntimeError` only reported
the failed subprocess. The log does not establish why the remote connection
was reset or prove rate limiting.

The downloader's HTTP adapter already retried request failures and selected
HTTP status codes. It did not retry failures raised while reading a streamed
response body after the request had returned.

## Repair

`training/crema.py` now wraps the complete streamed download and the official
size/SHA256 checks in a bounded retry loop. It makes up to five complete-file
attempts with 2, 4, 8 and 16 second delays. The existing adapter retries remain
in place for request opening and transient HTTP responses. Failed partial files
are discarded; only verified files replace the final path. Permanent HTTP
errors and certificate errors still fail visibly.

Completed files are checked and reused. This resumes at the file level: an
incomplete file is downloaded again from its beginning. It does not resume
individual byte ranges. Files can only be reused if they remain in the current
Colab runtime; resetting or deleting that runtime would lose its local data.

The full-data notebook's download cell installs the repair before invoking the
same development-only command. The complete replacement cell is also saved as
`notebooks/recovery/Repair_CREMA_Download.py`. It can be pasted over the failed download
cell if needed. Run it after the setup cells in the existing runtime. It does
not require another notebook upload. The pilot notebook's bundled downloader
has also been rebuilt with the fix.

The patch changes only the download function, its exception class and the time
import. Actor assignments, labels, feature extraction, classifiers and reserved
test exclusions are unchanged. Reapplying the cell produces identical source.

## Verification

All 19 training-pipeline tests passed locally, including five new real-HTTP
cases: interrupted response body, wrong size, wrong checksum, exhausted retry
budget, and permanent HTTP 404. The recovery cases also check stale partial-file
replacement and reuse of the completed cache without a new HTTP request.

All seven full-notebook code cells compiled. The repair was applied twice to
the original bundled downloader and was byte-identical after the first repair.
An AST comparison confirmed that all other code in that module was unchanged.

This fixes a download reliability problem. It does not itself change model
accuracy or establish that the full training run has completed.
