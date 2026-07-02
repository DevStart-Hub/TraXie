import hashlib
import logging
import os
import shutil
import tempfile

import requests

log = logging.getLogger(__name__)

# (filename, url, md5). Same payloads the vendored Cutie downloader uses so
# checksums are interchangeable, but this file writes into TraXie/weights/
# (which is where app.py's cfg.weights actually points).
_WEIGHTS = [
    ('cutie-base-mega.pth',
     'https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-base-mega.pth',
     'a6071de6136982e396851903ab4c083a'),
    ('coco_lvis_h18_itermask.pth',
     'https://github.com/hkchengrex/Cutie/releases/download/v1.0/coco_lvis_h18_itermask.pth',
     '6fb97de7ea32f4856f2e63d146a09f31'),
]


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ensure_weights(target_dir,
                   progress_callback=None) -> str:
    """Download the CUTIE + RITM weight files into ``target_dir`` if missing.

    A per-file streaming download runs the ``progress_callback(done, total,
    filename)`` hook on each 8 KiB chunk so the GUI's progress bar reflects the
    download. Files that already exist and match the recorded md5 are skipped
    silently. The download is written to a temp file and renamed on success, so
    an interrupted run never leaves a half-written file that would fail
    checksum the next time.

    Returns the target directory.
    """
    os.makedirs(target_dir, exist_ok=True)

    for filename, url, expected_md5 in _WEIGHTS:
        dst = os.path.join(target_dir, filename)
        if os.path.exists(dst) and _md5(dst) == expected_md5:
            continue

        log.info('Downloading %s from %s', filename, url)
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
        total_size = int(r.headers.get('content-length', 0))

        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=filename + '.', suffix='.part', dir=target_dir)
        os.close(tmp_fd)
        try:
            done = 0
            with open(tmp_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8 * 1024):
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if progress_callback is not None:
                            try:
                                progress_callback(done, total_size, filename)
                            except Exception:
                                # never let UI hooks abort an in-flight download
                                log.exception('progress callback raised')

            actual = _md5(tmp_path)
            if actual != expected_md5:
                raise RuntimeError(
                    f'{filename} md5 mismatch after download '
                    f'(expected {expected_md5}, got {actual}); file discarded.'
                )
            shutil.move(tmp_path, dst)
        except BaseException:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

        if progress_callback is not None:
            try:
                progress_callback(total_size, total_size, filename)
            except Exception:
                log.exception('progress callback raised')

    return target_dir
