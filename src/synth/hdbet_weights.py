"""Install the HD-BET v1.5 (hd-bet 2.x) weights without depending on Zenodo alone.

hd-bet downloads its weights from Zenodo on first run, and Zenodo often answers 403 to Colab/cloud IPs.
This tries, in order: a local zip ($HDBET_WEIGHTS_ZIP or --zip), this repo's GitHub release asset, then
Zenodo's API and record URLs. Every download is checked against Zenodo's published MD5 before it is installed.

  python -m synth.hdbet_weights                      # download + install (no-op if already installed)
  python -m synth.hdbet_weights --zip release_v1.5.0.zip   # install a zip you downloaded yourself

Weights: "HD-BET v1.5 parameters", Isensee et al., https://doi.org/10.5281/zenodo.14445620 (CC BY 4.0).
"""
import argparse
import hashlib
import os
import tempfile
import time
import urllib.request
from pathlib import Path

MD5 = "f97a36f89f8eb3071ff05c6f9ac66b56"
URLS = [
    "https://github.com/shreyanshxt/synthetic-brain-tumor/releases/download/hdbet-weights-v1.5.0/release_v1.5.0.zip",
    "https://zenodo.org/api/records/14445620/files/release_v1.5.0.zip/content",
    "https://zenodo.org/records/14445620/files/release_v1.5.0.zip?download=1",
]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst, tries=3):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            return True
        except Exception as e:  # 403/404/timeouts: retry, then move to the next source
            print(f"  {url}: {e}", flush=True)
            if getattr(e, "code", None) == 404:
                return False
            time.sleep(5 * (i + 1))
    return False


def ensure_weights(zip_path=None):
    """Install the weights where hd-bet looks for them; return that folder. Raises if no source works."""
    from HD_BET.checkpoint_download import install_model_from_zip_file
    from HD_BET.paths import folder_with_parameter_files

    target = Path(folder_with_parameter_files)
    if (target / "fold_all" / "checkpoint_final.pth").is_file():
        return target
    zip_path = zip_path or os.environ.get("HDBET_WEIGHTS_ZIP")
    with tempfile.TemporaryDirectory() as tmp:
        candidates = [("local", Path(zip_path))] if zip_path else []
        candidates += [(u, Path(tmp) / f"w{i}.zip") for i, u in enumerate(URLS)]
        for src, path in candidates:
            if src != "local":
                print("downloading HD-BET weights from", src, flush=True)
                if not download(src, path):
                    continue
            if not path.is_file():
                print(f"  {path}: not found", flush=True)
                continue
            got = md5(path)
            if got != MD5:
                print(f"  {src}: md5 {got} != {MD5} ({path.stat().st_size} bytes), skipping", flush=True)
                continue
            target.mkdir(parents=True, exist_ok=True)
            install_model_from_zip_file(str(path))
            if (target / "fold_all" / "checkpoint_final.pth").is_file():
                print("HD-BET weights installed in", target, flush=True)
                return target
    raise RuntimeError(
        "Could not get the HD-BET weights from any source. Download release_v1.5.0.zip in a browser from "
        "https://zenodo.org/records/14445620 and run: python -m synth.hdbet_weights --zip /path/to/release_v1.5.0.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", help="a release_v1.5.0.zip you already downloaded")
    ensure_weights(p.parse_args().zip)
