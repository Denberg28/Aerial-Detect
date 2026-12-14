"""Build a portable Windows x64 test-candidate zip via PyInstaller.

Run on Windows 10/11 (x64) with `pip install -e ".[windows]"`:
    python scripts/build_windows.py
Produces:
    dist/AerialDetect-v0.1.0-rc.1-win64.zip
    dist/AerialDetect-v0.1.0-rc.1-win64.zip.sha256
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aerial_detect import __version__  # noqa: E402


def main() -> int:
    static_src = ROOT / "src" / "aerial_detect" / "web" / "static"
    entry = ROOT / "src" / "aerial_detect" / "__main__.py"
    dist_dir = ROOT / "dist"
    sep = ";" if sys.platform.startswith("win") else ":"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "AerialDetect",
        "--add-data",
        f"{static_src}{sep}aerial_detect/web/static",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.protocols.websockets.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        str(entry),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)

    bundle_dir = dist_dir / "AerialDetect"
    shutil.copy2(ROOT / "config.example.json", bundle_dir / "config.example.json")
    shutil.copy2(ROOT / "README.md", bundle_dir / "README.md")
    shutil.copy2(ROOT / "CHANGELOG.md", bundle_dir / "CHANGELOG.md")
    shutil.copy2(ROOT / "LICENSE", bundle_dir / "LICENSE")

    tag = f"AerialDetect-v{__version__}-win64"
    zip_path = dist_dir / f"{tag}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=f"{tag}/{file_path.relative_to(bundle_dir)}")

    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sha_path = dist_dir / f"{tag}.zip.sha256"
    sha_path.write_text(f"{sha}  {zip_path.name}\n", encoding="utf-8")
    print(f"Built {zip_path} (SHA-256: {sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
