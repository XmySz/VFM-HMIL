#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
convert_to_png_parallel.py
Convert images of specified formats in a directory to PNG using parallel processing.
On success, the original files are deleted (i.e., overwrite behavior).

Usage:
  python convert_to_png_parallel.py /path/to/dir
  python convert_to_png_parallel.py /path/to/dir --ext jpg,jpeg,tif --recursive
  python convert_to_png_parallel.py /path/to/dir --workers 8
  python convert_to_png_parallel.py /path/to/dir --keep    # keep originals
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, Set, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

# --- worker imports must be at top-level for Windows spawn ---
from PIL import Image, UnidentifiedImageError


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert images in a directory to PNG (parallel) and overwrite originals."
    )
    p.add_argument("directory", type=str, help="Target directory path.")
    p.add_argument(
        "--ext",
        type=str,
        default="jpg,jpeg,tif,tiff,bmp,webp",
        help="Comma-separated list of extensions to convert (case-insensitive). Default: %(default)s",
    )
    p.add_argument(
        "--recursive",
        action="store_true",
        help="Recurse into subdirectories."
    )
    p.add_argument(
        "--keep",
        action="store_true",
        help="Keep original files (do NOT delete after converting)."
    )
    p.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel workers (default: CPU count)."
    )
    return p.parse_args()


def build_ext_set(spec: str) -> Set[str]:
    exts = set()
    for token in (t.strip().lower() for t in spec.split(",") if t.strip()):
        if not token.startswith("."):
            token = "." + token
        exts.add(token)
    exts.discard(".png")  # never treat .png as input
    return exts


def iter_files(root: Path, exts: Set[str], recursive: bool) -> Iterable[Path]:
    if recursive:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                yield p
    else:
        for p in root.iterdir():
            if p.is_file() and p.suffix.lower() in exts:
                yield p


def convert_one(src_str: str, keep_original: bool = False) -> Tuple[str, bool, str]:
    """
    Worker: Convert one image to PNG.
    Returns (src_path, success, message).
    """
    src = Path(src_str)
    dst = src.with_suffix(".png")
    try:
        with Image.open(src) as im:
            n_frames = getattr(im, "n_frames", 1)
            # ensure first frame for multi-page images (e.g., TIFF)
            try:
                if hasattr(im, "seek"):
                    im.seek(0)
            except Exception:
                pass

            # Convert uncommon modes to RGB for PNG compatibility
            if im.mode in ("RGBA", "LA", "RGB", "L", "P"):
                out = im
            else:
                out = im.convert("RGB")

            out.save(dst, format="PNG", optimize=True)

    except UnidentifiedImageError:
        return (str(src), False, "Unsupported/not an image")
    except Exception as e:
        return (str(src), False, f"{type(e).__name__}: {e}")

    if not keep_original:
        try:
            src.unlink()
        except Exception as e:
            # PNG written; treat as success but report deletion issue
            return (str(src), True, f"Converted, but failed to delete source: {e}")

    msg = "OK"
    if dst.exists():
        # minor hint for multi-frame inputs
        try:
            with Image.open(src) as im2:
                if getattr(im2, "n_frames", 1) > 1:
                    msg = "OK (first frame only from multi-page image)"
        except Exception:
            pass
    return (str(src), True, msg)


def main():
    args = parse_args()
    root = Path(args.directory).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        print(f"[FATAL] Directory not found: {root}")
        sys.exit(1)

    exts = build_ext_set(args.ext)
    if not exts:
        print("[FATAL] No valid extensions to convert.")
        sys.exit(1)

    files = list(iter_files(root, exts, args.recursive))
    if not files:
        print("[INFO] No matching files found.")
        return

    workers = args.workers or os.cpu_count() or 1
    print(f"[INFO] Found {len(files)} file(s). Extensions: {sorted(exts)}")
    print(f"[INFO] Using {workers} worker(s). keep_original={args.keep}")

    ok = 0
    errors = []

    # Use ProcessPool for CPU-bound PIL encode/decode
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(convert_one, str(p), args.keep) for p in files]
        for i, f in enumerate(as_completed(futures), 1):
            src, success, msg = f.result()
            rel = str(Path(src).resolve().relative_to(root))
            if success:
                ok += 1
                print(f"[{i}/{len(files)}] {rel} -> PNG  [{msg}]")
            else:
                errors.append((rel, msg))
                print(f"[{i}/{len(files)}] {rel} -> FAILED [{msg}]")

    print(f"[DONE] Converted {ok}/{len(files)} file(s) to PNG.")
    if not args.keep:
        print("[INFO] Originals deleted after successful conversion.")
    if errors:
        print("[ERROR] Failed items:")
        for rel, msg in errors:
            print(f"  - {rel}: {msg}")


if __name__ == "__main__":
    main()
