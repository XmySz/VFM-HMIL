#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import re
import argparse
from typing import List
import numpy as np
from PIL import Image
import pydicom
from pydicom.misc import is_dicom

try:
    from pydicom.pixel_data_handlers.util import apply_voi_lut
except Exception:
    apply_voi_lut = None


def find_dicom_files(root: str) -> List[str]:
    files = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name != 'DICOMDIR':
                path = os.path.join(dirpath, name)
                if name.lower().endswith(".dcm"):
                    files.append(path)
                    continue
                try:
                    if is_dicom(path):
                        files.append(path)
                        continue
                except OSError:
                    continue  # 某些非正常文件句柄会报错，直接跳过
                except Exception:
                    pass
                try:
                    pydicom.dcmread(path, stop_before_pixels=True, force=True)
                except Exception:
                    continue
                files.append(path)
    files.sort()
    return files


def sanitize_segment(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[\\/:*?\"<>|]+", "_", s)  # 文件名非法字符
    s = re.sub(r"\s+", "_", s)  # 空白 -> 下划线
    s = re.sub(r"_+", "_", s)  # 连续下划线收敛
    s = s.strip("._")  # 去两端符号
    return s or "unknown"


def pick_key(root: str, file_path: str, level: int) -> str:
    parent = os.path.dirname(file_path)
    rel_dir = os.path.relpath(parent, root)
    parts = [p for p in rel_dir.split(os.sep) if p not in ("", ".")]

    if level >= 0:
        if level < len(parts):
            seg = parts[level]
        else:
            seg = parts[-1] if parts else os.path.basename(root.rstrip(os.sep))
    else:
        if abs(level) <= len(parts):
            seg = parts[level]
        else:
            seg = parts[0] if parts else os.path.basename(root.rstrip(os.sep))

    return sanitize_segment(seg)


def extract_patient_prefix(ds: pydicom.dataset.Dataset) -> str:
    raw_name = getattr(ds, "PatientName", None)
    if raw_name is None:
        return "unknown"
    text = str(raw_name).strip()
    if not text:
        return "unknown"
    return sanitize_segment(text)


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    mn = np.min(arr)
    mx = np.max(arr)
    if mx > mn:
        arr = (arr - mn) / (mx - mn) * 255.0
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return arr.astype(np.uint8)


def dicom_to_frames(ds: pydicom.dataset.Dataset, all_frames: bool) -> List[np.ndarray]:
    # 读取像素
    arr = ds.pixel_array

    # 应用 VOI LUT（如有）
    if apply_voi_lut is not None:
        try:
            arr = apply_voi_lut(arr, ds)
        except Exception:
            pass

    # 灰度反转（MONOCHROME1）
    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()

    def invert_if_needed(x: np.ndarray) -> np.ndarray:
        if photometric == "MONOCHROME1" and np.issubdtype(x.dtype, np.number):
            max_v = np.max(x)
            return max_v - x
        return x

    arr = invert_if_needed(arr)

    # 拆帧
    frames: List[np.ndarray] = []
    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] in (3, 4)):
        frames = [arr]
    elif arr.ndim == 3:  # (N, H, W)
        frames = [arr[i] for i in range(arr.shape[0])] if all_frames else [arr[0]]
    elif arr.ndim == 4:  # (N, H, W, C)
        frames = [arr[i] for i in range(arr.shape[0])] if all_frames else [arr[0]]
    else:
        squeezed = np.squeeze(arr)
        if squeezed.ndim == 0:
            raise ValueError("Unexpected pixel data shape")
        frames = [squeezed if squeezed.ndim <= 3 else squeezed[0]]

    # 逐帧转 uint8，去掉 Alpha 通道
    out = []
    for f in frames:
        f = normalize_to_uint8(f)
        if f.ndim == 3 and f.shape[2] == 4:
            f = f[:, :, :3]
        out.append(f)
    return out


def save_png(array: np.ndarray, out_path: str) -> None:
    if array.ndim == 2:
        mode = "L"
    elif array.ndim == 3 and array.shape[2] == 3:
        mode = "RGB"
    else:
        array = np.squeeze(array)
        if array.ndim != 2:
            # 无法识别的格式，兜底取第一个通道
            array = array[:, :, 0]
        mode = "L"
    Image.fromarray(array, mode=mode).save(out_path)


def unique_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    i = 1
    while True:
        candidate = f"{stem}-dup{i}{ext}"
        if not os.path.exists(candidate):
            return candidate
        i += 1


def main():
    # ================= 配置区域 =================
    # 输入根目录
    ROOT_DIR = r'D:\Data\Jmszxyy\骨松四分类\Dataset\茂名市人民医院_补充\新建文件夹'

    # 输出 PNG 目录
    OUT_DIR = r'D:\Data\Jmszxyy\骨松四分类\Dataset\茂名市人民医院_补充\Original1'

    # 目录层级：使用相对根目录的第几层目录名。0=第一层, -1=最后一层
    LEVEL = 0



    # 编号作用域：'global'=全局顺序编号; 'per-key'=按类别/病人单独编号
    COUNT_SCOPE = "global"

    # 命名来源：'level'=使用目录名; 'patient'=使用DICOM中的患者姓名
    NAME_SOURCE = "level"

    # 是否保存所有帧 (True/False)
    ALL_FRAMES = True

    # 是否仅预览不保存 (True/False)
    DRY_RUN = False
    # ===========================================

    root = os.path.abspath(ROOT_DIR)
    out_dir = os.path.abspath(OUT_DIR)

    if not os.path.isdir(root):
        print(f"错误：根目录不存在 -> {root}")
        return

    if not DRY_RUN:
        os.makedirs(out_dir, exist_ok=True)

    print(f"开始查找 DICOM 文件: {root} ...")
    dicoms = find_dicom_files(root)
    if not dicoms:
        print("未找到任何 .dcm 文件。")
        return
    print(f"共找到 {len(dicoms)} 个文件。")

    global_counter = 0
    per_key_counts = {}

    for src in dicoms:
        try:
            ds = pydicom.dcmread(src, force=True)

            # 确定命名键值
            if NAME_SOURCE == "patient":
                key = extract_patient_prefix(ds)
            else:
                key = pick_key(root, src, LEVEL)

            # 提取帧
            frames = dicom_to_frames(ds, all_frames=ALL_FRAMES)
        except Exception as e:
            print(f"[跳过] 读取失败: {src}\n  原因: {e}")
            continue

        # 处理计数器
        if COUNT_SCOPE == "global":
            global_counter += 1
            index = global_counter
        else:
            per_key_counts[key] = per_key_counts.get(key, 0) + 1
            index = per_key_counts[key]

        base_name = f"{key}_{index}"

        if len(frames) == 1:
            out_path = os.path.join(out_dir, base_name + ".png")
            out_path = unique_path(out_path)

            if DRY_RUN:
                print(f"[预览] {src} -> {out_path}")
            else:
                save_png(frames[0], out_path)
                print(f"[处理] {src} -> {out_path}")
        else:
            for i, frame in enumerate(frames, start=1):
                out_path = os.path.join(out_dir, f"{base_name}_f{i}.png")
                out_path = unique_path(out_path)

                if DRY_RUN:
                    print(f"[预览] {src} (帧 {i}) -> {out_path}")
                else:
                    save_png(frame, out_path)
                    print(f"[处理] {src} (帧 {i}) -> {out_path}")


if __name__ == "__main__":
    main()