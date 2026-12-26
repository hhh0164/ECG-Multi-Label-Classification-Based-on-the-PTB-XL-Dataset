"""波形读取与训练集归一化（成员 A）。

* 使用 ``records100``（100 Hz，10 s，12 导联），单条输入形状 ``[12, 1000]``。
* 导联顺序固定为 ``LEAD_ORDER``，读取时逐条校验，防止数据错位。
* 归一化采用逐导联 z-score，统计量只能由 **训练集** 拟合，
  结果写入 ``normalization.json``，验证/测试集复用同一份参数。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

LEAD_ORDER: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
SAMPLING_RATE = 100
SIGNAL_LENGTH = 1000
N_LEADS = 12


def read_signal(data_root: str | Path, record_path: str) -> np.ndarray:
    """读取一条 records100 波形，返回 ``float32 [12, 1000]``。"""
    path = Path(data_root) / record_path
    signal, fields = wfdb.rdsamp(str(path))

    lead_names = tuple(str(name).upper() for name in fields["sig_name"])
    if lead_names != LEAD_ORDER:
        raise ValueError(f"{record_path}: 导联顺序与约定不符: {lead_names}")
    if float(fields["fs"]) != SAMPLING_RATE:
        raise ValueError(f"{record_path}: 采样率为 {fields['fs']}，期望 {SAMPLING_RATE}")

    waveform = np.asarray(signal, dtype=np.float32)
    if waveform.shape != (SIGNAL_LENGTH, N_LEADS):
        raise ValueError(f"{record_path}: 波形形状为 {waveform.shape}，期望 {(SIGNAL_LENGTH, N_LEADS)}")
    if not np.isfinite(waveform).all():
        raise ValueError(f"{record_path}: 波形含 NaN/Inf")

    # wfdb 返回 [时间, 导联]，统一转置为 [导联, 时间]
    return np.ascontiguousarray(waveform.T)


def read_signal_task(arguments: tuple[str, str]) -> np.ndarray:
    """ProcessPoolExecutor 使用的一元调用包装（避免在子进程中导入 torch）。"""
    return read_signal(arguments[0], arguments[1])


def _accumulate_task(arguments: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """返回单条记录的逐导联 sum 与 sum of squares（float64）。"""
    waveform = read_signal(arguments[0], arguments[1]).astype(np.float64)
    return waveform.mean(axis=1), (waveform**2).mean(axis=1)


def fit_normalization(
    data_root: str | Path,
    index_csv: str | Path,
    out_path: str | Path,
    split: str = "train",
    max_records: int | None = None,
    workers: int = 1,
    log_every: int = 2000,
) -> dict:
    """只在训练集上拟合逐导联 mean/std，并保存为 JSON。

    参数
    ----
    data_root : PTB-XL 根目录（含 records100/）
    index_csv : prepare_data.py 生成的 labels.csv（含 split 与 filename_lr 列）
    out_path  : 输出 normalization.json 路径
    split     : 必须为 "train"，防止统计泄漏
    max_records : 仅用于快速联调，正式产物不要设置
    """
    if split != "train":
        raise ValueError("归一化参数只能由训练集拟合，split 必须为 'train'")

    frame = pd.read_csv(index_csv)
    if "split" not in frame.columns or "filename_lr" not in frame.columns:
        raise ValueError(f"{index_csv} 缺少 split 或 filename_lr 列")
    train = frame[frame["split"] == "train"]
    if train.empty:
        raise ValueError(f"{index_csv} 中没有训练集记录")
    if max_records is not None:
        train = train.iloc[: int(max_records)]

    count = 0
    sums = np.zeros(N_LEADS, dtype=np.float64)
    sums_sq = np.zeros(N_LEADS, dtype=np.float64)

    tasks = [(str(data_root), str(record_path)) for record_path in train["filename_lr"]]
    total = len(tasks)

    if workers and workers > 1 and total > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as executor:
            for position, (row_sum, row_sumsq) in enumerate(
                executor.map(_accumulate_task, tasks, chunksize=32), start=1
            ):
                sums += row_sum
                sums_sq += row_sumsq
                count += 1
                if log_every and position % log_every == 0:
                    print(f"  [normalization] {position}/{total} records", flush=True)
    else:
        for position, task in enumerate(tasks, start=1):
            row_sum, row_sumsq = _accumulate_task(task)
            sums += row_sum
            sums_sq += row_sumsq
            count += 1
            if log_every and position % log_every == 0:
                print(f"  [normalization] {position}/{total} records", flush=True)

    mean = sums / count
    variance = np.maximum(sums_sq / count - mean**2, 1e-12)
    std = np.sqrt(variance)

    spec = {
        "lead_order": list(LEAD_ORDER),
        "sampling_rate": SAMPLING_RATE,
        "signal_length": SIGNAL_LENGTH,
        "source_split": split,
        "n_records": int(count),
        "mean": [float(value) for value in mean],
        "std": [float(value) for value in std],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec


def load_normalization(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """读取 normalization.json，返回 ``(mean[12,1], std[12,1], spec)``。"""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(spec.get("lead_order", ())) != LEAD_ORDER:
        raise ValueError("normalization.json 的导联顺序与约定不符")

    mean = np.asarray(spec["mean"], dtype=np.float32)
    std = np.asarray(spec["std"], dtype=np.float32)
    if mean.shape != (N_LEADS,) or std.shape != (N_LEADS,):
        raise ValueError("normalization.json 的 mean/std 长度必须为 12")
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise ValueError("normalization.json 的 mean/std 含 NaN/Inf")

    std = np.where(np.abs(std) < 1e-6, 1.0, std)
    return mean.reshape(-1, 1), std.reshape(-1, 1), spec
