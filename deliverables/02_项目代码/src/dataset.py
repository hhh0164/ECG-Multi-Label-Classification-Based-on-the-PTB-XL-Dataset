"""PyTorch Dataset / DataLoader 与波形缓存（成员 A）。

接口约定（B 的模型必须与此一致）
--------------------------------
* 单条样本 ``x``: ``float32 [12, 1000]``，导联顺序见 ``LEAD_ORDER``。
* 单条标签 ``y``: ``float32 [5]``，顺序为 ``LABELS = NORM, MI, STTC, CD, HYP``。
* ``__getitem__`` 返回 ``(x_tensor, y_tensor)``。
* 归一化在 Dataset 内完成；``transform`` 在归一化之后执行，可用作数据增强。

索引文件为 ``prepare_data.py`` 生成的 ``labels.csv``（含 split / filename_lr / y_* 列）。
可选使用 ``build_signal_cache`` 预先把波形写成 ``.npy``，训练时内存映射读取。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .label_mapping import LABEL_COLUMNS
from .normalization import (
    LEAD_ORDER,
    N_LEADS,
    SIGNAL_LENGTH,
    load_normalization,
    read_signal,
    read_signal_task,
)


class PTBXLDataset(Dataset):
    """按 split 读取 PTB-XL 100 Hz 波形，返回 ``(x, y)``。

    参数
    ----
    data_root : PTB-XL 根目录
    index_csv : labels.csv 路径
    split     : train / val / test
    normalization : normalization.json 路径；None 表示不做归一化（仅用于排查）
    cache_dir : 可选的波形缓存目录（由 build_signal_cache 生成）
    transform : 可选，作用在归一化后的 ``[12, 1000]`` numpy 数组上
    """

    def __init__(
        self,
        data_root: str | Path,
        index_csv: str | Path,
        split: str,
        normalization: str | Path | None = None,
        cache_dir: str | Path | None = None,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"非法 split: {split}")

        frame = pd.read_csv(index_csv)
        required = {"ecg_id", "split", "filename_lr", *LABEL_COLUMNS}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{index_csv} 缺少列: {sorted(missing)}")

        frame = (
            frame[frame["split"] == split]
            .sort_values("ecg_id")
            .reset_index(drop=True)
        )
        if frame.empty:
            raise ValueError(f"split={split} 没有记录")

        self.data_root = Path(data_root)
        self.split = split
        self.frame = frame
        self.ecg_ids = frame["ecg_id"].to_numpy(dtype=np.int64)
        self.record_paths = frame["filename_lr"].astype(str).tolist()
        self.targets = frame[list(LABEL_COLUMNS)].to_numpy(dtype=np.float32)
        self.transform = transform

        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        if normalization is not None:
            self.mean, self.std, _ = load_normalization(normalization)

        self._signals = None
        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            signals_path = cache_dir / f"signals_{split}.npy"
            ids_path = cache_dir / f"ecg_ids_{split}.npy"
            if signals_path.is_file() and ids_path.is_file():
                cached_ids = np.load(ids_path)
                if not np.array_equal(cached_ids, self.ecg_ids):
                    raise ValueError(
                        f"缓存 {signals_path} 的 ecg_id 顺序与 {index_csv} 不一致，"
                        "请用最新的 labels.csv 重建缓存"
                    )
                signals = np.load(signals_path, mmap_mode="r")
                expected = (len(frame), N_LEADS, SIGNAL_LENGTH)
                if signals.shape != expected:
                    raise ValueError(f"缓存形状 {signals.shape}，期望 {expected}")
                self._signals = signals

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._signals is not None:
            waveform = np.array(self._signals[index], dtype=np.float32, copy=True)
        else:
            waveform = read_signal(self.data_root, self.record_paths[index])

        if self.mean is not None and self.std is not None:
            waveform = (waveform - self.mean) / self.std

        if self.transform is not None:
            waveform = np.asarray(self.transform(waveform), dtype=np.float32)
            if waveform.shape != (N_LEADS, SIGNAL_LENGTH):
                raise ValueError(
                    f"transform 输出形状为 {waveform.shape}，期望 {(N_LEADS, SIGNAL_LENGTH)}"
                )

        x = torch.from_numpy(np.ascontiguousarray(waveform))
        y = torch.from_numpy(self.targets[index].copy())
        return x, y

    def label_names(self) -> tuple[str, ...]:
        return tuple(LABEL_COLUMNS)


def make_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    **kwargs,
) -> DataLoader:
    """DataLoader 工厂；Windows 下 num_workers > 0 也可用（spawn）。"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        **kwargs,
    )


def build_signal_cache(
    data_root: str | Path,
    index_csv: str | Path,
    cache_dir: str | Path,
    splits: Iterable[str] = ("train", "val", "test"),
    workers: int = 4,
    overwrite: bool = False,
    log_every: int = 2000,
) -> None:
    """把各 split 的波形按 ecg_id 升序写成 ``signals_{split}.npy``。

    缓存保存原始 mV 值（未归一化），归一化仍由 Dataset 按 normalization.json 应用。
    """
    from concurrent.futures import ProcessPoolExecutor

    frame = pd.read_csv(index_csv)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        subset = (
            frame[frame["split"] == split]
            .sort_values("ecg_id")
            .reset_index(drop=True)
        )
        if subset.empty:
            raise ValueError(f"split={split} 没有记录")

        signals_path = cache_dir / f"signals_{split}.npy"
        ids_path = cache_dir / f"ecg_ids_{split}.npy"
        if signals_path.exists() and not overwrite:
            print(f"[cache] 已存在，跳过 {signals_path}")
            continue

        shape = (len(subset), N_LEADS, SIGNAL_LENGTH)
        signals = np.lib.format.open_memmap(
            str(signals_path), mode="w+", dtype=np.float32, shape=shape
        )
        tasks = [(str(data_root), str(path)) for path in subset["filename_lr"]]

        print(f"[cache] {split}: {len(tasks)} records -> {signals_path}")
        if workers and workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for position, waveform in enumerate(
                    executor.map(read_signal_task, tasks, chunksize=16), start=1
                ):
                    signals[position - 1] = waveform
                    if log_every and position % log_every == 0:
                        print(f"  [cache] {split} {position}/{len(tasks)}", flush=True)
        else:
            for position, task in enumerate(tasks, start=1):
                signals[position - 1] = read_signal_task(task)
                if log_every and position % log_every == 0:
                    print(f"  [cache] {split} {position}/{len(tasks)}", flush=True)

        signals.flush()
        del signals
        np.save(ids_path, subset["ecg_id"].to_numpy(dtype=np.int64))
        print(f"[cache] {split}: 完成")
