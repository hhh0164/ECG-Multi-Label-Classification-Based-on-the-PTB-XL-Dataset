"""PTB-XL 100 Hz 数据加载（成员 A 主责；此处为 B 训练所需的最小可用实现）。

对外接口（与 docs/model_design.md 第 7 节一致）::

    ds = PTBXLDataset(db_dir, split_csv, split="train", norm_stats=stats, augment=cfg)
    signal, label, ecg_id = ds[i]
    # signal: float32 (12, 1000) 已做导联级 z-score
    # label : float32 (5,)       顺序 NORM/MI/STTC/CD/HYP
    # ecg_id: int

要点
----
1. 只读 ``records100`` 与 ``filename_lr``（100 Hz），不读 500 Hz；
2. 波形用 ``numpy.fromfile`` 直接解析 WFDB format-16（int16 交错），
   与 ``wfdb.rdrecord`` 结果一致但快一个数量级（已验证 checksum）；
3. 归一化统计量**只由训练集拟合**，通过 ``compute_norm_stats`` 得到并随 checkpoint 保存；
4. 增强只在 ``split == "train"`` 且显式传入 ``augment`` 时生效。
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data_pipeline.label_mapping import LABELS, NUM_CLASSES, get_diagnostic_map

SIGNAL_LEADS = 12


# ----------------------------------------------------------------------------
# WFDB format-16 读取
# ----------------------------------------------------------------------------
def read_header(hea_path: str | Path) -> Tuple[int, float, int, np.ndarray, np.ndarray]:
    """解析 .hea，返回 (n_sig, fs, n_samples, gains, baselines)。"""
    with open(hea_path, "r", encoding="latin-1") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    head = lines[0].split()
    n_sig, fs, n_samples = int(head[1]), float(head[2]), int(head[3])
    gains = np.zeros(n_sig, dtype=np.float64)
    baselines = np.zeros(n_sig, dtype=np.float64)
    for i in range(n_sig):
        parts = lines[1 + i].split()
        gain_field = parts[2]  # e.g. "1000.0(0)/mV"
        baseline = 0.0
        if "(" in gain_field:
            gain_str, rest = gain_field.split("(", 1)
            baseline = float(rest.split(")")[0])
        else:
            gain_str = gain_field.split("/")[0]
        gains[i] = float(gain_str)
        baselines[i] = baseline
    return n_sig, fs, n_samples, gains, baselines


def read_record_16bit(record_path_without_ext: str | Path) -> np.ndarray:
    """读取 format-16 记录，返回物理值 ``(n_sig, n_samples)`` 的 float32（单位 mV）。"""
    rec = Path(record_path_without_ext)
    hea_path = rec.with_suffix(".hea")
    dat_path = rec.with_suffix(".dat")
    n_sig, _fs, n_samples, gains, baselines = read_header(hea_path)

    raw = np.fromfile(dat_path, dtype="<i2")
    expected = n_sig * n_samples
    if raw.size != expected:
        raise ValueError(
            f"{dat_path}: expected {expected} int16 samples, got {raw.size}"
        )
    # WFDB 交错存储：每采样点依次存 12 个导联
    sig = raw.reshape(n_samples, n_sig).T.astype(np.float32)
    phys = (sig - baselines[:, None].astype(np.float32)) / gains[:, None].astype(np.float32)
    return phys


# ----------------------------------------------------------------------------
# 元数据
# ----------------------------------------------------------------------------
def load_split_table(db_dir: str | Path, split_csv: str | Path) -> pd.DataFrame:
    """合并 ``ptbxl_database.csv``（含标签）与 ``split.csv``（train/val/test）。"""
    db_dir = Path(db_dir)
    df = pd.read_csv(db_dir / "ptbxl_database.csv", index_col="ecg_id")
    diag_map = get_diagnostic_map(db_dir)

    def _superclasses(val: str) -> List[str]:
        try:
            codes = ast.literal_eval(val) if isinstance(val, str) else {}
        except (ValueError, SyntaxError):
            codes = {}
        out: List[str] = []
        for code in (codes or {}):
            cls = diag_map.get(code)
            if cls is not None and cls not in out:
                out.append(cls)
        return out

    df["superclasses"] = df["scp_codes"].apply(_superclasses)
    for label in LABELS:
        df[label] = df["superclasses"].apply(lambda s: int(label in s))

    split = pd.read_csv(split_csv).set_index("ecg_id")
    df = df.join(split[["split"]], how="inner")
    return df


# ----------------------------------------------------------------------------
# 归一化统计量（只用训练集）
# ----------------------------------------------------------------------------
def compute_norm_stats(
    db_dir: str | Path,
    split_csv: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
    filename_col: str = "filename_lr",
) -> Dict[str, List[float]]:
    """在训练集上逐导联估计 mean/std（物理 mV 尺度）。"""
    df = load_split_table(db_dir, split_csv)
    train_df = df[df["split"] == "train"]
    if max_samples is not None and len(train_df) > max_samples:
        train_df = train_df.sample(n=max_samples, random_state=seed)

    db_dir = Path(db_dir)
    acc_sum = np.zeros(SIGNAL_LEADS, dtype=np.float64)
    acc_sq = np.zeros(SIGNAL_LEADS, dtype=np.float64)
    n_points = 0

    for rel in train_df[filename_col]:
        sig = read_record_16bit(db_dir / rel.replace("/", os.sep))
        acc_sum += sig.sum(axis=1, dtype=np.float64)
        acc_sq += (sig.astype(np.float64) ** 2).sum(axis=1)
        n_points += sig.shape[1]

    mean = acc_sum / n_points
    var = acc_sq / n_points - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-12))
    return {"mean": mean.tolist(), "std": std.tolist(), "n_records": [len(train_df)]}


# ----------------------------------------------------------------------------
# 增强（仅在训练集）
# ----------------------------------------------------------------------------
class Augmenter:
    """batch 内逐样本的轻量增强，所有操作在归一化后的尺度上进行。"""

    def __init__(
        self,
        noise_std: float = 0.05,
        amp_scale: Sequence[float] = (0.9, 1.1),
        time_shift: int = 100,
        lead_dropout_prob: float = 0.10,
        time_mask_ratio: float = 0.10,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.noise_std = noise_std
        self.amp_scale = tuple(amp_scale)
        self.time_shift = int(time_shift)
        self.lead_dropout_prob = lead_dropout_prob
        self.time_mask_ratio = time_mask_ratio
        self.rng = rng or np.random.default_rng()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (12, T) float32，返回增强后的副本。"""
        T = x.shape[1]

        if self.time_shift > 0:
            shift = int(self.rng.integers(-self.time_shift, self.time_shift + 1))
            if shift != 0:
                x = np.roll(x, shift, axis=1)

        if self.amp_scale[1] > 0:
            scale = float(self.rng.uniform(*self.amp_scale))
            x = x * scale

        if self.noise_std > 0:
            x = x + self.rng.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)

        if self.lead_dropout_prob > 0 and self.rng.random() < self.lead_dropout_prob:
            lead = int(self.rng.integers(0, x.shape[0]))
            x[lead, :] = 0.0

        if self.time_mask_ratio > 0 and self.rng.random() < 0.5:
            mask_len = max(int(T * self.time_mask_ratio), 1)
            start = int(self.rng.integers(0, max(T - mask_len, 1)))
            x[:, start : start + mask_len] = 0.0

        return x.astype(np.float32, copy=False)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class PTBXLDataset(Dataset):
    """PTB-XL 100 Hz 多标签数据集。

    Parameters
    ----------
    db_dir
        数据集根目录（含 ``records100`` 与 ``ptbxl_database.csv``）。
    split_csv
        划分文件，列 ``ecg_id,patient_id,strat_fold,split``。
    split
        ``train`` / ``val`` / ``test``。
    norm_stats
        ``compute_norm_stats`` 的返回值；为 ``None`` 时不做归一化（仅调试用）。
    augment
        ``Augmenter`` 实例；非空且 ``split=='train'`` 时生效。
    cache_in_memory
        是否把整段波形缓存在内存（100 Hz 全量约 0.5 GB int16），可显著加速。
    """

    def __init__(
        self,
        db_dir: str | Path,
        split_csv: str | Path,
        split: str = "train",
        norm_stats: Dict[str, List[float]] | None = None,
        augment: Augmenter | None = None,
        cache_in_memory: bool = True,
        filename_col: str = "filename_lr",
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split}")

        self.db_dir = Path(db_dir)
        self.split = split
        self.augment = augment if split == "train" else None

        df = load_split_table(self.db_dir, split_csv)
        self.df = df[df["split"] == split].sort_index()

        self.ecg_ids = self.df.index.to_numpy()
        self.patient_ids = self.df["patient_id"].to_numpy()
        self.filenames = self.df[filename_col].tolist()
        self.labels = self.df[LABELS].to_numpy(dtype=np.float32)

        if norm_stats is not None:
            self.mean = np.asarray(norm_stats["mean"], dtype=np.float32)[:, None]
            self.std = np.asarray(norm_stats["std"], dtype=np.float32)[:, None]
        else:
            self.mean = None
            self.std = None

        self._cache: Dict[int, np.ndarray] | None = {} if cache_in_memory else None
        if cache_in_memory:
            self._preload()

    # -- 内部 ---------------------------------------------------------------
    def _load_raw(self, idx: int) -> np.ndarray:
        rel = self.filenames[idx].replace("/", os.sep)
        return read_record_16bit(self.db_dir / rel)

    def _preload(self) -> None:
        assert self._cache is not None
        for i in range(len(self.filenames)):
            self._cache[i] = self._load_raw(i)

    def _normalize(self, sig: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            return sig.astype(np.float32, copy=False)
        return (sig - self.mean) / self.std

    # -- Dataset 协议 -------------------------------------------------------
    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        if self._cache is not None and idx in self._cache:
            sig = self._cache[idx].copy()
        else:
            sig = self._load_raw(idx)

        sig = self._normalize(sig)
        if self.augment is not None:
            sig = self.augment(sig)

        return (
            torch.from_numpy(np.ascontiguousarray(sig)),
            torch.from_numpy(self.labels[idx]),
            int(self.ecg_ids[idx]),
        )

    # -- 辅助 ---------------------------------------------------------------
    def class_positive_counts(self) -> np.ndarray:
        """训练集每类阳性样本数（用于计算 pos_weight）。"""
        return self.labels.sum(axis=0)

    def pos_weight(self) -> torch.Tensor:
        """``pos_weight = N_neg / N_pos``，仅由本（训练）子集统计。"""
        pos = self.labels.sum(axis=0).astype(np.float64)
        n = len(self.labels)
        neg = n - pos
        w = np.divide(neg, np.maximum(pos, 1.0))
        return torch.tensor(w, dtype=torch.float32)

    def meta_frame(self) -> pd.DataFrame:
        """返回该子集的元数据（用于导出预测 CSV）。"""
        out = self.df.reset_index()[["ecg_id", "patient_id", "strat_fold"] + LABELS].copy()
        return out
