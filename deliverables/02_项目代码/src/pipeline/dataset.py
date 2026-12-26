"""PTB-XL 数据加载适配层（B 训练用）。

标签与划分直接读取成员 A 的 ``outputs/data/labels.csv`` 与 ``outputs/data/split.csv``，
B 侧不再重建标签映射；本文件只保留训练需要的读取加速、内存缓存与数据增强。


对外接口（与 docs/model_design.md 第 7 节一致）::

    ds = PTBXLDataset(db_dir, split_csv, split="train", norm_stats=stats, augment=cfg)
    signal, label, ecg_id = ds[i]
    # signal: float32 (12, 1000) 已做导联级 z-score
    # label : float32 (5,)       顺序 NORM/MI/STTC/CD/HYP
    # ecg_id: int

要点
----
1. 默认读取 ``records100`` 与 ``filename_lr``（100 Hz）；500 Hz 实验通过
   ``filename_hr`` / ``records500`` 读取；
2. 波形用 ``numpy.fromfile`` 直接解析 WFDB format-16（int16 交错），
   与 ``wfdb.rdrecord`` 结果一致但快一个数量级（已验证 checksum）；
3. 100 Hz 归一化直接使用 ``outputs/data/normalization.json``；500 Hz 用
   ``compute_norm_stats`` 只在训练集上拟合，二者都随 checkpoint 保存；
4. 增强只在 ``split == "train"`` 且显式传入 ``augment`` 时生效。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.pipeline.label_mapping import LABELS, NUM_CLASSES

SIGNAL_LEADS = 12
REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str | Path) -> Path:
    """相对路径按仓库根目录解析，保证从任意工作目录运行结果一致。"""
    path = Path(path)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def resolve_db_dir(db_dir: str | Path | None = None) -> Path:
    """解析 PTB-XL 根目录，避免在配置里写死个人路径。

    优先级：``PTBXL_DB_DIR`` 环境变量 > 配置中的显式路径 > 自动搜索
    仓库 ``data/*`` 或 ``datasets/*`` 下的 ``ptbxl_database.csv``。
    配置值为 ``auto`` / 空时直接自动搜索。
    """
    env = os.environ.get("PTBXL_DB_DIR")
    if env:
        path = _resolve(env)
        if not (path / "ptbxl_database.csv").is_file():
            raise FileNotFoundError(
                f"PTBXL_DB_DIR={env} 下找不到 ptbxl_database.csv"
            )
        return path

    text = "" if db_dir is None else str(db_dir).strip()
    if text and text.lower() not in {"auto", "none", "."}:
        path = _resolve(text)
        if (path / "ptbxl_database.csv").is_file():
            return path
        print(f"[data] 配置的 db_dir 不存在: {path}，尝试自动搜索 data/*、datasets/*")

    candidates = []
    for base in (REPO_ROOT / "data", REPO_ROOT / "datasets"):
        if base.is_dir():
            candidates.extend(
                candidate
                for candidate in sorted(base.glob("*"))
                if (candidate / "ptbxl_database.csv").is_file()
            )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            "未找到 PTB-XL 数据目录；请设置 PTBXL_DB_DIR 或 configs 的 data.db_dir"
        )
    raise FileNotFoundError(
        f"找到多个候选数据集目录: {[str(path) for path in candidates]}；"
        "请设置 PTBXL_DB_DIR 指定其中一个"
    )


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
    """合并原始元数据与 A 生成的 ``labels.csv`` / ``split.csv``。

    * 标签直接取 A 的 ``outputs/data/labels.csv``（``y_*`` 列），B 侧不再重建；
    * 划分直接取 A 的 ``outputs/data/split.csv``；
    * 原始 ``ptbxl_database.csv`` 只用于补充 ``filename_hr`` 等 500 Hz 需要的列。

    ``split_csv`` 的相对路径按仓库根目录解析；``labels.csv`` 与它同目录。
    """
    db_dir = resolve_db_dir(db_dir)
    split_csv = _resolve(split_csv)
    labels_csv = split_csv.parent / "labels.csv"
    if not labels_csv.is_file():
        raise FileNotFoundError(
            f"找不到 A 生成的标签文件: {labels_csv}；"
            "请先在仓库根目录运行 scripts/prepare_data.py"
        )

    meta = pd.read_csv(db_dir / "ptbxl_database.csv", index_col="ecg_id")
    split = pd.read_csv(split_csv).set_index("ecg_id")
    labels = pd.read_csv(labels_csv).set_index("ecg_id")

    expected_columns = [f"y_{label}" for label in LABELS]
    label_columns = [column for column in labels.columns if column.startswith("y_")]
    if label_columns != expected_columns:
        raise ValueError(
            f"{labels_csv} 的标签列顺序为 {label_columns}，与 LABELS={list(LABELS)} 不一致"
        )
    if not split.index.isin(labels.index).all() or not labels.index.isin(split.index).all():
        raise ValueError("labels.csv 与 split.csv 的 ecg_id 集合不一致")

    extra = labels[expected_columns].rename(
        columns={f"y_{label}": label for label in LABELS}
    )
    extra = extra.join(split[["split"]], how="inner")
    if len(extra) != len(split):
        raise ValueError("split.csv 存在重复或缺失的 ecg_id")

    df = meta.join(extra, how="inner")
    if len(df) != len(meta):
        raise ValueError(
            f"labels.csv 仅覆盖 {len(df)}/{len(meta)} 条记录，请检查 prepare_data 输出"
        )
    if not set(df["split"].unique()).issubset({"train", "val", "test"}):
        raise ValueError(f"split 列含非法取值: {set(df['split'].unique())}")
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

    db_dir = resolve_db_dir(db_dir)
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

        self.db_dir = resolve_db_dir(db_dir)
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
