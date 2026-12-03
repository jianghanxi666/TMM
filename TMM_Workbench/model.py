"""Numerical model for coherent, isotropic planar multilayers."""
from dataclasses import dataclass
import csv
import io
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from tmm import coh_tmm, position_resolved


METRICS = ("R", "T", "A")
REDUCTIONS = ("中心点", "波段平均", "波段最低", "波段最高")
DIRECTIONS = ("最大化", "最小化", "接近指定值")


def catalog():
    return {
        "空气": {"n": 1.0, "k": 0.0},
        "SiNx（示例）": {"n": 2.15, "k": 0.0},
        "SiO₂（示例）": {"n": 1.46, "k": 0.0},
        "基底（示例）": {"n": 3.5, "k": 0.0},
    }


def initial_layers():
    return [
        {"material": "SiNx（示例）", "d": 59.6, "group": "H", "lo": 30.0, "hi": 150.0}
        if i % 2 == 0 else
        {"material": "SiO₂（示例）", "d": 260.2, "group": "L", "lo": 50.0, "hi": 350.0}
        for i in range(25)
    ]


def import_nk(path, unit, max_gap_nm=0):
    raw = Path(path).read_bytes()
    try:
        data = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        data = raw.decode("gb18030")
    delimiter = next((char for char in (",", "\t", ";") if char in data.splitlines()[0]), None) if data else None
    rows = list(csv.reader(io.StringIO(data), delimiter=delimiter, skipinitialspace=True)) if delimiter else [
        line.split() for line in data.splitlines()
    ]
    rows = [row for row in rows if any(item.strip() for item in row)]
    if not rows:
        raise ValueError("材料文件为空。")
    header = [x.strip().lower() for x in rows[0]]
    wave_aliases = ("wl", "wavelength", "lambda", "λ", "wavelength_nm", "wavelength_um", "波长")
    wave_col = next((i for i, text in enumerate(header) if text in wave_aliases), None)
    if wave_col is not None and "n" in header:
        if header.count(header[wave_col]) != 1 or header.count("n") != 1 or header.count("k") > 1:
            raise ValueError("表头有重复列。请先将材料文件整理为同一波长网格的 wl,n,k 三列。")
        n_col = header.index("n")
        k_col = header.index("k") if "k" in header else None
        unit = {"wavelength_nm": "nm", "wavelength_um": "μm"}.get(header[wave_col], unit)
        rows = rows[1:]
    else:
        wave_col, n_col, k_col = 0, 1, 2 if len(header) == 3 else None
        if len(header) not in (2, 3):
            raise ValueError("数据格式应为 wl,n[,k]，或两至三列的纯数字表。")
    entries = []
    for row in rows:
        try:
            if len(row) != len(header):
                raise ValueError
            wavelength = float(row[wave_col]) * (1000 if unit == "μm" else 1)
            n = float(row[n_col])
            k = float(row[k_col]) if k_col is not None else 0.0
        except (IndexError, ValueError):
            raise ValueError(f"无法读取数据行 {row!r}。请检查列名及数值。") from None
        entries.append([wavelength, n, k])
    table = np.array(sorted(entries))
    if (len(entries) < 2 or not np.isfinite(table).all() or np.any(table[:, 0] <= 0)
            or np.any(np.diff(table[:, 0]) <= 0) or np.any(table[:, 1] <= 0) or np.any(table[:, 2] < 0)):
        raise ValueError("至少需要两行数据。波长须大于零且唯一，n > 0，k ≥ 0。")
    if not np.isfinite(max_gap_nm) or max_gap_nm < 0:
        raise ValueError("最大插值间隔须为非负数。")
    return {"table": table.tolist(), "gap": max_gap_nm, "source": Path(path).name,
            "has_k": k_col is not None}


def optical_index(name, material, wavelengths):
    if "table" not in material:
        n, k = float(material["n"]), float(material["k"])
        if not np.isfinite([n, k]).all() or n <= 0 or k < 0:
            raise ValueError(f"{name} 的 n 或 k 无效。")
        return np.full(len(wavelengths), complex(n, k))
    measured, n, k = np.asarray(material["table"], dtype=float).T
    if (len(measured) < 2 or not np.isfinite([measured, n, k]).all()
            or np.any(measured <= 0) or np.any(np.diff(measured) <= 0)
            or np.any(n <= 0) or np.any(k < 0)):
        raise ValueError(f"{name} 的材料数据无效。")
    if wavelengths.min() < measured[0] or wavelengths.max() > measured[-1]:
        raise ValueError(f"{name} 的数据覆盖 {measured[0]:g}–{measured[-1]:g} nm，"
                         f"请求范围为 {wavelengths.min():g}–{wavelengths.max():g} nm。")
    gap = material.get("gap", 0)
    if gap:
        upper = np.clip(np.searchsorted(measured, wavelengths), 1, len(measured) - 1)
        lower = upper - 1
        blocked = ((wavelengths > measured[lower]) & (wavelengths < measured[upper])
                   & (measured[upper] - measured[lower] > gap))
        if blocked.any():
            raise ValueError(f"{name} 在 {wavelengths[blocked][0]:g} nm 处超出允许的插值间隔。")
    return np.interp(wavelengths, measured, n) + 1j * np.interp(wavelengths, measured, k)


def interval(start, stop, count, *, name="波段"):
    if not np.isfinite([start, stop]).all() or start > stop:
        raise ValueError(f"{name}的起止值无效。")
    if start == stop:
        return np.array([start], dtype=float)
    if count < 2:
        raise ValueError(f"{name}至少需要两个采样点。")
    return np.linspace(start, stop, count)


def check_cancel(cancel):
    if cancel.is_set():
        raise InterruptedError("计算已取消。")


@dataclass
class Stack:
    materials: dict
    layers: list
    incident: str
    substrate: str
    angle: float
    polarization: str

    def prepare(self, wavelengths, angles=None):
        wavelengths = np.asarray(wavelengths, dtype=float)
        angles = np.full(len(wavelengths), self.angle) if angles is None else np.asarray(angles, dtype=float)
        if (wavelengths.size == 0 or not np.isfinite(wavelengths).all() or np.any(wavelengths <= 0)):
            raise ValueError("波长必须是大于零的有限数。")
        if (angles.shape != wavelengths.shape or not np.isfinite(angles).all()
                or np.any(angles < 0) or np.any(angles >= 90)):
            raise ValueError("入射角须满足 0° ≤ θ < 90°。")
        names = [self.incident, *(row["material"] for row in self.layers), self.substrate]
        lookup = {name: optical_index(name, self.materials[name], wavelengths) for name in set(names)}
        if np.any(lookup[self.incident].imag != 0):
            raise ValueError("入射介质须无吸收，才能按入射功率归一化 R、T 和 A。")
        indices = np.column_stack([lookup[name] for name in names])
        return Prepared(wavelengths, np.deg2rad(angles), indices,
                        ("s", "p") if self.polarization == "非偏振" else (self.polarization,))

    def thicknesses(self):
        values = np.array([row["d"] for row in self.layers], dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("所有膜层厚度须大于零。")
        return values

    def groups(self):
        groups = {}
        for index, row in enumerate(self.layers):
            name = row["group"].strip()
            if name:
                lo, hi = row["lo"], row["hi"]
                if not np.isfinite([lo, hi]).all() or not 0 < lo < hi:
                    raise ValueError(f"变量组 {name} 的上下限无效。")
                entry = groups.setdefault(name, {"bounds": (lo, hi), "rows": []})
                if (lo, hi) != entry["bounds"]:
                    raise ValueError(f"变量组 {name} 的所有层应使用同一搜索区间。")
                entry["rows"].append(index)
        return groups


@dataclass
class Prepared:
    wavelengths: np.ndarray
    angles: np.ndarray
    indices: np.ndarray
    polarizations: tuple

    def solutions(self, index, d_list):
        return [coh_tmm(pol, self.indices[index], d_list, self.angles[index], self.wavelengths[index])
                for pol in self.polarizations]

    def spectrum(self, thicknesses, cancel):
        d_list = np.r_[np.inf, thicknesses, np.inf]
        output = np.empty((len(self.wavelengths), 3))
        for i in range(len(output)):
            check_cancel(cancel)
            results = self.solutions(i, d_list)
            r = np.mean([res["R"] for res in results])
            t = np.mean([res["T"] for res in results])
            absorption = 1 - r - t
            output[i] = r, t, 0.0 if abs(absorption) < 1e-14 else absorption
        return output

    def depth(self, thicknesses, cancel):
        if not len(thicknesses):
            raise ValueError("场分布需要至少一层薄膜。")
        results = self.solutions(0, np.r_[np.inf, thicknesses, np.inf])
        starts = np.r_[0.0, np.cumsum(thicknesses)]
        z, intensity, absorption = [], [], []
        for index, d in enumerate(thicknesses, 1):
            check_cancel(cancel)
            for local in np.linspace(0, d, 36):
                fields = [position_resolved(index, local, result) for result in results]
                z.append(starts[index - 1] + local)
                intensity.append(np.mean([sum(abs(field[key]) ** 2 for key in ("Ex", "Ey", "Ez"))
                                          for field in fields]))
                absorption.append(np.mean([field["absor"] for field in fields]))
        return np.column_stack((z, intensity, absorption)), starts


def merit(values, goal):
    reduction = goal["reduce"]
    if reduction == "波段最低":
        measured = values.min()
    elif reduction == "波段最高":
        measured = values.max()
    else:
        measured = values.mean()
    direction = goal["direction"]
    if direction == "最大化":
        loss = 1 - measured
    elif direction == "最小化":
        loss = measured
    else:
        loss = abs(measured - goal["target"] / 100.0)
    return float(measured), float(loss)


def optimize(stack, goals, samples, iterations, aggregate, cancel, progress):
    groups = stack.groups()
    if not groups:
        raise ValueError("请在膜层表里为至少一层设置优化变量组及厚度上下限。")
    if not goals:
        raise ValueError("请添加至少一个优化目标。")
    thickness = stack.thicknesses()
    wavelengths = []
    spans = []
    for goal in goals:
        if not np.isfinite([goal["weight"], goal["target"]]).all() or goal["weight"] <= 0 or not 0 <= goal["target"] <= 100:
            raise ValueError("目标权重须大于零，指定值须为 0–100%。")
        points = interval(goal["start"], goal["end"], samples, name="优化波段")
        if goal["reduce"] == "中心点":
            points = np.array([(goal["start"] + goal["end"]) / 2])
        first = len(wavelengths)
        wavelengths.extend(points)
        spans.append(slice(first, len(wavelengths)))
    unique, inverse = np.unique(wavelengths, return_inverse=True)
    prepared = stack.prepare(unique)
    weights = np.array([goal["weight"] for goal in goals])

    def expand(values):
        design = thickness.copy()
        for entry, value in zip(groups.values(), values):
            design[entry["rows"]] = value
        return design

    def evaluate(values):
        data = prepared.spectrum(expand(values), cancel)[inverse]
        return [merit(data[span, METRICS.index(goal["metric"])], goal)
                for goal, span in zip(goals, spans)]

    def objective(values):
        losses = np.array([loss for _, loss in evaluate(values)])
        if aggregate == "最差加权误差":
            return float(np.max(losses * weights / weights.max()))
        return float(np.average(losses, weights=weights))

    generation = 0

    def update(_x, _convergence):
        nonlocal generation
        generation += 1
        progress(generation, iterations)
        check_cancel(cancel)

    result = differential_evolution(objective, [entry["bounds"] for entry in groups.values()],
                                    rng=0, maxiter=iterations, popsize=8, tol=1e-6,
                                    callback=update, polish=False)
    return expand(result.x), list(zip(groups, result.x)), evaluate(result.x), result.success

