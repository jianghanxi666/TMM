"""Run with python app.py."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from model import Stack, METRICS, REDUCTIONS, DIRECTIONS, catalog, initial_layers, import_nk, interval, optimize

MODES = ("波长光谱", "单波长", "角度扫描", "厚度扫描", "场分布", "厚度优化")
GOAL = {"metric": "R", "direction": "最大化", "reduce": "中心点", "start": 516.7, "end": 516.7,
        "target": 100.0, "weight": 1.0}
SETTINGS = {
    "incident": ("入射介质", "空气"), "substrate": ("基底", "基底（示例）"),
    "angle": ("入射角 °", "0"), "pol": ("偏振", "s"),
    "start": ("光谱起点 nm", "400"), "end": ("光谱终点 nm", "1100"),
    "points": ("光谱采样数", "351"), "report": ("额外查询 nm", "700"),
    "single": ("单点波长 nm", "700"), "scan_points": ("扫描采样数", "81"),
    "angle_lo": ("角度起点 °", "0"), "angle_hi": ("角度终点 °", "80"),
    "thick_lo": ("膜厚起点 nm", "30"), "thick_hi": ("膜厚终点 nm", "150"),
    "samples": ("每目标波段采样数", "11"), "iterations": ("最大迭代代数", "70"),
    "aggregate": ("目标合并", "加权平均误差"),
}
COLORS = ("#2268d3", "#008579", "#bf632e")


def form(parent, entries):
    controls = {}
    for idx, (key, label, default, choices) in enumerate(entries):
        row, column = divmod(idx, 2)
        parent.columnconfigure(column, weight=1, uniform="field")
        outer = ttk.Frame(parent)
        outer.grid(row=row, column=column, sticky="ew", padx=5, pady=4)
        ttk.Label(outer, text=label).pack(anchor="w")
        value = tk.StringVar(value=default)
        widget = (ttk.Entry(outer, textvariable=value, width=15) if choices is None else
                  ttk.Combobox(outer, textvariable=value, values=choices, width=15, state="readonly"))
        widget.pack(fill="x", pady=(2, 0))
        controls[key] = value, widget
    return controls


def dialog(root, title, entries, convert):
    window = tk.Toplevel(root)
    window.title(title)
    window.transient(root)
    window.resizable(False, False)
    body = ttk.Frame(window, padding=15)
    body.pack(fill="both", expand=True)
    controls = form(body, entries)
    result = None

    def accept(_event=None):
        nonlocal result
        try:
            result = convert({k: v.get().strip() for k, (v, _) in controls.items()})
        except (ValueError, OSError) as exc:
            messagebox.showerror("检查输入", str(exc), parent=window)
        else:
            window.destroy()

    bar = ttk.Frame(body)
    bar.grid(row=(len(entries) + 1) // 2, columnspan=2, sticky="e", pady=(9, 0))
    ttk.Button(bar, text="取消", command=window.destroy).pack(side="left", padx=4)
    ttk.Button(bar, text="确定", command=accept, style="Accent.TButton").pack(side="left")
    window.bind("<Return>", accept)
    window.bind("<Escape>", lambda _event: window.destroy())
    window.wait_visibility()
    window.grab_set()
    next(iter(controls.values()))[1].focus_set()
    root.wait_window(window)
    return result


class Workbench:
    def __init__(self, root):
        self.root = root
        self.materials = catalog()
        self.layers = initial_layers()
        self.goals = [GOAL.copy(), dict(GOAL, start=1033.3, end=1033.3)]
        self.result = None
        self.messages = Queue()
        self.cancel = Event()
        self.busy = False
        self.buttons = []
        self.controls = {}
        root.title("TMM 工作台")
        root.geometry("1280x810")
        root.minsize(1040, 685)
        layout = ttk.Frame(root, padding=14)
        layout.pack(fill="both", expand=True)
        header = ttk.Frame(layout)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="TMM 工作台", style="Title.TLabel").pack(side="left")
        self.project = tk.StringVar(value="SiNx / SiO₂ 示例膜系")
        ttk.Label(header, textvariable=self.project, style="Muted.TLabel").pack(side="left", padx=14)
        self.button(header, "保存项目", self.save, side="right")
        self.button(header, "打开项目", self.load, side="right")
        pane = ttk.Panedwindow(layout, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left, right = ttk.Frame(pane, width=465), ttk.Frame(pane, padding=(12, 0))
        pane.add(left, weight=0)
        pane.add(right, weight=1)
        self.tabs = ttk.Notebook(left)
        self.tabs.pack(fill="both", expand=True, pady=(0, 8))
        self.build_tabs()
        actions = ttk.Frame(left)
        actions.pack(fill="x")
        self.mode = tk.StringVar(value=MODES[0])
        ttk.Combobox(actions, textvariable=self.mode, values=MODES, state="readonly", width=14).pack(
            side="left", fill="x", expand=True)
        self.button(actions, "运行计算", self.run, accent=True)
        self.stop = ttk.Button(actions, text="取消", command=lambda: self.cancel.set(), state="disabled")
        self.stop.pack(side="left")
        heading = ttk.Frame(right)
        heading.pack(fill="x")
        self.title = tk.StringVar(value="计算结果")
        ttk.Label(heading, textvariable=self.title, style="Section.TLabel").pack(side="left")
        self.apply = self.button(heading, "应用优化厚度", self.apply_design, side="right")
        self.export = self.button(heading, "导出 CSV", self.export_data, side="right")
        self.figure = Figure(figsize=(6.4, 4), dpi=105, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False).pack(side="bottom", fill="x")
        summary = ttk.Frame(right)
        summary.pack(side="bottom", fill="x", pady=6)
        self.output = tk.Text(summary, height=8, wrap="word", bg="#f1f5fb", fg="#15304a",
                              padx=10, pady=7, borderwidth=0, state="disabled")
        scroll = ttk.Scrollbar(summary, command=self.output.yview)
        self.output.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.output.pack(side="left", fill="both", expand=True)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.status = tk.StringVar(value="就绪")
        ttk.Label(layout, textvariable=self.status, style="Muted.TLabel").pack(anchor="w", pady=(5, 0))
        self.refresh()
        for key, (value, _) in self.controls.items():
            value.trace_add("write", self.invalidate_design)
        self.apply.state(["disabled"])
        self.export.state(["disabled"])
        self.root.after(80, self.poll)
        self.root.after_idle(self.run)

    def button(self, parent, text, command, side="left", accent=False):
        button = ttk.Button(parent, text=text, command=command, style="Accent.TButton" if accent else "TButton")
        button.pack(side=side, padx=2, pady=2)
        self.buttons.append(button)
        return button

    def tab(self, title):
        frame = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(frame, text=title)
        return frame


    def table(self, parent, headings):
        area = ttk.Frame(parent)
        area.pack(fill="both", expand=True, pady=5)
        columns = [str(i) for i in range(len(headings))]
        tree = ttk.Treeview(area, columns=columns, show="headings", height=11, selectmode="browse")
        for col, (title, width) in zip(columns, headings):
            tree.heading(col, text=title)
            tree.column(col, width=width, minwidth=30, anchor="center")
        scroll = ttk.Scrollbar(area, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        return tree

    def buttons_row(self, parent, actions):
        bar = ttk.Frame(parent)
        bar.pack(fill="x")
        for title, callback in actions:
            self.button(bar, title, callback)

    def build_tabs(self):
        frame = self.tab("膜层")
        ttk.Label(frame, text="膜层按入射侧到基底排列 · 厚度单位 nm", style="Muted.TLabel").pack(anchor="w")
        self.layer_tree = self.table(frame, (("层", 34), ("材料", 130), ("膜厚", 66),
                                             ("变量组", 68), ("厚度范围", 100)))
        self.buttons_row(frame, (("添加层", lambda: self.edit_layer(True)), ("编辑", self.edit_layer),
                                 ("复制", lambda: self.move_layer("copy")), ("删除", lambda: self.move_layer("delete"))))
        self.buttons_row(frame, (("上移", lambda: self.move_layer("up")), ("下移", lambda: self.move_layer("down")),
                                 ("加入周期", self.period), ("清空", self.clear)))
        self.layer_tree.bind("<Double-1>", lambda _event: self.edit_layer())

        frame = self.tab("材料")
        ttk.Label(frame, text="导入色散数据或提供常数 n、k", style="Muted.TLabel").pack(anchor="w")
        self.material_tree = self.table(frame, (("材料", 156), ("光学常数 / 覆盖范围", 232)))
        self.buttons_row(frame, (("添加常数材料", lambda: self.material(False)),
                                 ("导入 n,k", lambda: self.material(True)), ("替换膜系用材", self.replace_material)))

        frame = self.tab("仿真")
        choices = {"incident": (), "substrate": (), "pol": ("s", "p", "非偏振")}
        for title, keys in (("边界条件", ("incident", "substrate", "angle", "pol")),
                            ("波长光谱", ("start", "end", "points", "report")),
                            ("单点、场分布与扫描", ("single", "scan_points", "angle_lo", "angle_hi",
                                                     "thick_lo", "thick_hi"))):
            section = ttk.LabelFrame(frame, text=title, padding=2)
            section.pack(fill="x", pady=(0, 5))
            self.controls.update(form(section, [(key, *SETTINGS[key], choices.get(key)) for key in keys]))

        frame = self.tab("优化目标")
        ttk.Label(frame, text="填写变量组的层会参与厚度搜索。", style="Muted.TLabel").pack(anchor="w")
        self.goal_tree = self.table(frame, (("量", 38), ("方向", 85), ("统计", 82),
                                           ("波长 (nm)", 104), ("目标 %", 63), ("权重", 46)))
        self.buttons_row(frame, (("添加目标", lambda: self.edit_goal(True)), ("编辑", self.edit_goal),
                                 ("删除", self.delete_goal)))
        self.goal_tree.bind("<Double-1>", lambda _event: self.edit_goal())
        section = ttk.Frame(frame)
        section.pack(fill="x", pady=(3, 0))
        self.controls.update(form(section, [
            (key, *SETTINGS[key], ("加权平均误差", "最差加权误差") if key == "aggregate" else None)
            for key in ("samples", "iterations", "aggregate")
        ]))

    @staticmethod
    def selected(tree):
        ids = tree.selection()
        return int(ids[0]) if ids else None

    def fill(self, tree, rows):
        selected = self.selected(tree)
        tree.delete(*tree.get_children())
        tree.tag_configure("stripe", background="#eef4fb")
        for idx, values in enumerate(rows):
            tree.insert("", "end", iid=str(idx), values=values, tags=("stripe",) if idx % 2 else ())
        if selected is not None and tree.exists(str(selected)):
            tree.selection_set(str(selected))

    def refresh(self):
        self.fill(self.layer_tree, [(i + 1, row["material"], f'{row["d"]:.6g}', row["group"],
                                     f'{row["lo"]:g}–{row["hi"]:g}' if row["group"] else "固定")
                                    for i, row in enumerate(self.layers)])
        self.fill(self.material_tree, [(name, f'{m["table"][0][0]:g}–{m["table"][-1][0]:g} nm'
                                         + (" · k=0" if not m.get("has_k", True) else "")
                                         if "table" in m else f'n={m["n"]:g}   k={m["k"]:g}')
                                        for name, m in self.materials.items()])
        self.fill(self.goal_tree, [(g["metric"], g["direction"], g["reduce"],
                                    f'{g["start"]:g}' if g["start"] == g["end"] else f'{g["start"]:g}–{g["end"]:g}',
                                    g["target"] if g["direction"] == "接近指定值" else "—", g["weight"])
                                   for g in self.goals])
        for key in ("incident", "substrate"):
            self.controls[key][1]["values"] = tuple(self.materials)

    def invalidate_design(self, *_args):
        self.apply.state(["disabled"])

    def changed(self):
        self.refresh()
        self.apply.state(["disabled"])
        self.status.set("设置已更新。运行计算可刷新光谱。")

    def edit_layer(self, new=False):
        if self.busy:
            return
        index = self.selected(self.layer_tree)
        if not new and index is None:
            return
        row = (dict(material=next(iter(self.materials)), d=100, group="", lo=20, hi=250)
               if new else self.layers[index])

        def convert(v):
            d = float(v["d"])
            lo, hi = (float(v["lo"]), float(v["hi"])) if v["group"] else (0.0, 0.0)
            if not np.isfinite([d, lo, hi]).all() or d <= 0 or (v["group"] and not 0 < lo < hi):
                raise ValueError("厚度须大于零。优化上下限须满足 0 < 下限 < 上限。")
            return dict(v, d=d, lo=lo, hi=hi)

        entry = dialog(self.root, "编辑膜层", [
            ("material", "材料", row["material"], tuple(self.materials)),
            ("d", "厚度 nm", row["d"], None), ("group", "变量组（留空则固定）", row["group"], None),
            ("lo", "下限 nm", row["lo"], None), ("hi", "上限 nm", row["hi"], None),
        ], convert)
        if entry is not None:
            if new:
                self.layers.insert(len(self.layers) if index is None else index + 1, entry)
            else:
                self.layers[index] = entry
            if entry["group"]:
                for peer in self.layers:
                    if peer["group"] == entry["group"]:
                        peer.update(d=entry["d"], lo=entry["lo"], hi=entry["hi"])
            self.changed()

    def move_layer(self, direction):
        index = self.selected(self.layer_tree)
        if index is None:
            return
        if direction == "copy":
            self.layers.insert(index + 1, self.layers[index].copy())
        elif direction == "delete":
            self.layers.pop(index)
        else:
            new = index + (1 if direction == "down" else -1)
            if not 0 <= new < len(self.layers):
                return
            self.layers.insert(new, self.layers.pop(index))
            index = new
        self.changed()
        if self.layer_tree.exists(str(index)):
            self.layer_tree.selection_set(str(index))

    def clear(self):
        if self.layers and messagebox.askyesno("清空", "清空所有有限厚度膜层？", parent=self.root):
            self.layers.clear()
            self.changed()


    def period(self):
        names = tuple(self.materials)
        fields = [("high", "H 材料", names[min(1, len(names) - 1)], names),
                  ("low", "L 材料", names[min(2, len(names) - 1)], names),
                  ("dh", "H 厚度 nm", 59.6, None), ("dl", "L 厚度 nm", 260.2, None),
                  ("count", "完整周期数", 12, None), ("cap", "末尾额外 H 层", "是", ("是", "否"))]

        def convert(v):
            h, l, count = float(v["dh"]), float(v["dl"]), int(v["count"])
            if count < 1 or not np.isfinite([h, l]).all() or min(h, l) <= 0:
                raise ValueError("请设置正厚度及至少一个周期。")
            names = {row["group"] for row in self.layers}
            index = 1
            while f"H{index}" in names or f"L{index}" in names:
                index += 1
            high = dict(material=v["high"], d=h, group=f"H{index}", lo=h / 2, hi=h * 2)
            low = dict(material=v["low"], d=l, group=f"L{index}", lo=l / 2, hi=l * 2)
            rows = [high, low] * count + ([high] if v["cap"] == "是" else [])
            return [row.copy() for row in rows]

        rows = dialog(self.root, "加入 H/L 周期", fields, convert)
        if rows is not None:
            self.layers.extend(rows)
            self.changed()

    def material(self, imported):
        name = ""
        if imported:
            path = filedialog.askopenfilename(parent=self.root, title="选择材料光学常数",
                                               filetypes=[("材料表", "*.csv *.tsv *.txt"), ("所有文件", "*.*")])
            if not path:
                return
            name = Path(path).stem
        fields = [("name", "材料名称", name, None)]
        if imported:
            fields += [("unit", "文件波长单位", "μm", ("μm", "nm")),
                       ("gap", "最大插值间隔 nm（0 为不限）", 0, None)]
        else:
            fields += [("n", "折射率 n", 1.5, None), ("k", "消光系数 k", 0, None)]

        def convert(v):
            if not v["name"] or v["name"] in self.materials:
                raise ValueError("请输入一个未使用的材料名称。")
            if imported:
                return v["name"], import_nk(path, v["unit"], float(v["gap"]))
            n, k = float(v["n"]), float(v["k"])
            if not np.isfinite([n, k]).all() or n <= 0 or k < 0:
                raise ValueError("n 须为正数，k 须为非负数。")
            return v["name"], dict(n=n, k=k)

        item = dialog(self.root, "导入色散数据" if imported else "添加常数材料", fields, convert)
        if item is not None:
            self.materials[item[0]] = item[1]
            self.changed()

    def replace_material(self):
        index = self.selected(self.material_tree)
        names = tuple(self.materials)
        old = names[index] if index is not None else names[0]
        after = dialog(self.root, "批量替换所选材料的引用", [
            ("new", f"将 {old} 替换为", old, names)
        ], lambda v: v["new"])
        if after is not None:
            for layer in self.layers:
                if layer["material"] == old:
                    layer["material"] = after
            for key in ("incident", "substrate"):
                if self.controls[key][0].get() == old:
                    self.controls[key][0].set(after)
            self.changed()

    def edit_goal(self, new=False):
        if self.busy:
            return
        index = self.selected(self.goal_tree)
        if index is None and not new:
            return
        goal = GOAL if new else self.goals[index]
        fields = (("metric", "指标", METRICS), ("direction", "方向", DIRECTIONS),
                  ("reduce", "波段统计", REDUCTIONS), ("weight", "权重", None),
                  ("start", "波长起点 nm", None), ("end", "波长终点 nm", None), ("target", "指定值 %", None))

        def convert(v):
            v.update({key: float(v[key]) for key in ("start", "end", "target", "weight")})
            lo, hi, target, weight = (v[key] for key in ("start", "end", "target", "weight"))
            if not np.isfinite([lo, hi, target, weight]).all() or not 0 < lo <= hi or not 0 <= target <= 100 or weight <= 0:
                raise ValueError("检查波长起止、正权重和 0–100% 指定值。")
            return v

        item = dialog(self.root, "编辑优化目标", [(key, label, goal[key], choices)
                                             for key, label, choices in fields], convert)
        if item is not None:
            if new:
                self.goals.append(item)
            else:
                self.goals[index] = item
            self.changed()

    def delete_goal(self):
        index = self.selected(self.goal_tree)
        if index is not None:
            del self.goals[index]
            self.changed()

    def config(self):
        return {"version": 1, "materials": deepcopy(self.materials), "layers": deepcopy(self.layers),
                "goals": deepcopy(self.goals), "settings": {k: pair[0].get() for k, pair in self.controls.items()},
                "mode": self.mode.get()}

    def save(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                            filetypes=[("TMM 项目", "*.json")])
        if path:
            try:
                Path(path).write_text(json.dumps(self.config(), ensure_ascii=False, indent=2, allow_nan=False),
                                      encoding="utf-8")
            except (OSError, ValueError) as exc:
                messagebox.showerror("无法保存项目", str(exc), parent=self.root)
            else:
                self.project.set(Path(path).stem)
                self.status.set("项目已保存，包含导入的材料数据。")


    def load(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("TMM 项目", "*.json")])
        if not path:
            return
        try:
            item = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            materials, layers, goals, settings = [item[k] for k in ("materials", "layers", "goals", "settings")]
            if item["version"] != 1 or not isinstance(materials, dict) or not materials:
                raise ValueError("项目格式无效。")
            if not all(isinstance(value, list) for value in (layers, goals)) or item["mode"] not in MODES:
                raise ValueError("膜层、目标或计算模式无效。")
            for material in materials.values():
                if "table" in material:
                    table = np.array(material["table"], dtype=float)
                    if table.ndim != 2 or table.shape[0] < 2 or table.shape[1] != 3:
                        raise ValueError("材料光学常数表无效。")
                    material["table"] = table.tolist()
                else:
                    material.update(n=float(material["n"]), k=float(material["k"]))
            for row in layers:
                if row["material"] not in materials or not isinstance(row["group"], str):
                    raise ValueError("膜层材料或变量组无效。")
                row.update({key: float(row[key]) for key in ("d", "lo", "hi")})
            for goal in goals:
                if goal["metric"] not in METRICS or goal["direction"] not in DIRECTIONS or goal["reduce"] not in REDUCTIONS:
                    raise ValueError("优化目标无效。")
                goal.update({key: float(goal[key]) for key in ("start", "end", "weight", "target")})
            if any(settings[k] not in materials for k in ("incident", "substrate")):
                raise ValueError("缺少入射介质或基底。")
            if settings["pol"] not in ("s", "p", "非偏振"):
                raise ValueError("偏振设置无效。")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            messagebox.showerror("无法打开项目", str(exc), parent=self.root)
            return
        self.materials, self.layers, self.goals = materials, layers, goals
        for key, (value, _) in self.controls.items():
            value.set(settings.get(key, SETTINGS[key][1]))
        self.mode.set(item["mode"])
        self.project.set(Path(path).stem)
        self.changed()

    def run(self):
        if self.busy:
            return
        item = self.config()
        item["selected"] = self.selected(self.layer_tree)
        self.busy = True
        self.cancel = Event()
        for button in self.buttons:
            button.state(["disabled"])
        self.stop.state(["!disabled"])
        self.status.set("计算中…")

        def worker():
            try:
                result = calculate(item, self.cancel, lambda a, b: self.messages.put(("progress", (a, b))))
            except Exception as exc:
                self.messages.put(("error", str(exc) or type(exc).__name__))
            else:
                self.messages.put(("result", result))

        Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "progress":
                    self.status.set(f"厚度优化 · 第 {value[0]} / {value[1]} 代")
                    continue
                self.busy = False
                for button in self.buttons:
                    button.state(["!disabled"])
                self.stop.state(["disabled"])
                if kind == "result":
                    self.render(value)
                    self.status.set("计算完成")
                else:
                    self.status.set(value)
                    if value != "计算已取消。":
                        messagebox.showerror("计算未完成", value, parent=self.root)
                self.export.state(["!disabled"] if self.result else ["disabled"])
                valid = self.design_matches_current_settings()
                self.apply.state(["!disabled"] if valid else ["disabled"])
        except Empty:
            pass
        self.root.after(80, self.poll)

    def render(self, result):
        self.result = result
        self.title.set(result["title"])
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.grid(color="#dce6ef", linewidth=0.7)
        ax.set_axisbelow(True)
        data = result["data"]
        if "interfaces" in result:
            ax.plot(data[:, 0], data[:, 1], color=COLORS[0])
            ax.set_ylabel("Relative field intensity")
            other = ax.twinx()
            other.plot(data[:, 0], data[:, 2], color=COLORS[2])
            other.set_ylabel("Absorption density (1/nm)", color=COLORS[2])
            for x in result["interfaces"][1:-1]:
                ax.axvline(x, color="#abc0d1", linewidth=0.6)
        elif len(data) == 1:
            ax.bar(METRICS, 100 * data[0, 1:], color=COLORS, width=0.45)
            ax.set(ylim=(0, 102), ylabel="Power (%)")
        else:
            for index, (metric, color) in enumerate(zip(METRICS, COLORS), 1):
                ax.plot(data[:, 0], data[:, index] * 100, color=color, linewidth=1.65, label=metric)
            for marker in result.get("markers", []):
                if data[0, 0] <= marker <= data[-1, 0]:
                    ax.axvline(marker, color="#778da5", linestyle=":", linewidth=0.85)
            ax.set(ylim=(-2, 102), ylabel="Power (%)")
            ax.legend(ncols=3)
        ax.set_xlabel(result["axis"])
        self.canvas.draw_idle()
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", "\n".join(result["notes"]))
        self.output.configure(state="disabled")

    def design_matches_current_settings(self):
        return (self.result and self.result.get("design") and self.layers == self.result["layers"]
                and self.materials == self.result["materials"] and self.goals == self.result["goals"]
                and self.result["settings"] == {k: v.get() for k, (v, _) in self.controls.items()})

    def apply_design(self):
        if self.design_matches_current_settings():
            for row, d in zip(self.layers, self.result["thickness"]):
                row["d"] = float(d)
            self.changed()
            self.status.set("已将优化厚度写入膜层表。")

    def export_data(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".csv",
                                            filetypes=[("曲线数据", "*.csv")])
        if path:
            try:
                with open(path, "w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(self.result["columns"])
                    writer.writerows(self.result["data"])
            except OSError as exc:
                messagebox.showerror("导出失败", str(exc), parent=self.root)
            else:
                self.status.set("已导出当前曲线 CSV。")


def calculate(item, cancel, progress):
    settings, mode, layers = item["settings"], item["mode"], item["layers"]

    def number(key):
        return float(settings[key])

    def count(key):
        return int(settings[key])

    stack = Stack(item["materials"], layers, settings["incident"], settings["substrate"],
                  number("angle"), settings["pol"])
    thickness = stack.thicknesses()
    notes = [f"{len(layers)} 层薄膜    {stack.incident} → {stack.substrate}    偏振 {stack.polarization}"]
    output = dict(title=mode, layers=layers, notes=notes)
    units = "nm"
    column, axis = "wavelength_nm", "Vacuum wavelength (nm)"
    if mode == "场分布":
        wavelength = number("single")
        data, interfaces = stack.prepare([wavelength]).depth(thickness, cancel)
        notes.append(f"{wavelength:g} nm · {stack.angle:g}° · 按入射电场振幅归一化")
        return dict(output, data=data, interfaces=interfaces, axis="Depth from first interface (nm)",
                    columns=["depth_nm", "E2_relative", "absorption_per_nm"])

    if mode == "角度扫描":
        x = interval(number("angle_lo"), number("angle_hi"), count("scan_points"), name="角度区间")
        wavelength = number("single")
        data = stack.prepare(np.full(len(x), wavelength), x).spectrum(thickness, cancel)
        column, axis, units = "angle_deg", "Angle of incidence (deg)", "°"
        notes.append(f"固定波长 {wavelength:g} nm")
    elif mode == "厚度扫描":
        index = item["selected"]
        if index is None:
            raise ValueError("请先在膜层页选择要扫描的一层。")
        group = layers[index]["group"]
        rows = [i for i, row in enumerate(layers) if row["group"] == group] if group else [index]
        x = interval(number("thick_lo"), number("thick_hi"), count("scan_points"), name="膜厚区间")
        if x[0] <= 0:
            raise ValueError("扫描厚度须大于零。")
        wavelength = number("single")
        prepared = stack.prepare([wavelength])
        values = []
        for d in x:
            thickness[rows] = d
            values.append(prepared.spectrum(thickness, cancel)[0])
        data = np.asarray(values)
        column, axis = "thickness_nm", "Thickness (nm)"
        notes.append(f"固定波长 {wavelength:g} nm · " + (f"变量组 {group}" if group else f"第 {index + 1} 层"))
    else:
        notes.append(f"入射角 {stack.angle:g}°")
        if mode == "单波长":
            x = np.array([number("single")])
        else:
            x = interval(number("start"), number("end"), count("points"))
        spectrum = stack.prepare(x)
        if mode == "厚度优化":
            samples, iterations = count("samples"), count("iterations")
            if samples < 2 or iterations < 1:
                raise ValueError("优化采样数至少为 2，迭代代数至少为 1。")
            goals = item["goals"]
            thickness, design, scores, converged = optimize(
                stack, goals, samples, iterations, settings["aggregate"], cancel, progress
            )
            notes.append("优化厚度    " + "    ".join(f"{name} = {d:.4f} nm" for name, d in design))
            if not converged:
                notes.append("已达迭代上限。显示本轮找到的最佳候选。")
            for goal, (value, _) in zip(goals, scores):
                notes.append(f'{goal["start"]:g}–{goal["end"]:g} nm · {goal["reduce"]} · {goal["metric"]} = {value:.4%}')
            output.update(design=design, thickness=thickness, settings=settings,
                          materials=item["materials"], goals=goals, markers=[(g["start"] + g["end"]) / 2 for g in goals if g["reduce"] == "中心点"])
        data = spectrum.spectrum(thickness, cancel)
        if mode != "单波长":
            for token in settings["report"].replace(",", " ").split():
                wavelength = float(token)
                try:
                    values = stack.prepare([wavelength]).spectrum(thickness, cancel)[0]
                except ValueError as exc:
                    notes.append(f"{wavelength:g} nm 查询跳过 · {exc}")
                else:
                    notes.append(f"{wavelength:g} nm    " + power_text(values))
    if len(x) == 1:
        notes.append(f"{x[0]:g} {units}    " + power_text(data[0]))
    else:
        peak = int(data[:, 0].argmax())
        notes.append(f"曲线采样点最大 R = {data[peak, 0]:.4%}，位于 {x[peak]:g} {units}")
    return dict(output, data=np.column_stack((x, data)), axis=axis, columns=[column, *METRICS])


def power_text(values):
    return "    ".join(f"{key} = {value:.4%}" for key, value in zip(METRICS, values))


def main():
    root = tk.Tk()
    root.option_add("*Font", "{Microsoft YaHei UI} 10")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background="#edf3fa", foreground="#182e48")
    style.configure("Title.TLabel", font=("Microsoft YaHei UI", 21, "bold"))
    style.configure("Section.TLabel", font=("Microsoft YaHei UI", 14, "bold"))
    style.configure("Muted.TLabel", foreground="#49617b")
    style.configure("TButton", padding=(7, 4))
    style.configure("Accent.TButton", background="#2268d3", foreground="white")
    style.map("Accent.TButton", background=[("disabled", "#8d9cb4"), ("active", "#154fae")])
    style.configure("Treeview", rowheight=25, fieldbackground="white", background="white")
    style.map("Treeview", background=[("selected", "#c9dffc")], foreground=[("selected", "#123255")])
    style.configure("Treeview.Heading", background="#deebf9", padding=3)
    style.configure("TNotebook.Tab", padding=(12, 7))
    style.map("TNotebook.Tab", background=[("selected", "white")])
    Workbench(root)
    root.mainloop()


if __name__ == "__main__":
    main()

