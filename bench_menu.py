# -*- coding: utf-8 -*-
"""
bench_menu.py —— 双击「测速工具.cmd」打开的交互式菜单

设计原则：
  - 不需要记任何命令行参数：选数字 → 按提示输入（文件可直接拖进窗口）→ 回车
  - 记住上次用的视频 / 配置 / 输出目录（存本目录 last_session.json），回车即复用
  - 实际执行仍调用 bench.py 的子命令，逻辑与命令行完全一致
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "last_session.json")
BENCH = os.path.join(HERE, "bench.py")


# ---------------------------------------------------------------- 基础工具
def load_state() -> dict:
    try:
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(st: dict) -> None:
    try:
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


def clean(s: str) -> str:
    """去掉拖拽文件带进来的引号和首尾空白。"""
    return s.strip().strip('"').strip("'")


def ask(prompt: str, default: str = "", required: bool = True,
        must_exist: bool = False) -> str:
    hint = f"（回车={default}）" if default else ("（回车=跳过）" if not required else "")
    while True:
        s = clean(input(f"{prompt}{hint}: "))
        if not s:
            s = default
        if not s:
            if required:
                print("  ✗ 不能为空。可直接把文件从资源管理器拖进本窗口。")
                continue
            return ""
        if must_exist and not os.path.exists(s):
            print(f"  ✗ 路径不存在：{s}")
            continue
        return s


def ask_yes(prompt: str, default: bool = True) -> bool:
    d = "Y" if default else "N"
    s = clean(input(f"{prompt} [Y/N，回车={d}]: ")).upper() or d
    return s.startswith("Y")


def run_bench(args: list) -> bool:
    """调用 bench.py 子命令，实时透传输出。"""
    cmd = [sys.executable, BENCH] + args
    print("\n" + "-" * 66)
    print("执行:", " ".join(args[:2]), "…")
    print("-" * 66, flush=True)
    try:
        r = subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n[中断] 已取消")
        return False
    if r.returncode != 0:
        print(f"\n✗ 运行失败（返回码 {r.returncode}）。上方日志里通常有 [错误] 开头的原因。")
        return False
    return True


def open_path(p: str) -> None:
    try:
        if os.path.isdir(p):
            os.startfile(p)
        elif os.path.isfile(p):
            os.startfile(p)
    except Exception:
        pass


# ---------------------------------------------------------------- 各菜单项
def menu_run(st: dict) -> None:
    print("\n【完整跑一条视频】扫描 → 提取事件 → Excel 报告")
    video = ask("视频文件（可直接拖进来）", st.get("video", ""), must_exist=True)
    st["video"] = video

    cfg = ask("ROI 配置文件", st.get("cfg", ""), required=False)
    if cfg and not os.path.exists(cfg):
        print(f"  ✗ 配置不存在：{cfg}，请先选菜单 2 标定")
        return
    if not cfg:
        if not ask_yes("  还没有配置文件，现在标定一次？"):
            print("  已取消。请先选菜单 2。")
            return
        if not do_calibrate(st, video):
            return
        cfg = st.get("cfg")
    st["cfg"] = cfg

    name = os.path.splitext(os.path.basename(video))[0]
    out = ask("输出目录", st.get("out") or os.path.join("out", name), required=False) \
        or os.path.join("out", name)
    st["out"] = out

    draft = ask("剪映草稿目录（人工标记对比，可选）", st.get("draft", ""), required=False)
    st["draft"] = draft

    args = ["run", video, "--cfg", cfg, "--out", out, "--verify"]
    if draft:
        args += ["--draft", draft]
    if not run_bench(args):
        return

    print("\n" + "=" * 66)
    print("完成！产出见：", os.path.abspath(out))
    print("  报告.xlsx      ← 交付用（轮次汇总 / 全部事件 / 人工对比 / 说明）")
    print("  events.csv     ← 逐事件明细")
    print("  verify_*.png   ← 目视核对图（先看这个确认没漏检/误检）")
    print("=" * 66)
    if ask_yes("现在打开输出文件夹？"):
        open_path(os.path.abspath(out))


def menu_pages(st: dict) -> None:
    print("\n【关键页判定】先人工标记关键页（主页/加载页/应用页），再判定进入/退出")
    video = ask("视频文件（可直接拖进来）", st.get("video", ""), must_exist=True)
    st["video"] = video

    cfg = ask("ROI 配置文件", st.get("cfg", ""), required=False)
    if cfg and not os.path.exists(cfg):
        print(f"  ✗ 配置不存在：{cfg}，请先选菜单 2 标定")
        return
    if not cfg:
        if not ask_yes("  还没有配置文件，现在标定一次？"):
            print("  已取消。请先选菜单 2。")
            return
        if not do_calibrate(st, video):
            return
        cfg = st.get("cfg")
    st["cfg"] = cfg

    name = os.path.splitext(os.path.basename(video))[0]
    labels_path = os.path.join("work", f"pages_{name}.json")
    print("\n  标记窗口：拖动进度条到关键页，按 1=主页、2=加载页、3~9=应用内容页。")
    print("  同一类可以标多帧（形成多个模板）；回车保存，ESC 取消。")
    if not run_bench(["pages", video, "--cfg", cfg, "--out", labels_path]):
        return
    if not os.path.exists(labels_path):
        print("  已取消标记（未保存）。")
        return

    out = os.path.join("out", name)
    sig = os.path.join("out", name, "sig.npz")
    auto_start = ask_yes("  是否自动识别打开/关闭的起始时间（按手指点击）？\n"
                         "  提示：返回方式是从屏幕边缘滑动、不是点按返回键的设备请选 N",
                         default=True)
    args = ["pagerun", video, "--cfg", cfg, "--labels", labels_path,
            "--sig", sig, "--out", out]
    if not auto_start:
        args.append("--no-start")
    if not run_bench(args):
        return
    print("\n" + "=" * 66)
    print("完成！产出见：", os.path.abspath(out))
    print("  报告.xlsx   ← 轮次汇总 / 全部事件")
    print("  events.csv  ← 逐事件明细")
    print("  标记文件：", os.path.abspath(labels_path))
    print("=" * 66)
    if ask_yes("现在打开输出文件夹？"):
        open_path(os.path.abspath(out))


def do_calibrate(st: dict, video: str) -> bool:
    """标定流程：始终弹出画面手动点选（不再自动搜索 ROI）。"""
    work = os.path.join(HERE, "work")
    os.makedirs(work, exist_ok=True)
    cfg_path = os.path.join(work, "cfg.json")
    st["cfg"] = cfg_path
    st["video"] = video

    print("\n  标定：弹出参考帧后，拖动鼠标框矩形（松手可拖四角微调），")
    print("        或单击依次点四个角；回车确认，直接关窗=取消。")
    print("        A/D 或 ←/→ 可换帧，避开手指遮挡。")
    labels = ask("  设备名称，按框选顺序，如 竞品,自家", "竞品,自家", required=False)
    args = ["pick", video, "--save", cfg_path, "--out", work]
    if labels:
        names = [x.strip() for x in labels.split(",") if x.strip()]
        keys = ["L", "R", "C", "D", "E"][:len(names)]
        for k, v in zip(keys, names):
            args += ["--label", f"{k}={v}"]
    before = os.path.getmtime(cfg_path) if os.path.exists(cfg_path) else None
    if not run_bench(args):
        return False
    after = os.path.getmtime(cfg_path) if os.path.exists(cfg_path) else None
    if after is None or after == before:
        print("  已取消标定（窗口被关闭，未保存配置）。")
        return False
    gp = os.path.join(work, "grid.png")
    if os.path.exists(gp):
        open_path(gp)
    ok = ask_yes("框位置正确，保存并返回？", default=True)
    if ok:
        save_state(st)
        print(f"  [cfg] 已保存 {cfg_path}，以后直接回车复用")
    return ok


def menu_check(st: dict) -> None:
    print("\n【核对配置】导出网格图 + 每台设备的 ROI 截图")
    video = ask("视频文件", st.get("video", ""), must_exist=True)
    st["video"] = video
    cfg = ask("ROI 配置文件", st.get("cfg", ""), must_exist=True)
    st["cfg"] = cfg
    work = os.path.join(HERE, "work")
    os.makedirs(work, exist_ok=True)
    if not run_bench(["grid", video, "--cfg", cfg, "--out", os.path.join(work, "check_grid.png")]):
        return
    for f in ("check_grid.png", "roi_L.png", "roi_R.png"):
        p = os.path.join(work, f)
        if os.path.exists(p):
            open_path(p)


def menu_compare(st: dict) -> None:
    print("\n【与剪映人工标记比对】扫描 + 解密草稿读标记 + 误差表")
    video = ask("视频文件", st.get("video", ""), must_exist=True)
    st["video"] = video
    cfg = ask("ROI 配置文件", st.get("cfg", ""), must_exist=True)
    st["cfg"] = cfg
    draft = ask("剪映草稿目录（如 D:\\JianyingPro Drafts\\11月23日 (1）",
                st.get("draft", ""), must_exist=True)
    st["draft"] = draft
    name = os.path.splitext(os.path.basename(video))[0]
    out = os.path.join("out", f"{name}_对比")
    if not run_bench(["compare", video, "--cfg", cfg, "--draft", draft, "--out", out]):
        return
    print("\n完成！误差表在：", os.path.abspath(os.path.join(out, "完成点对比.xlsx")))
    if ask_yes("现在打开？"):
        open_path(os.path.abspath(os.path.join(out, "完成点对比.xlsx")))


def menu_help() -> None:
    print("""
──────────────────────────────────────────────────────────────
快速上手（三句话版）
  1. 换了机位 → 菜单 2 标定一次（生成 work\\cfg.json）
  2. 每条录像 → 菜单 1，把视频拖进来回车，等 3 分钟左右出报告
  3. 想和剪映人工标记比 → 菜单 4

关键页判定（菜单 5，或双击「关键页测速.cmd」）
  流程：框 ROI → 拖动进度条定位 → 按 1=主页、2=加载页、3~9=应用内容页
  要点：应用内容页一定要标（每类可标多帧）；没标的内容页只能靠“离开主页”兜底，
        轮次不会漏，但那次的“进入完成”会偏早（约等于加载页起点）。

结果怎么看
  报告.xlsx「轮次汇总」：每轮的进入完成 / 退出完成 / 停留时长。
  「全部事件」里进入、退出数量应相等；不等 = 有漏检，先看 verify_*.png。
  建议报中位数和 p90，不要只报均值。

常见问题
  · 结果错乱（事件出现在奇怪时间）→ ROI 偏了，用菜单 3 核对、菜单 2 重标
  · 提示进入/退出不成对 → 手挡住屏幕了；点完立刻把手移出画面
  · 换了机位但只挪了一点 → 菜单 1 里工具会自动微调（≤10px）；挪得多就重标
  · 扫描慢 → 4K 逐帧解码是瓶颈，约 15fps，属正常；调阈值重算只要几秒

拍摄规范（决定成败）
  4K 60fps；锁定曝光对焦；点完立刻把手移出画面；每段开头留 2 秒静止。
详细说明见 README.md。
──────────────────────────────────────────────────────────────""")


# ---------------------------------------------------------------- 主循环
MENU = """
════════════════════════════════════════════════════════════
  应用开启/退出 响应时间测量工具
════════════════════════════════════════════════════════════
  1. 完整跑一条视频（旧自动法：扫描 → 事件 → Excel 报告）
  2. 标定 / 更新设备屏幕位置（生成 cfg.json）
  3. 核对当前配置（网格图 + ROI 截图）
  4. 与剪映人工标记比对
  5. 关键页判定（先标关键页，再判定 → Excel 报告）
  6. 使用说明 / 常见问题
  0. 退出
────────────────────────────────────────────────────────────"""


def main() -> None:
    st = load_state()
    if st.get("cfg"):
        print(f"[提示] 已记住上次配置：{st['cfg']}（菜单里回车即可复用）")
    while True:
        print(MENU)
        try:
            c = clean(input("请选择: "))
        except (KeyboardInterrupt, EOFError):
            print("\n再见")
            break
        if c == "1":
            menu_run(st)
        elif c == "2":
            video = ask("视频文件（可直接拖进来）", st.get("video", ""), must_exist=True)
            do_calibrate(st, video)
        elif c == "3":
            if not st.get("cfg"):
                print("  还没有配置，先选菜单 2 标定")
                continue
            menu_check(st)
        elif c == "4":
            if not st.get("cfg"):
                print("  还没有配置，先选菜单 2 标定")
                continue
            menu_compare(st)
        elif c == "5":
            if not st.get("cfg"):
                print("  还没有配置，先选菜单 2 标定")
                continue
            menu_pages(st)
        elif c == "6":
            menu_help()
        elif c in ("0", "q", "Q"):
            print("再见")
            break
        elif c == "":
            continue
        else:
            print("  无效选项，请输入 0~6")
        save_state(st)


if __name__ == "__main__":
    main()
