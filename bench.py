# -*- coding: utf-8 -*-
"""
bench.py —— 同框录像「进入/退出完成时刻」测量工具（命令行入口）

子命令
  quick      简化流程：视频 -> 手动框选 ROI -> 自动出报告（双击菜单用）
  calibrate  手填坐标生成 ROI（手动框选请用 pick）
  scan       全片扫描，缓存画面信号（约 3 分钟 / 4K 44s 素材）
  events     从缓存的信号提取事件（秒级，可反复调阈值）
  report     生成 Excel（轮次汇总 / 全部事件 / 人工对比）
  verify     生成“切换前-完成-之后”三联图，供目视核对
  compare    直接读取剪映草稿标记并与自动结果比对
  run        已有 cfg 时一条命令跑完 scan+events+report

示例
  # 1) 最简：拖入视频 + 手动框选，直接出结果
  python bench.py quick IMG_0843.MOV

  # 2) 单独手动标定
  python bench.py pick IMG_0843.MOV --save cfg.json

  # 3) 已有配置时一条命令出全部结果
  python bench.py run IMG_0843.MOV --cfg cfg.json --out out/0843

  # 4) 与剪映人工标记比对
  python bench.py compare IMG_0843.MOV --cfg cfg.json --draft "D:/JianyingPro Drafts/11月23日 (1)"
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchlib as bl

HERE = os.path.dirname(os.path.abspath(__file__))
JY_EXE_DEFAULT = os.path.join(HERE, "tools", "jy-draftc.exe")


# ---------------------------------------------------------------- helpers
def die(msg: str):
    print(f"[错误] {msg}", file=sys.stderr)
    raise SystemExit(1)


def safe_filename(name: str) -> str:
    """把用户输入的应用名变成可用文件名（去掉 Windows 非法字符）。"""
    s = "".join("_" if ch in '\\/:*?"<>|' else ch for ch in str(name or ""))
    return s.strip().strip(".")


def flush_console_input():
    """丢掉控制台里残留的按键/回车。

    粘贴路径时如果剪贴板带换行、或拖拽后多按了一次回车，残留的回车会替用户
    回答下一个问题（表现为“还没选就跳到下一步”）。提问前清一次，保证问题
    真的等人回答。
    """
    if os.name != "nt":
        return
    try:
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getwch()
    except Exception:
        pass


def cfg_save(path: str, rois: dict, labels: dict = None, extra: dict = None,
             icons: dict = None):
    data = dict(rois={k: list(v) for k, v in rois.items()}, labels=labels or {})
    if icons:
        data["icons"] = {k: list(v) for k, v in icons.items()}
    if extra:
        data.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"[cfg] 已保存 {path}")
    for k, v in rois.items():
        print(f"       {k}: {tuple(v)}  {labels.get(k, '') if labels else ''}")
    for k, v in (icons or {}).items():
        print(f"       图标框 {k}: {tuple(v)}")


def cfg_load(path: str):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    rois = {k: tuple(int(x) for x in v) for k, v in d.get("rois", {}).items()}
    return rois, d.get("labels", {}) or {}


def cfg_icons(path: str) -> dict:
    """读取配置里的“目标应用图标小框”（视频坐标，4 值矩形）。"""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for k, v in (d.get("icons") or {}).items():
        p = [int(float(x)) for x in v]
        if len(p) == 4:
            out[k] = (min(p[0], p[2]), min(p[1], p[3]), max(p[0], p[2]), max(p[1], p[3]))
    return out


def fmt_t(t: float, fps: float) -> str:
    f = int(round(t * fps))
    s = int(t)
    return f"{s // 60:02d}:{s % 60:02d}.{int(round((t - s) * 1000)):03d} (帧{f})"


# ---------------------------------------------------------------- calibrate
def cmd_calibrate(a):
    os.makedirs(a.out or ".", exist_ok=True)
    rois, labels = {}, {}

    if a.load:
        rois, labels = cfg_load(a.load)
        print(f"[cfg] 载入 {a.load}: {list(rois)}")
        if a.refine:
            print("[refine] 局部吸附中…")
            for k in list(rois):
                old = rois[k]
                if len(old) != 4:
                    print(f"  {k}: 四边形 ROI，跳过自动吸附")
                    continue
                rois[k] = bl.refine_box(a.video, old, search=a.search)
                d = max(abs(rois[k][i] - old[i]) for i in range(4))
                print(f"  {k}: {old} -> {rois[k]}  (最大位移 {d}px)"
                      + ("   ⚠ 位移较大，建议核对" if d > a.search * 0.8 else ""))

    manual = bl.parse_rois(a.roi or [])
    if manual:
        rois.update(manual)
        print(f"[roi] 手工坐标: {manual}")

    if not rois:
        die("还没有 ROI。可选：\n"
            "  ① python bench.py pick <video> --save cfg.json   # 手动框选/点四角（推荐）\n"
            "  ② python bench.py calibrate <video> --roi L=x0,y0,x1,y1 --save cfg.json")

    for item in a.label or []:
        if "=" in item:
            k, v = item.split("=", 1)
            labels[k.strip()] = v.strip()

    gp = bl.grid_image(a.video, os.path.join(a.out or ".", "grid.png"), rois=rois)
    print(f"[grid] 参考帧（含当前框）: {gp}")
    prevs = bl.roi_previews(a.video, rois, a.out or ".")
    for p in prevs:
        print(f"[preview] {p}  ← 请目视确认包含整块屏幕、四周留少量余量")

    if a.save:
        cfg_save(a.save, rois, labels)
    else:
        print("\n[提示] 加 --save cfg.json 可保存，后续视频用 --load cfg.json 复用")
    return rois, labels


# ---------------------------------------------------------------- pick (mouse ROI)
_PIL_FONTS = {}


def _put_cn(img, text: str, org, px: int = 20, color=(0, 255, 0)):
    """在 OpenCV 图上写中文（Pillow + 微软雅黑，带黑底，保证清楚）。"""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    font = _PIL_FONTS.get(px)
    if font is None:
        try:
            font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", px)
        except OSError:
            font = ImageFont.load_default()
        _PIL_FONTS[px] = font
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    x, y = int(org[0]), int(org[1])
    bb = d.textbbox((x, y), text, font=font)
    d.rectangle((bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4), fill=(0, 0, 0))
    d.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _pick_icon_rect(disp, scale, poly, key: str):
    """在参考帧上拖一个矩形 = 目标应用图标所在小区域。

    poly 是该设备的屏幕四角（视频坐标），用于校验框是否落在屏幕内。
    返回视频坐标 (x0,y0,x1,y1)；跳过/关窗返回 None。
    """
    import cv2

    pts, press = [], None
    win = f"框选目标应用图标[{key}]：拖矩形框住图标"
    warn = [""]

    def on_mouse(event, x, y, flags, param):
        nonlocal press
        if event == cv2.EVENT_LBUTTONDOWN:
            press = (int(x), int(y))
            pts[:] = []
        elif event == cv2.EVENT_MOUSEMOVE and press is not None:
            pts[:] = [[press[0], press[1]], [int(x), press[1]],
                      [int(x), int(y)], [press[0], int(y)]]
        elif event == cv2.EVENT_LBUTTONUP and press is not None:
            pts[:] = [[press[0], press[1]], [int(x), press[1]],
                      [int(x), int(y)], [press[0], int(y)]]
            press = None

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    confirmed = None
    while True:
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
        canvas = disp.copy()
        if poly is not None and len(poly) == 4:
            cv2.polylines(canvas, [np.array(poly * scale, np.int32).reshape(-1, 1, 2)],
                          True, (0, 255, 255), 1)
        if len(pts) == 4:
            cv2.polylines(canvas, [np.array(pts, np.int32).reshape(-1, 1, 2)],
                          True, (0, 255, 0), 2)
        _put_cn(canvas, f"{key}: 框住要打开的应用图标（别带进旁边的大图标）", (12, 12), 20, (0, 255, 255))
        if warn[0]:
            _put_cn(canvas, warn[0], (12, 44), 18, (0, 0, 255))
        _put_cn(canvas, "拖动=框矩形   回车=确认   S/ESC=跳过",
                (12, canvas.shape[0] - 40), 17, (0, 255, 0))
        cv2.imshow(win, canvas)
        wait = getattr(cv2, "waitKeyEx", cv2.waitKey)
        k = wait(20)
        if k == -1:
            continue
        if k in (13, 32) and len(pts) == 4:
            x0 = int(round(min(p[0] for p in pts) / scale))
            x1 = int(round(max(p[0] for p in pts) / scale))
            y0 = int(round(min(p[1] for p in pts) / scale))
            y1 = int(round(max(p[1] for p in pts) / scale))
            inside = True
            if poly is not None and len(poly) == 4:
                inside = all(cv2.pointPolygonTest(np.float32(poly), (float(x), float(y)), False) >= 0
                             for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
            if inside and x1 - x0 >= 8 and y1 - y0 >= 8:
                confirmed = (x0, y0, x1, y1)
                break
            warn[0] = "框不在该设备屏幕内（或太小），请重选"
        elif k in (27, ord('s'), ord('S')):
            break
        elif k in (ord('r'), ord('R')):
            pts.clear()
    try:
        cv2.destroyWindow(win)
    except cv2.error:
        pass
    return confirmed


def cmd_pick(a):
    """四角点选设备屏幕：点 4 个角 -> 拖动微调 -> 回车确认（自动透视校正）。"""
    try:
        import cv2
    except ImportError:
        die("需要 opencv-python（已随环境安装）")

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        die(f"无法打开视频：{a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idx, _ = bl.best_ref_frame(a.video)
    idx = max(0, min(total - 1, idx))

    def load(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            die("读不出参考帧")
        sk = bl.frame_skin_ratio(fr)
        s = min(1.0, 1280.0 / fr.shape[1], 760.0 / fr.shape[0])
        d = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s))) if s < 1 else fr
        return d, s, sk

    disp, scale, sk = load(idx)
    print("[pick] 拖动鼠标 = 直接框矩形（松手后可拖四角微调）；单击 = 依次点四个角。")
    print("       回车/空格=确认   退格/Delete=撤销一个角   右键点角=删该角   R=全部重选")
    print("       A/D 或 ←/→=换帧   ESC=结束")
    print(f"       参考帧 {idx}（肤色占比 {sk * 100:.1f}%）；手指挡住时按 D 换到干净的主屏帧。")

    rois, labels = {}, {}
    default_names = ["L", "R", "C", "D", "E"]
    cancelled = False
    i = 0
    while True:
        name = default_names[i] if i < len(default_names) else f"D{i + 1}"
        pts_disp, drag = [], None
        press = None            # 按下点：用于区分“点击”和“拖动”
        making_rect = False     # 拖动超过阈值后进入矩形模式

        def on_mouse(event, x, y, flags, param):
            nonlocal drag, press, making_rect
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(pts_disp) == 4:
                    # 已有四个角：按在角点附近则进入拖动微调
                    d = [np.hypot(x - p[0], y - p[1]) for p in pts_disp]
                    j = int(np.argmin(d))
                    if d[j] <= 18:
                        drag = j
                elif not pts_disp:
                    press = [int(x), int(y)]
                    making_rect = False
                else:
                    pts_disp.append([int(x), int(y)])
            elif event == cv2.EVENT_MOUSEMOVE:
                if drag is not None:
                    pts_disp[drag] = [int(x), int(y)]
                elif press is not None:
                    if not making_rect and np.hypot(x - press[0], y - press[1]) > 8:
                        making_rect = True
                    if making_rect:
                        pts_disp[:] = [[press[0], press[1]], [int(x), press[1]],
                                       [int(x), int(y)], [press[0], int(y)]]
            elif event == cv2.EVENT_LBUTTONUP:
                if making_rect and len(pts_disp) == 4:
                    # 矩形框按左上→右上→右下→左下排序，之后可继续拖角
                    pts_disp[:] = [[int(v) for v in p] for p in bl.order_quad(pts_disp)]
                elif press is not None and not making_rect and len(pts_disp) < 4:
                    pts_disp.append(press)
                press, drag, making_rect = None, None, False
            elif event == cv2.EVENT_RBUTTONDOWN and pts_disp:
                # 右键点角点 = 删掉该角（点错了可以补点）
                d = [np.hypot(x - p[0], y - p[1]) for p in pts_disp]
                j = int(np.argmin(d))
                if d[j] <= 18:
                    pts_disp.pop(j)

        win = f"第{i + 1}台[{name}]：点4角 -> 拖动微调 -> 回车确认"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, on_mouse)
        confirmed = None
        while True:
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    cancelled = True
                    break
            except cv2.error:
                cancelled = True
                break
            canvas = disp.copy()
            if len(pts_disp) >= 2:
                poly = np.array(pts_disp, np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [poly], len(pts_disp) == 4, (0, 255, 0), 2)
            for j, p in enumerate(pts_disp):
                cv2.circle(canvas, tuple(p), 6, (0, 255, 255), -1)
                cv2.putText(canvas, str(j + 1), (p[0] + 8, p[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            _put_cn(canvas, f"{name}  帧{idx}  肤色{sk * 100:.1f}%", (12, 12), 24, (255, 0, 255))
            if not pts_disp:
                _put_cn(canvas, "拖动=框矩形    单击=点四个角", (12, 50), 18, (0, 255, 0))
            _put_cn(canvas, "退格=撤销角  右键=删角  R=重选  回车=确认",
                    (12, canvas.shape[0] - 46), 17, (0, 255, 0))
            cv2.imshow(win, canvas)
            wait = getattr(cv2, "waitKeyEx", cv2.waitKey)
            k = wait(20)
            if k == -1:
                continue
            if k in (13, 32) and len(pts_disp) == 4:
                confirmed = list(pts_disp)
                break
            if k in (27,):
                break
            if k in (8, 3014656):
                # 退格/Delete：撤销最后点的一个角
                if pts_disp:
                    pts_disp.pop()
                drag = None
            elif k in (ord('r'), ord('R')):
                pts_disp.clear(); drag = None
            elif k in (ord('a'), ord('A'), 2424832):
                idx = max(0, idx - 10); disp, scale, sk = load(idx)
            elif k in (ord('d'), ord('D'), 2555904):
                idx = min(total - 1, idx + 10); disp, scale, sk = load(idx)
        if cancelled:
            try:
                cv2.destroyWindow(win)
            except cv2.error:
                pass
            break
        cv2.destroyWindow(win)
        if confirmed is None:
            if i == 0:
                die("没有框选任何设备（点满 4 个角后按回车才算确认）")
            break
        q = bl.order_quad(np.array(confirmed, np.float32) / scale)
        rois[name] = tuple(int(round(v)) for v in q.ravel())
        print(f"  {name}: {rois[name]}")
        i += 1
        n_target = getattr(a, "devices", 0) or 0
        if n_target and i >= n_target:
            break
        if not n_target:
            try:
                ans = input("  继续框选下一台设备? [回车=是 / n=结束]: ").strip().lower()
            except EOFError:
                ans = "n"   # 无标准输入（后台/脚本调用）时框完即存，不崩
            if ans in ("n", "no", "q"):
                break
    icons = {}
    if not cancelled and rois:
        want = getattr(a, "icons", None)
        if want is None:
            try:
                ans = input("是否为每台设备再框选“目标应用图标”小区域（点按设备可选）？[y/N] "
                            ).strip().lower()
            except EOFError:
                ans = "n"
            want = ans.startswith("y")
        if want:
            print("[pick] 接着框目标应用图标：拖一个矩形框住要打开的应用图标，回车确认；S/ESC 跳过。")
            print("       框只用于识别图标区域开始变化的时刻（≈手指按下），每个视频都要重框。")
            for key in list(rois):
                box = _pick_icon_rect(disp, scale, bl.roi_poly(rois[key]), key)
                if box:
                    icons[key] = box
                    print(f"  图标框 {key}: {box}")
                else:
                    print(f"  图标框 {key}: 已跳过（该设备仍用原来的肤色前沿识别起点）")
    cap.release()
    cv2.destroyAllWindows()
    if cancelled:
        print("[pick] 已关闭窗口，取消本次标定（未保存）。")
        return

    for item in a.label or []:
        if "=" in item:
            k, v = item.split("=", 1)
            labels[k.strip()] = v.strip()

    os.makedirs(a.out or ".", exist_ok=True)
    gp = bl.grid_image(a.video, os.path.join(a.out, "grid.png"), rois=rois, at=idx / fps)
    print(f"[grid] {gp}")
    for p in bl.roi_previews(a.video, rois, a.out, at=idx / fps):
        print(f"[preview] {p}")
    if a.save:
        cfg_save(a.save, rois, labels, icons=icons)
        print("[pick] 标定完成。今后机位不动就不用再标。")


# ---------------------------------------------------------------- pages
PAGE_NAMES = {1: "主页", 2: "加载页", 3: "应用页1", 4: "应用页2", 5: "应用页3",
              6: "应用页4", 7: "应用页5", 8: "应用页6", 9: "应用页7"}


def _page_frame(cap, cfg, key, idx):
    """读取并透视校正一帧，缩放到 640 宽。"""
    import cv2
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    if not ok:
        return None
    crop = bl.roi_crop(fr, cfg["rois"][key])
    if crop.size == 0:
        return None
    w = 640
    h = int(round(w * crop.shape[0] / crop.shape[1]))
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)


def cmd_pages(a):
    """关键页标记：逐帧步进，用数字键给当前帧标类别。"""
    try:
        import cv2
    except ImportError:
        die("需要 opencv-python（已随环境安装）")

    rois, _ = cfg_load(a.cfg)
    key = a.device or ("L" if "L" in rois else list(rois)[0])
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        die(f"无法打开视频：{a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idx = 0
    labels = []

    print("[pages] 1=主页  2=加载页  3~9=应用内容页（可重复标同一类，形成多个模板）")
    print("        A/D 或 ←/→=±10帧   W/S=±1帧   退格=撤销   R=清空   回车=保存   ESC=取消")

    win = "关键页标记：拖动进度条 | 1主页 2加载 3+应用页"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    total = max(1, total)
    req = {"idx": 0, "lock": False}

    def on_track(v):
        if not req["lock"]:
            req["idx"] = int(v)

    cv2.createTrackbar("进度", win, 0, total - 1, on_track)
    disp = _page_frame(cap, dict(rois=rois), key, idx)
    if disp is None:
        die("读不出画面")

    while True:
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
        if req["idx"] != idx:
            idx = max(0, min(total - 1, req["idx"]))
            nd = _page_frame(cap, dict(rois=rois), key, idx)
            if nd is not None:
                disp = nd
        canvas = disp.copy()
        cnt = {}
        for it in labels:
            cnt[it["cls"]] = cnt.get(it["cls"], 0) + 1
        summary = "  ".join(f"{PAGE_NAMES.get(k, k)}×{v}" for k, v in sorted(cnt.items())) or "尚未标记"
        _put_cn(canvas, f"帧 {idx}   {idx / fps:.2f}s   {bl._tc(idx / fps, fps)}", (12, 10), 24, (255, 0, 255))
        _put_cn(canvas, summary, (12, 44), 18, (0, 255, 255))
        _put_cn(canvas, "1主页 2加载 3+应用   A/D换帧  W/S单帧  退格撤销  R清空  回车保存",
                (12, canvas.shape[0] - 40), 16, (0, 255, 0))
        cv2.imshow(win, canvas)
        wait = getattr(cv2, "waitKeyEx", cv2.waitKey)
        k = wait(20)
        if k == -1:
            continue
        old_idx = idx
        if k in (13, 32):
            if not labels:
                print("[pages] 还没有任何标记，先按 1/2/3 标几帧")
                continue
            break
        if k == 27:
            labels = []
            break
        if k in (8, 3014656):
            if labels:
                labels.pop()
        elif k in (ord('r'), ord('R')):
            labels.clear()
        elif k in (ord('a'), ord('A'), 2424832):
            idx = max(0, idx - 10)
        elif k in (ord('d'), ord('D'), 2555904):
            idx = min(total - 1, idx + 10)
        elif k in (ord('w'), ord('W'), 2490368):
            idx = max(0, idx - 1)
        elif k in (ord('s'), ord('S'), 2621440):
            idx = min(total - 1, idx + 1)
        elif ord('1') <= k <= ord('9'):
            cls = int(chr(k))
            labels.append(dict(t=round(idx / fps, 4), cls=cls, frame=idx))
            print(f"  + {bl._tc(idx / fps, fps)}  {PAGE_NAMES[cls]}")
        if idx != old_idx:
            nd = _page_frame(cap, dict(rois=rois), key, idx)
            if nd is not None:
                disp = nd
            req["lock"] = True
            cv2.setTrackbarPos("进度", win, idx)
            req["lock"] = False
    cap.release()
    cv2.destroyWindow(win)
    if not labels:
        print("[pages] 已取消，未保存。")
        return
    out = a.out or os.path.join("work", f"pages_{os.path.splitext(os.path.basename(a.video))[0]}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(fps=round(fps, 4), device=key, classes=PAGE_NAMES, labels=labels),
                  f, ensure_ascii=False, indent=1)
    print(f"[pages] 已保存 {len(labels)} 个标记 -> {out}")


def cmd_pagerun(a):
    """关键页判定：扫描（如缺 32×32 通道）-> 分类 -> 报告。"""
    if not a.cfg:
        die("需要 --cfg（先用 pick 标定 ROI）")
    rois, labels = cfg_load(a.cfg)
    icons = cfg_icons(a.cfg)
    with open(a.labels, encoding="utf-8") as f:
        pages = json.load(f)
    sig = a.sig or os.path.join(a.out or ".", "sig.npz")
    need_scan = a.rescan or not os.path.exists(sig)
    if not need_scan:
        z = np.load(sig)
        key0 = pages.get("device") or ("L" if "L" in rois else list(rois)[0])
        need_scan = (f"desc32_{key0}" not in z.files or f"g96_{key0}" not in z.files
                     or any(f"iconc_{k}" not in z.files for k in icons))
    if need_scan:
        print("[pagerun] 缓存缺少 32×32 通道或图标框，先扫描（约 1~2 分钟）")
        os.makedirs(os.path.dirname(os.path.abspath(sig)) or ".", exist_ok=True)
        bl.scan(a.video, rois, sig, icons=icons)
    voice = bool(getattr(a, "voice", False))
    with_start = (not getattr(a, "no_start", False)) and not voice
    ev = bl.extract_events_by_pages(
        sig, pages, verbose=True, with_start=with_start,
        with_close_start=bool(getattr(a, "with_close_start", True)))
    if voice:
        print("[voice] 提取音轨并识别人声段…")
        x, sr = bl.extract_audio(a.video)
        segs = bl.detect_voice_segments(x, sr)
        print("[voice] 人声段（起-止, 峰值dB）:",
              [f"{s0:.2f}-{s1:.2f}({db:.0f})" for s0, s1, db in segs])
        for dev, rows in ev.items():
            bl.attach_voice_starts(rows, segs)
    z = np.load(sig)
    fps = float(z["fps"])
    out_dir = a.out or os.path.dirname(os.path.abspath(sig))
    if voice:
        # 现阶段约定：一个视频只测一次，结果直接打在命令行，不生成表格/事件文件。
        # 只输出真正配上语音命令的轮次（主屏动画等误判轮没有命令，不展示）。
        print("\n[voice] 响应时长 = 说完命令 → 应用打开完成")
        shown = 0
        for dev, rows in ev.items():
            enters = [e for e in rows if e["kind"].startswith("进入")
                      and e.get("start") is not None]
            for i, e in enumerate(enters, 1):
                se, oe = e["start"], e["t"]
                shown += 1
                print(f"  {dev} 第{i}次：说完 {se:.3f}s → 打开完成 {oe:.3f}s，"
                      f"响应 {round((oe - se) * 1000)}ms")
        if not shown:
            print("  [警告] 未识别到语音命令起点；各轮打开完成时刻：")
            for dev, rows in ev.items():
                for i, e in enumerate([r for r in rows if r["kind"].startswith("进入")], 1):
                    print(f"  {dev} 第{i}次：打开完成 {e['t']:.3f}s")
        return ev, fps
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "events.json"), "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=1)
    bl.dump_csv(ev, os.path.join(out_dir, "events.csv"))
    rep = os.path.join(out_dir, f"{safe_filename(getattr(a, 'app', ''))}.xlsx"
                      if safe_filename(getattr(a, "app", "")) else "报告.xlsx")
    try:
        bl.write_report(ev, fps, rep, labels=labels,
                        start_source=("voice" if voice else "tap"))
    except PermissionError:
        print(f"[警告] {rep} 正被占用（多半是 Excel 开着），请关闭后重跑；events.csv 已更新。")
        return ev, fps
    print(f"[pagerun] {rep}")
    for dev, rows in ev.items():
        ent = sum(1 for e in rows if e["kind"].startswith("进入"))
        line = f"  {dev}: {len(rows)} 事件（进入 {ent} / 退出 {len(rows) - ent}）"
        if with_start or voice:
            miss = sum(1 for e in rows if e["kind"].startswith("进入") and e.get("start") is None)
            line += f"，进入起始未识别 {miss}（需人工补）"
        print(line)
    return ev, fps


def cmd_pagesquick(a):
    """双击流程（关键页法）：逐个视频重复 框 ROI → 标记关键页 → 出报告。

    一个视频跑完后可以直接拖入下一个，不用关窗口重开；空回车不会退出（防止
    拖拽路径时残留的回车把窗口关掉），要退出请输入 q。
    """
    video = (a.video or "").strip().strip('"')
    while True:
        if not video:
            flush_console_input()
            try:
                video = input("请把视频文件拖到本窗口（或粘贴路径），然后按回车"
                              "（输入 q 回车退出）：").strip().strip('"')
            except EOFError:
                return
        if video.lower() in ("q", "quit", "exit"):
            print("已退出。")
            return
        if not video:
            continue
        if os.path.exists(video):
            _pagesquick_one(a, video)
        else:
            print(f"[错误] 找不到视频：{video}")
        flush_console_input()
        try:
            video = input("\n继续测下一个视频：拖入文件后按回车"
                          "（输入 q 回车退出）：").strip().strip('"')
        except EOFError:
            return


def _pagesquick_one(a, video):
    name = os.path.splitext(os.path.basename(video))[0]
    work = os.path.join(HERE, "work")
    os.makedirs(work, exist_ok=True)
    cfg = os.path.join(work, f"cfg_{name}.json")
    labels = os.path.join(work, f"pages_{name}.json")
    out = os.path.join(HERE, "out", name)
    sig = os.path.join(out, "sig.npz")

    n = 1                     # 目前一个视频只录一台设备，不再询问屏幕数
    mode = getattr(a, "mode", None)
    if mode not in ("tap", "voice"):
        flush_console_input()
        ans = input("测量类型：[1] 点按/滑动（现有）  [2] 语音命令（从说完命令算到应用打开） [1] ").strip()
        mode = "voice" if ans == "2" else "tap"
    voice = mode == "voice"

    print("=" * 62)
    print(f"视频：{video}")
    print(f"配置：{cfg}")
    print(f"输出：{'命令行结果（不生成表格）' if voice else out}")
    print("=" * 62)

    if os.path.exists(cfg):
        os.remove(cfg)
    with_start = False
    close_start = True
    app = ""
    if voice:
        print("  起点=你这句话说完的时刻（唤醒词不计入，取整句人声的末尾）。")
    else:
        # 打开动作都是点按图标，“点击→加载页/应用页”两个耗时都要它；
        # n 只影响关闭起点（边缘滑动返回时点按定位不到，关闭耗时留空）。
        with_start = True
        flush_console_input()
        app = safe_filename(input("测试的应用名称（用作报告文件名，直接回车=报告.xlsx）：").strip())
        flush_console_input()
        ans = input("关闭方式是点按返回键吗？[Y/n]\n"
                    "  这台设备靠屏幕边缘滑动返回、点按定位不到的，选 n：\n"
                    "  打开的两个耗时照常给，只有关闭耗时留空。 [Y] ").strip().lower()
        close_start = not ans.startswith("n")
        print("  框完屏幕 ROI 后，会再让你框“目标应用图标”小区域（每个视频重框，S=跳过）。")
    print("\n[1/3] 手动标定：拖动框选或点四个角，回车确认；关窗=取消。")
    cmd_pick(argparse.Namespace(video=video, save=cfg,
                                out=os.path.join(work, f"pick_{name}"),
                                label=None, devices=n, icons=with_start))
    if not os.path.exists(cfg):
        print("[pages] 已取消（未保存 ROI）。")
        return

    if os.path.exists(labels):
        os.remove(labels)
    print("\n[2/3] 标记关键页：拖动进度条定位，1=主页 2=加载页 3~9=应用内容页")
    print("       同一类可标多帧；回车保存，ESC 取消。")
    cmd_pages(argparse.Namespace(video=video, cfg=cfg, device=None, out=labels))
    if not os.path.exists(labels):
        print("[pages] 已取消（未保存关键页标记）。")
        return

    print("\n[3/3] 判定 + 输出结果…（首次会扫描，4K 约 1~3 分钟）" if voice
          else "\n[3/3] 判定 + 生成报告…（首次会扫描，4K 约 1~3 分钟）")
    cmd_pagerun(argparse.Namespace(video=video, cfg=cfg, labels=labels,
                                   sig=sig, rescan=False, out=out,
                                   no_start=not with_start, voice=voice,
                                   with_close_start=close_start, app=app))
    if voice:
        return
    print(f"\n完成：{os.path.join(out, f'{app}.xlsx' if app else '报告.xlsx')}")
    if hasattr(os, "startfile"):
        os.startfile(out)


# ---------------------------------------------------------------- grid
def cmd_grid(a):
    rois = {}
    if a.cfg and os.path.exists(a.cfg):
        rois, _ = cfg_load(a.cfg)
    rois.update(bl.parse_rois(a.roi or []))
    out = a.out or "grid.png"
    p = bl.grid_image(a.video, out, width=a.width, step=a.step, rois=rois or None, at=a.at)
    print(f"[grid] {p}")
    if rois:
        gp = bl.roi_previews(a.video, rois, os.path.dirname(os.path.abspath(p)))
        for x in gp:
            print(f"[preview] {x}")


# ---------------------------------------------------------------- scan
def cmd_scan(a):
    if not a.cfg or not os.path.exists(a.cfg):
        die("scan 需要 --cfg（先 calibrate --save cfg.json）")
    rois, labels = cfg_load(a.cfg)
    if a.out.lower().endswith(".npz"):
        sig = a.out
        os.makedirs(os.path.dirname(os.path.abspath(sig)) or ".", exist_ok=True)
    else:
        os.makedirs(a.out, exist_ok=True)
        sig = os.path.join(a.out, "sig.npz")
    for k in list(rois):
        if a.refine and len(rois[k]) == 4:
            rois[k] = bl.refine_box(a.video, rois[k], search=a.search)
    bl.scan(a.video, rois, sig, grid=a.grid, cell_w=a.cell_w, icons=cfg_icons(a.cfg))
    # 把本片实际使用的 ROI 记录下来
    with open(os.path.join(os.path.dirname(os.path.abspath(sig)), "rois_used.json"), "w",
              encoding="utf-8") as f:
        json.dump({k: list(v) for k, v in rois.items()}, f, ensure_ascii=False, indent=1)
    return sig


# ---------------------------------------------------------------- events
def cmd_events(a):
    p = dict(thr=a.thr, skin=a.skin, hi=a.hi, mincells=a.mincells, lo=a.lo, gap=a.gap, guard=a.guard)
    ev = bl.extract_events(a.npz, p, verbose=a.verbose)
    z = np.load(a.npz)
    fps = float(z["fps"])
    out_dir = os.path.dirname(os.path.abspath(a.json)) if a.json else os.path.dirname(os.path.abspath(a.npz))
    jp = a.json or os.path.join(os.path.dirname(os.path.abspath(a.npz)), "events.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=1)
    print(f"\n{'设备':<6}{'事件数':>6}{'进入':>6}{'退出':>6}   平均界面停留")
    for dev, rows in ev.items():
        ent = sum(1 for e in rows if e["kind"].startswith("进入"))
        ext = len(rows) - ent
        pairs = [r["dwell"] for r in bl.events_to_pairs(rows) if r["dwell"]]
        avg = f"{np.mean(pairs):.3f}s" if pairs else "-"
        print(f"{dev:<6}{len(rows):>6}{ent:>6}{ext:>6}   {avg}")
        if ent != ext:
            print(f"       ⚠ 进入/退出不成对，可能有漏检或多轮录制，请用 verify 核对")
    bl.dump_csv(ev, os.path.join(out_dir, "events.csv"))
    print(f"\n[events] {jp}\n[events] {os.path.join(out_dir, 'events.csv')}")
    return ev, fps


# ---------------------------------------------------------------- report
def cmd_report(a):
    z = np.load(a.npz)
    fps = float(z["fps"])
    ev = bl.extract_events(a.npz, dict(thr=a.thr, skin=a.skin, hi=a.hi, mincells=a.mincells,
                                       lo=a.lo, gap=a.gap, guard=a.guard))
    rois = json.loads(str(z["rois"][0]))
    labels = {}
    if a.cfg and os.path.exists(a.cfg):
        rois, labels = cfg_load(a.cfg)
    manual = None
    if a.draft:
        manual = _marks_from_draft(a)
        if manual:
            manual = align_manual(ev, manual)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.npz)), "报告.xlsx")
    if not out.lower().endswith(".xlsx"):
        os.makedirs(out, exist_ok=True)
        out = os.path.join(out, "报告.xlsx")
    bl.write_report(ev, fps, out, manual=manual, labels=labels)
    print(f"[report] {out}")
    if a.verify:
        rois2 = {k: tuple(v) for k, v in rois.items()}
        ps = bl.verify_images(a.video, ev, rois2, os.path.dirname(os.path.abspath(out)),
                              samples=a.verify_n)
        for p in ps:
            print(f"[verify] {p}")
    return ev, fps, out


def align_manual(events: dict, manual: dict) -> dict:
    """标记名与 L1/R1 形式不匹配时（如剪映默认"标记 02"），按时间顺序配对。"""
    for dev, rows in events.items():
        for i in range(1, len(rows) + 1):
            if f"{dev}{i}" in manual:
                return manual  # 命名匹配，原样使用
    ms = sorted(manual.items(), key=lambda kv: kv[1])
    flat = [(dev, i) for dev, rows in events.items() for i in range(1, len(rows) + 1)]
    if len(flat) != len(ms):
        print(f"[比对] ⚠ 自动 {len(flat)} 个事件 vs 人工 {len(ms)} 个标记，数量不一致，"
              f"按时间顺序就近配对（多出/缺失的请人工核对）")
    out = {}
    for (dev, i), (k, tm) in zip(flat, ms):
        out[f"{dev}{i}"] = tm
    return out


def _marks_from_draft(a):
    if not a.draft:
        return None
    base = a.out or "."
    if base.lower().endswith(".xlsx") or not os.path.isdir(base):
        base = os.path.dirname(os.path.abspath(base))
    dec = os.path.join(base, "_draft_dec")
    exe = a.jy
    if not os.path.exists(exe):
        die(f"找不到解密工具 {exe}，请用 --jy 指定路径")
    print(f"[draft] 解密中: {a.draft}")
    bl.decrypt_draft(a.draft, exe, dec, jy_dir=getattr(a, "jy_dir", None) or bl._jy_install_dir(exe))
    marks = bl.read_marks(dec)
    print(f"[draft] 读到 {len(marks)} 个标记: {', '.join(list(marks)[:8])}...")
    return marks


# ---------------------------------------------------------------- verify
def cmd_verify(a):
    z = np.load(a.npz)
    ev = bl.extract_events(a.npz, dict(thr=a.thr, skin=a.skin, hi=a.hi, mincells=a.mincells,
                                       lo=a.lo, gap=a.gap, guard=a.guard))
    rois = json.loads(str(z["rois"][0]))
    if a.cfg and os.path.exists(a.cfg):
        rois, _ = cfg_load(a.cfg)
    rois = {k: tuple(v) for k, v in rois.items()}
    outdir = a.out or os.path.dirname(os.path.abspath(a.npz))
    ps = bl.verify_images(a.video, ev, rois, outdir, samples=a.n, width=a.width)
    for p in ps:
        print(f"[verify] {p}")


# ---------------------------------------------------------------- compare
def cmd_compare(a):
    rois, labels = (cfg_load(a.cfg) if a.cfg else ({}, {}))
    out = a.out or "out_compare"
    os.makedirs(out, exist_ok=True)
    sig = os.path.join(out, "sig.npz")
    if not rois:
        die("compare 需要 --cfg（先用 calibrate 生成）")
    if a.refine:
        for k in list(rois):
            rois[k] = bl.refine_box(a.video, rois[k], search=a.search)
    bl.scan(a.video, rois, sig, grid=a.grid, cell_w=a.cell_w)
    ev = bl.extract_events(sig, dict(thr=a.thr, skin=a.skin, hi=a.hi, mincells=a.mincells,
                                     lo=a.lo, gap=a.gap, guard=a.guard), verbose=a.verbose)
    manual = _marks_from_draft(a)
    if manual:
        manual = align_manual(ev, manual)
    xlsx = os.path.join(out, "完成点对比.xlsx")
    z = np.load(sig)
    bl.write_report(ev, float(z["fps"]), xlsx, manual=manual, labels=labels)

    # 控制台摘要
    errs = []
    print(f"\n{'标记':>5}{'类型':>9}{'自动帧':>8}{'人工帧':>8}{'差(帧)':>8}{'差(ms)':>9}")
    for dev in ev:
        for i, e in enumerate(ev[dev], 1):
            key = f"{dev}{i}"
            if key not in manual:
                continue
            ta, tm = e["t"], manual[key]
            fa, fm = round(ta * 60), round(tm * 60)
            errs.append(fa - fm)
            print(f"{key:>5}{e['kind']:>9}{fa:>8}{fm:>8}{fa - fm:>+8}{(ta - tm) * 1000:>+9.1f}")
    if errs:
        e = np.array(errs, float)
        print(f"\n样本 {len(e)}  均值 {e.mean():+.2f}帧  中位数 {np.median(e):+.1f}帧  "
              f"±1帧 {int((np.abs(e) <= 1).sum())}/{len(e)}  ±2帧 {int((np.abs(e) <= 2).sum())}/{len(e)}")
    print(f"[report] {xlsx}")


# ---------------------------------------------------------------- run
def cmd_run(a):
    out = a.out or "out"
    os.makedirs(out, exist_ok=True)
    if not (a.cfg and os.path.exists(a.cfg)):
        die("run 需要 --cfg（先手动标定：python bench.py pick <video> --save cfg.json）")
    rois, labels = cfg_load(a.cfg)
    print(f"[cfg] {a.cfg} -> {list(rois)}")
    if a.refine:
        for k in list(rois):
            if len(rois[k]) == 4:
                rois[k] = bl.refine_box(a.video, rois[k], search=a.search)
    sig = os.path.join(out, "sig.npz")
    bl.scan(a.video, rois, sig, grid=a.grid, cell_w=a.cell_w)
    ev = bl.extract_events(sig, dict(thr=a.thr, skin=a.skin, hi=a.hi, mincells=a.mincells,
                                     lo=a.lo, gap=a.gap, guard=a.guard), verbose=a.verbose)
    z = np.load(sig)
    fps = float(z["fps"])
    bl.dump_csv(ev, os.path.join(out, "events.csv"))
    manual = _marks_from_draft(argparse.Namespace(draft=a.draft, jy=a.jy, out=out)) if a.draft else None
    if manual:
        manual = align_manual(ev, manual)
    xlsx = os.path.join(out, "报告.xlsx")
    bl.write_report(ev, fps, xlsx, manual=manual, labels=labels)
    print(f"\n[report] {xlsx}")
    if a.verify:
        ps = bl.verify_images(a.video, ev, {k: tuple(v) for k, v in rois.items()}, out, samples=a.verify_n)
        for p in ps:
            print(f"[verify] {p}")
    for dev, rows in ev.items():
        ent = sum(1 for e in rows if e["kind"].startswith("进入"))
        print(f"  {dev}: {len(rows)} 事件（进入{ent}/退出{len(rows) - ent}）")


# ---------------------------------------------------------------- quick
def cmd_quick(a):
    """简化流程：视频 -> 手动框选 ROI -> 自动扫描/出报告（双击菜单用）。"""
    video = (a.video or "").strip().strip('"')
    if not video:
        video = input("请把视频文件拖到本窗口（或粘贴路径），然后按回车：").strip().strip('"')
    if not video or not os.path.exists(video):
        die(f"找不到视频：{video}")

    name = os.path.splitext(os.path.basename(video))[0]
    work = os.path.join(HERE, "work")
    os.makedirs(work, exist_ok=True)
    cfg = os.path.join(work, f"cfg_{name}.json")
    out = os.path.join(HERE, "out", name)
    print("=" * 62)
    print(f"视频：{video}")
    print(f"配置：{cfg}")
    print(f"输出：{out}")
    print("=" * 62)

    if os.path.exists(cfg):
        os.remove(cfg)
    n = input("本视频需要标定几块屏幕？[1] ").strip()
    n = int(n) if n.isdigit() and 1 <= int(n) <= 5 else 1
    print("\n[1/2] 手动标定：拖动框选或点四个角，回车确认；关窗=取消。")
    cmd_pick(argparse.Namespace(video=video, save=cfg,
                                out=os.path.join(work, f"pick_{name}"),
                                label=None, devices=n, icons=False))
    if not os.path.exists(cfg):
        print("[quick] 已取消（未保存 ROI）。")
        return

    print("\n[2/2] 扫描 + 事件提取 + 生成报告…（4K 视频约 1~3 分钟）")
    ra = argparse.Namespace(
        video=video, cfg=cfg, out=out, refine=False, search=40,
        grid=bl.DEFAULTS["grid"], cell_w=bl.DEFAULTS["cell_w"],
        thr=bl.DEFAULTS["thr"], skin=bl.DEFAULTS["skin"],
        hi=0.15, mincells=9, lo=0.04,  # 现有素材验证过的检出参数（默认值会只检出约一半轮次）
        gap=bl.DEFAULTS["gap"], guard=bl.DEFAULTS["guard"],
        verify=True, verify_n=3, draft=None, jy=JY_EXE_DEFAULT, verbose=False)
    cmd_run(ra)
    print(f"\n完成：{os.path.join(out, '报告.xlsx')}")
    if hasattr(os, "startfile"):
        os.startfile(out)


# ---------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(
        description="同框录像「进入/退出完成时刻」测量工具",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, need_video=True):
        if need_video:
            p.add_argument("video", help="录像文件")
        p.add_argument("--cfg", help="ROI 配置文件（由 calibrate --save 生成）")
        p.add_argument("--refine", action="store_true", help="对已有 ROI 做局部吸附（机位小漂移时用）")
        p.add_argument("--search", type=int, default=40, help="局部吸附搜索半径(px)，默认 40")
        p.add_argument("--grid", type=int, default=bl.DEFAULTS["grid"])
        p.add_argument("--cell-w", type=int, default=bl.DEFAULTS["cell_w"])
        p.add_argument("--thr", type=float, default=bl.DEFAULTS["thr"], help="单格灰度差阈值")
        p.add_argument("--skin", type=float, default=bl.DEFAULTS["skin"], help="肤色遮挡比例阈值")
        p.add_argument("--hi", type=float, default=bl.DEFAULTS["hi"], help="触发：变化格占比")
        p.add_argument("--mincells", type=int, default=bl.DEFAULTS["mincells"])
        p.add_argument("--lo", type=float, default=bl.DEFAULTS["lo"], help="收尾：变化格占比")
        p.add_argument("--gap", type=int, default=bl.DEFAULTS["gap"])
        p.add_argument("--guard", type=float, default=bl.DEFAULTS["guard"])
        p.add_argument("--verbose", action="store_true")

    p0 = sub.add_parser("grid", help="导出带坐标网格的参考帧（标定/核对坐标用）")
    p0.add_argument("video")
    p0.add_argument("--cfg", help="已有的 ROI 配置（会画在图上）")
    p0.add_argument("--roi", action="append", help="临时框 L=x0,y0,x1,y1 或 L=x1,y1,x2,y2,x3,y3,x4,y4（可多次）")
    p0.add_argument("--width", type=int, default=1440)
    p0.add_argument("--step", type=int, default=200, help="网格步长(px，原图坐标)")
    p0.add_argument("--at", type=float, default=0.5, help="取第几秒的帧")
    p0.add_argument("--out", default="grid.png")

    p0b = sub.add_parser("pick", help="点四个角框选设备屏幕（透视校正，推荐）")
    p0b.add_argument("video")
    p0b.add_argument("--save", required=True, help="保存配置到文件")
    p0b.add_argument("--out", "--outdir", dest="out", default="out", help="输出目录")
    p0b.add_argument("--label", action="append", help='设备名称 L=竞品（可多次）')
    p0b.add_argument("--devices", type=int, default=0,
                     help="标定几台设备后自动结束；0=每台之后询问")

    p0b = sub.add_parser("quick", help="简化流程：视频 -> 手动框选 -> 自动出报告")
    p0b.add_argument("video", nargs="?", help="视频路径；省略则提示拖入/粘贴")

    p1 = sub.add_parser("calibrate", help="按给定坐标生成 ROI 配置（手动框选请用 pick）")
    p1.add_argument("video")
    p1.add_argument("--roi", action="append", help='直接给坐标 L=x0,y0,x1,y1 或 8 个角点坐标（可多次）')
    p1.add_argument("--load", help="载入已有配置")
    p1.add_argument("--refine", action="store_true")
    p1.add_argument("--search", type=int, default=40)
    p1.add_argument("--label", action="append", help='设备名称 L=竞品（可多次）')
    p1.add_argument("--save", help="保存配置到文件")
    p1.add_argument("--out", "--outdir", dest="out", default="out", help="输出目录")

    p2 = sub.add_parser("scan", help="全片扫描（缓存信号，约 3 分钟/4K 45s）")
    common(p2)
    p2.add_argument("out", help="输出目录或 .npz 路径")

    p3 = sub.add_parser("events", help="从缓存信号提取事件")
    common(p3, need_video=False)
    p3.add_argument("npz")
    p3.add_argument("--json", help="事件 JSON 输出路径")

    p4 = sub.add_parser("report", help="生成 Excel 报告")
    common(p4)
    p4.add_argument("npz")
    p4.add_argument("--draft", help="剪映草稿目录（读取人工标记做对比）")
    p4.add_argument("--jy", default=JY_EXE_DEFAULT, help="jy-draftc 解密程序路径")
    p4.add_argument("--verify", action="store_true", help="同时生成核对图")
    p4.add_argument("--verify-n", type=int, default=3)
    p4.add_argument("--out", help="输出 xlsx 或目录")

    p5 = sub.add_parser("verify", help="生成核对三联图")
    common(p5)
    p5.add_argument("npz")
    p5.add_argument("-n", type=int, default=3, help="每台设备抽几个事件")
    p5.add_argument("--width", type=int, default=300)
    p5.add_argument("--out", help="输出目录")

    p6 = sub.add_parser("compare", help="与剪映人工标记比对（一步到位）")
    common(p6)
    p6.add_argument("--draft", required=True, help="剪映草稿目录")
    p6.add_argument("--jy", default=JY_EXE_DEFAULT)
    p6.add_argument("--label", action="append")
    p6.add_argument("--out", default="out_compare")

    p7 = sub.add_parser("run", help="一条命令：扫描+提事件+出报告（需已有 cfg）")
    common(p7)
    p7.add_argument("--draft", help="剪映草稿目录（可选，用于人工对比）")
    p7.add_argument("--jy", default=JY_EXE_DEFAULT)
    p7.add_argument("--verify", action="store_true")
    p7.add_argument("--verify-n", type=int, default=3)
    p7.add_argument("--out", default="out")

    p8 = sub.add_parser("pages", help="关键页标记（逐帧步进，数字键标主页/加载页/应用页）")
    p8.add_argument("video")
    p8.add_argument("--cfg", required=True, help="ROI 配置（pick 生成）")
    p8.add_argument("--device", help="设备键，默认 L")
    p8.add_argument("--out", help="标记 JSON 输出路径（默认 work/pages_<视频名>.json）")

    p9 = sub.add_parser("pagerun", help="关键页判定：分类 + 出报告（需 pages 标记）")
    common(p9)
    p9.add_argument("--labels", required=True, help="pages 生成的标记 JSON")
    p9.add_argument("--sig", help="已有的 sig.npz；缺 32×32 通道会自动重扫")
    p9.add_argument("--rescan", action="store_true", help="强制重扫")
    p9.add_argument("--no-start", action="store_true",
                    help="不自动识别打开/关闭的起始时间（返回是从屏幕边缘滑动的设备用）")
    p9.add_argument("--voice", action="store_true",
                    help="语音命令模式：从音轨识别“说完命令”的时刻作为进入起始")
    p9.add_argument("--out", default="out")

    p10 = sub.add_parser("pagesquick", help="双击流程（关键页法）：框 ROI → 标关键页 → 出报告")
    p10.add_argument("video", nargs="?", help="视频路径；省略则提示拖入/粘贴")
    p10.add_argument("--mode", choices=("tap", "voice"),
                     help="测量类型；省略则交互询问。tap=手指点击，voice=语音命令")
    return ap


def main():
    a = build_parser().parse_args()
    {"calibrate": cmd_calibrate, "grid": cmd_grid, "pick": cmd_pick, "quick": cmd_quick,
     "scan": cmd_scan, "events": cmd_events, "report": cmd_report, "verify": cmd_verify,
     "compare": cmd_compare, "run": cmd_run, "pages": cmd_pages, "pagerun": cmd_pagerun,
     "pagesquick": cmd_pagesquick}[a.cmd](a)


if __name__ == "__main__":
    main()
