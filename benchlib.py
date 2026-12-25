# -*- coding: utf-8 -*-
"""
benchlib —— 双机/多机同框录像的“进入/退出完成时刻”自动检测核心库

设计目标：
  1) 机位固定、多台设备同框，一台设备一个 ROI
  2) 只自动判定“完成”时刻（画面稳定在目标界面的第一帧），
     “开始”时刻由人工标记（涉及手部动作，机器不可靠）
  3) 全流程可批量、可复算（扫描结果缓存为 npz，调阈值不用重新解码）

核心算法（已在 4K 双机素材上验证，与人工标记中位数差 1 帧）：
  - 每台设备裁剪 ROI，降采样为 GRID×GRID 网格，逐格求灰度均值
  - 相邻帧逐格差分，得到“变化格占比 r”
  - YCrCb 肤色掩膜：被手遮住的格子不计入判定
  - 滞回分段：r>=hi 或 变化格数>=mincells 触发；连续 gap 帧低于 lo 结束
  - 完成时刻 = 首个“连续 6 帧、所有可见格帧间差都 <8”的帧；幅度低于 8 的
    拖尾动画（跑马灯/呼吸灯）不计入，找不到时回退“最后一个变化帧+1”
  - 用画面描述子（8×8 中位数）判定事件方向：以“运行时 home 参考”为基准，
    事件后画面离 home 变远 = 进入、变近 = 退出；参考帧在每次退出后更新，
    以适应 home 画面漂移与多个不同应用（应用内动画前后同屏，被判为噪声丢弃）
  - 事件级一致性校验（不看时长）：进入后的画面必须留到下一次退出前、且起点
    在主屏；退出后的画面必须回到主屏、且起点已离开主屏。用于剔除主屏翻页/
    图标轮换造成的假进入（这类“进入”会在退出前变回主屏）
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# 默认参数（已验证，一般不需要改）
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    grid=8,          # 网格边长
    cell_w=48,       # 每格降采样宽度（像素）
    thr=10.0,        # 单格灰度差阈值（0~255）
    skin=0.30,       # 单格肤色占比超过该值视为被手遮挡
    hi=0.22,         # 触发：变化格占比
    mincells=12,     # 触发：变化格数量（与 hi 为“或”关系）
    lo=0.05,         # 收尾：变化格占比
    gap=8,           # 连续多少帧低于 lo 视为结束
    guard=0.20,      # 状态取样与事件之间的间隔（秒）
)

# 事件级一致性校验（8×8 状态距离）：只看画面状态，不看时长，
# 快速开关（进入后立刻退出）同样适用。
PERSIST_TOL = 10.0   # 进入后的画面必须留到下一次事件前，超出视为假进入
HOME_TOL = 35.0      # 主屏图标轮换/轮播漂移的容许距离（0853 实测漂移可达 31；真实应用页 ≥40）
APP_MIN = 10.0       # 退出前必须确实离开过主屏
ROUND_CHANGE_MIN = 24.0  # 一轮“主屏→退出前画面”总变化不足此值 → 主屏自身翻页/轮播，非应用
ROUND_BACK_TOL = 24.0    # 应用内变化停下后，距本轮起点主屏仍超过此值 → 不是退出（如加载页→内容页）
APP_PAGE_MIN = 20.0      # 应用内大页面切换（加载页→内容页）的最小变化量
CONTENT_TOL = 13.0       # 与“退出前内容页”的匹配阈值（同 guided 的内容页判定）
PAGE_SETTLE = 1.5        # 关键页：32×32 去均值帧间差低于此值视为“画面已停住”
FAM_MARGIN = 10.0        # 关键页：未命中帧要判族，赢家需比另一方近这么多，否则保持原状态

# 起始时刻（手指按下屏幕）识别：优先用图标小框内“运动块内边缘”的折返，
# 没有图标框时退回 32×32 肤色通道的前沿轨迹折返。
TAP_SKIN_TOTAL = 0.05    # 手在画面内：32×32 肤色占比超过该值
TAP_COL_SUM = 2.0        # 单列肤色总量阈值（超过视为被手指盖住）
TAP_PROM = 2.0           # 前沿折返的突出度（格），低于此值当抖动
TAP_PLATEAU_TOL = 0.5    # 前沿与极值相差不超过该值（格）都算“停住平台”
TAP_PLATEAU_MAX = 8      # 平台末最多比极值晚多少帧（防止慢速拖尾把点击拖到很久以后）
TAP_MIN_SEG = 4          # 手入画的最短连续帧数
TAP_MIN_GAP = 4          # 两个点击之间的最小间隔（帧）
TAP_BEFORE = 0.80        # 事件首次变化前多少秒内找点击
TAP_AFTER = 0.05         # 允许点击略晚于首次变化的余量（秒）
TAP_MIN_LEAD = 0.10      # 点击距“完成”至少这么早；更近的多半是过渡/图标，不是点击

# 面积兜底：屏幕上有和肤色相近的固定 UI 时，前沿会被钉住、看不到折返；
# 此时改用“整块 ROI 的肤色面积”平台末端定点击。只在主信号找不到时启用。
AREA_THR = 0.04          # 面积高于局部基线多少算“手进来了”
AREA_MIN_PEAK = 0.04     # 面积平台至少要比基线高多少才当点击
AREA_BASE_WIN = 0.8      # 局部基线窗口（秒，±）

# 目标应用图标小框（起始点击）：在标定 ROI 时顺手框住“要打开的应用图标”。
# 只在小框里看“朝图标方向运动块的内边缘”：手从屏幕一侧推进 → 内边缘前进、
# 压住图标后停住、抬起后回撤。内边缘的极值/平台末端就是按下时刻（与原来的
# 肤色前沿折返逻辑一致，只是信号换成图标框内的颜色变化块）。每个视频重框。
ICON_SIZE = 32           # 缓存分辨率（32×32 彩色）
ICON_PIX_DIFF = 30.0     # 单像素任一通道差超过该值算“变了”
ICON_COL_THR = 0.08      # 单列变化像素占比超过该值算“这一列被手覆盖”
ICON_MIN_PEN = 4         # 内边缘至少推进这么多列才算看到了手
ICON_PLATEAU_TOL = 1.0   # 距极值不超过该列数都算“停住平台”
ICON_PLATEAU_MAX = 8     # 平台末端最多比极值晚多少帧（防止慢速拖尾）
ICON_EDGE_CUT = 3        # 锚点前预留帧数，避开页面切换动画对整框的淹没

# 语音起点：从视频音轨提取 16k 单声道，用能量 VAD 找人声段。
# 口径：计时起点 = 用户说完命令的时刻（设备播报段之前的那段人声末尾）。
VOICE_SR = 16000
VOICE_FRAME = 0.02       # 分析帧长（秒）
VOICE_HOP = 0.01         # 帧移（秒）
VOICE_DB_MARGIN = 9.0    # 高出噪声底多少 dB 视为人声
VOICE_MIN_THR = -52.0    # 阈值绝对下限（dBFS），避免全静音时误触发
VOICE_HYST = 4.0         # 回滞：低于（阈值-该值）才算人声结束
VOICE_MIN_LEN = 0.18     # 最短人声段（秒）
VOICE_MERGE_GAP = 0.20   # 小于该间隔的两段合并（同一句话里的停顿）
VOICE_TAIL_DB = 18.0     # 段尾修剪：低于（该段峰值-18dB）的拖尾不算人声
VOICE_CMD_DB = 18.0      # 命令句门限：比全片最响人声段低这么多的轻声段不当命令
                         # （翻页、呼吸、环境噪声；1058 里 0.07-0.33s 的 -53dB 就是它）


# ----------------------------------------------------------------------------
# ROI：解析、候选检测、局部精修、可视化
# ----------------------------------------------------------------------------
def parse_rois(items: Sequence[str]) -> Dict[str, tuple]:
    """解析 ["L=x0,y0,x1,y1", ...] 或 ["L=x1,y1,x2,y2,x3,y3,x4,y4"]（四角点）。"""
    rois = {}
    for it in items:
        if "=" not in it:
            continue
        name, box = it.split("=", 1)
        parts = [int(float(v)) for v in box.replace(" ", "").split(",")]
        if len(parts) == 8:
            rois[name.strip()] = tuple(parts)
            continue
        if len(parts) == 4:
            x0, y0, x1, y1 = parts
            if x1 < x0:
                x0, x1 = x1, x0
            if y1 < y0:
                y0, y1 = y1, y0
            rois[name.strip()] = (x0, y0, x1, y1)
    return rois


def parse_boxes(items: Sequence[str]) -> Dict[str, tuple]:
    """解析图标小框 ["L=x0,y0,x1,y1", ...]（只接受 4 个值，8 个角点取外接框）。"""
    boxes = {}
    for it in items or []:
        if "=" not in it:
            continue
        name, box = it.split("=", 1)
        parts = [int(float(v)) for v in box.replace(" ", "").split(",")]
        if len(parts) == 8:
            xs, ys = parts[0::2], parts[1::2]
            boxes[name.strip()] = (min(xs), min(ys), max(xs), max(ys))
        elif len(parts) == 4:
            x0, y0, x1, y1 = parts
            boxes[name.strip()] = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    return boxes


def roi_is_quad(v) -> bool:
    return len(v) == 8


def roi_poly(v) -> np.ndarray:
    """统一成 4×2 角点（左上、右上、右下、左下）。"""
    if roi_is_quad(v):
        return np.float32(v).reshape(4, 2)
    x0, y0, x1, y1 = v
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def order_quad(pts) -> np.ndarray:
    """把任意顺序的四个点排成 左上→右上→右下→左下（图像坐标，顺时针）。"""
    p = np.asarray(pts, np.float32).reshape(4, 2)
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]
    i = int(np.argmin(p.sum(axis=1)))
    return np.roll(p, -i, axis=0)


def _quad_size(pts) -> Tuple[int, int]:
    p = np.asarray(pts, np.float32).reshape(4, 2)
    w = max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3]))
    h = max(np.linalg.norm(p[3] - p[0]), np.linalg.norm(p[2] - p[1]))
    return max(16, int(round(w))), max(16, int(round(h)))


def warp_quad(frame, pts, size=None):
    """按四角点做透视校正，返回屏幕正视图（只处理四边形的外接区域，省算力）。"""
    p = np.asarray(pts, np.float32).reshape(4, 2)
    W, H = size or _quad_size(p)
    x0, y0 = np.floor(p.min(axis=0)).astype(int)
    x1, y1 = np.ceil(p.max(axis=0)).astype(int)
    x0, y0 = max(0, x0), max(0, y0)
    x1 = min(frame.shape[1], x1); y1 = min(frame.shape[0], y1)
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return patch
    M = cv2.getPerspectiveTransform(
        p - np.float32([x0, y0]),
        np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    return cv2.warpPerspective(patch, M, (W, H), flags=cv2.INTER_LINEAR)


def roi_crop(frame, v):
    """按 ROI（矩形 4 值或四角点 8 值）取屏幕图，四边形会做透视校正。"""
    if roi_is_quad(v):
        return warp_quad(frame, v)
    x0, y0, x1, y1 = v
    return frame[y0:y1, x0:x1]


def frame_skin_ratio(frame) -> float:
    """整帧肤色占比（用于挑“手最少”的参考帧）。"""
    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    Cr, Cb, Y = ycc[:, :, 1], ycc[:, :, 2], ycc[:, :, 0]
    m = (Cr > 133) & (Cr < 180) & (Cb > 75) & (Cb < 130) & (Y > 50)
    return float(m.mean())


def best_ref_frame(video: str, start: float = 0.3, end: float = 3.0,
                   step: float = 0.2) -> Tuple[int, float]:
    """在开头几秒里挑肤色占比最低的一帧，作为 ROI 标定参考帧。

    返回 (帧号, 肤色占比)。都差不多时取最接近 1.0s 的帧。
    """
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    end = min(end, max(0.0, n / fps - 0.1))
    if end <= start:
        start, end = 0.0, max(0.0, (n - 1) / fps)
    best, best_score, best_sk = int(round(1.0 * fps)), None, 0.0
    t = start
    while t <= end + 1e-6:
        idx = min(n - 1, int(round(t * fps)))
        fr = _grab(cap, idx)
        if fr is not None:
            sk = frame_skin_ratio(fr)
            score = (round(sk, 3), abs(t - 1.0))
            if best_score is None or score < best_score:
                best, best_score, best_sk = idx, score, sk
        t += step
    cap.release()
    return best, best_sk



def _grab(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    return fr if ok else None


def refine_box(video: str, box: Tuple[int, int, int, int], search: int = 40,
               samples: int = 6) -> Tuple[int, int, int, int]:
    """在给定框附近做局部吸附：找“亮且有纹理”的矩形边界。

    用于机位小范围漂移（±40px）后自动校正，避免每段视频都重新标。
    """
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays = []
    for i in range(samples):
        fr = _grab(cap, int(n * (i + 0.5) / samples))
        if fr is not None:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            grays.append(g)
    cap.release()
    if not grays:
        return box
    G = np.median(np.stack(grays), axis=0)
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) // 2, (y0 + y1) // 2, x1 - x0, y1 - y0

    # 在搜索窗内用“行/列亮度梯度 + 纹理”投影找四条边
    sx0, sx1 = max(0, x0 - search), min(G.shape[1], x1 + search)
    sy0, sy1 = max(0, y0 - search), min(G.shape[0], y1 + search)
    roi = G[sy0:sy1, sx0:sx1]
    lap = np.abs(cv2.Laplacian(roi, cv2.CV_32F, ksize=3))
    energy_col = lap.mean(axis=0) + roi.mean(axis=0) * 0.5
    energy_row = lap.mean(axis=1) + roi.mean(axis=1) * 0.5

    def best_edge(profile, lo, hi, expect, min_len):
        lo = max(0, lo); hi = min(len(profile), hi)
        if hi - lo < min_len:
            return expect
        seg = profile[lo:hi]
        # 优先靠近期望位置、且能量高的边
        idx = int(np.argmax(seg - 0.05 * np.abs(np.arange(len(seg)) - (expect - lo))))
        return lo + idx

    # 期望位置换算到局部坐标
    ex0, ex1 = x0 - sx0, x1 - sx0
    ey0, ey1 = y0 - sy0, y1 - sy0
    tol = max(20, int(w * 0.08))
    nx0 = best_edge(energy_col, ex0 - tol, ex0 + tol, ex0, 10)
    nx1 = best_edge(energy_col, ex1 - tol, ex1 + tol, ex1, 10)
    ny0 = best_edge(energy_row, ey0 - tol, ey0 + tol, ey0, 10)
    ny1 = best_edge(energy_row, ey1 - tol, ey1 + tol, ey1, 10)
    new = (sx0 + nx0, sy0 + ny0, sx0 + nx1, sy0 + ny1)
    # 严格门限：只接受小位移（各边 ≤ max_shift），否则视为吸附失败、保留原框。
    # 这样它在机位轻微抖动时能微调，机位大改时不会把框带跑偏。
    max_shift = 10
    if any(abs(new[i] - box[i]) > max_shift for i in range(4)):
        return box
    if abs((new[2] - new[0]) - w) > w * 0.10 or abs((new[3] - new[1]) - h) > h * 0.10:
        return box
    return new


def grid_image(video: str, out_png: str, width: int = 1440, step: int = 200,
               rois: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
               at: float = 0.5) -> str:
    """导出一张带坐标网格的参考帧，用于快速读出/核对屏幕坐标。

    偶数步长标注数字，粗线为 step*5。若给了 rois，会同时画出当前框，
    方便判断“偏了多少、往哪边扩”。
    """
    cap = cv2.VideoCapture(video)
    fr = _grab(cap, int(at * (cap.get(cv2.CAP_PROP_FPS) or 30)))
    cap.release()
    if fr is None:
        raise SystemExit("取帧失败")
    H, W = fr.shape[:2]
    scale = width / W
    img = cv2.resize(fr, (width, int(H * scale)), interpolation=cv2.INTER_AREA)
    for x in range(0, W, step):
        dx = int(x * scale)
        col = (0, 0, 255) if x % (step * 5) == 0 else (110, 110, 110)
        cv2.line(img, (dx, 0), (dx, img.shape[0]), col, 2 if x % (step * 5) == 0 else 1)
        if x % (step * 2) == 0:
            cv2.putText(img, str(x), (dx + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    for y in range(0, H, step):
        dy = int(y * scale)
        col = (0, 0, 255) if y % (step * 5) == 0 else (110, 110, 110)
        cv2.line(img, (0, dy), (img.shape[1], dy), col, 2 if y % (step * 5) == 0 else 1)
        if y % (step * 2) == 0:
            cv2.putText(img, str(y), (3, dy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    if rois:
        for name, v in rois.items():
            poly = (roi_poly(v) * scale).astype(np.int32)
            cv2.polylines(img, [poly], True, (255, 0, 255), 3)
            cv2.putText(img, name, (int(poly[0][0]) + 4, int(poly[0][1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
    cv2.imwrite(out_png, img)
    return out_png


def roi_previews(video: str, rois: Dict[str, tuple],
                 outdir: str, at: float = 0.5, width: int = 480) -> List[str]:
    """导出每台设备 ROI 的裁剪图（四边形会透视校正），用于快速目视核对。"""
    os.makedirs(outdir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fr = _grab(cap, int(at * (cap.get(cv2.CAP_PROP_FPS) or 30)))
    cap.release()
    paths = []
    if fr is None:
        return paths
    for name, v in rois.items():
        crop = roi_crop(fr, v)
        if crop.size == 0:
            continue
        ch = max(1, int(width * crop.shape[0] / crop.shape[1]))
        p = os.path.join(outdir, f"roi_{name}.png")
        cv2.imwrite(p, cv2.resize(crop, (width, ch)))
        paths.append(p)
    return paths


# ----------------------------------------------------------------------------
# 扫描：整片一次性解码，缓存信号
# ----------------------------------------------------------------------------
def scan(video: str, rois: Dict[str, tuple], out_npz: str,
         grid: int = 8, cell_w: int = 48, quiet: bool = False,
         icons: Optional[Dict[str, tuple]] = None) -> str:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频：{video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    icons = {k: v for k, v in (icons or {}).items() if k in rois}
    if not quiet:
        print(f"[scan] fps={fps:.4f} frames={n_total} grid={grid} 设备={list(rois)}"
              + (f" 图标框={list(icons)}" if icons else ""), flush=True)

    diff = {k: [] for k in rois}
    desc = {k: [] for k in rois}
    desc16 = {k: [] for k in rois}
    desc32 = {k: [] for k in rois}
    skin = {k: [] for k in rois}
    skin16 = {k: [] for k in rois}
    skin32 = {k: [] for k in rois}
    icon = {k: [] for k in icons}
    g96 = {k: [] for k in rois}
    prev, i, t0 = {}, 0, time.time()
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        ycc = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb)
        for k in icon:
            x0, y0, x1, y1 = [int(v) for v in icons[k]]
            patch = fr[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
            if patch.size == 0:
                icon[k].append(np.zeros((ICON_SIZE, ICON_SIZE, 3), np.uint8))
                continue
            icon[k].append(cv2.resize(patch, (ICON_SIZE, ICON_SIZE),
                                      interpolation=cv2.INTER_AREA))
        for k, v in rois.items():
            crop = roi_crop(fr, v)
            if crop.size == 0:
                continue
            w = cell_w * grid
            h = int(round(w * crop.shape[0] / crop.shape[1]))
            hh, ww = (h // grid) * grid, w
            g = cv2.cvtColor(cv2.resize(crop, (ww, hh), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
            cells = g.reshape(grid, hh // grid, grid, ww // grid).mean(axis=(1, 3))

            # 16×16 结构描述子：比 8×8 多 4 倍空间细节；分析时逐帧去全局亮度，
            # 用于消除主屏壁纸渐变/曝光漂移（8×8 的补充通道，旧字段保持不变）。
            h16 = (hh // 16) * 16
            c16 = g[:h16].reshape(16, h16 // 16, 16, ww // 16).mean(axis=(1, 3))

            cc = cv2.resize(roi_crop(ycc, v), (ww, hh), interpolation=cv2.INTER_AREA)
            Y = cc[:, :, 0].astype(np.int16)
            Cr = cc[:, :, 1].astype(np.int16)
            Cb = cc[:, :, 2].astype(np.int16)
            m = ((Cr > 133) & (Cr < 180) & (Cb > 75) & (Cb < 130) & (Y > 50)).astype(np.float32)
            sk = m.reshape(grid, hh // grid, grid, ww // grid).mean(axis=(1, 3))
            sk16 = m[:h16].reshape(16, h16 // 16, 16, ww // 16).mean(axis=(1, 3))

            # 32×32 关键页模板通道（新增，供“关键页判定”使用）
            c32 = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)
            sk32 = cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA)

            # 96×96 灰度通道：手持拍摄时设备会平移/缩放，32×32 描述子对不齐；
            # 这里留一张稍大的灰度图，判定时做“尺度+平移”容错相关（NCC）。
            pad_y, pad_x = max(2, hh // 10), max(2, ww // 10)
            gp = cv2.copyMakeBorder(g, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
            g96[k].append(cv2.resize(gp, (96, 96), interpolation=cv2.INTER_AREA).astype(np.uint8))

            d = (np.abs(cells - prev[k]) if k in prev else np.zeros_like(cells))
            diff[k].append(d.astype(np.float16))
            desc[k].append(cells.ravel().astype(np.float16))
            desc16[k].append(np.clip(c16, 0, 255).astype(np.uint8).ravel())
            desc32[k].append(np.clip(c32, 0, 255).astype(np.uint8).ravel())
            skin[k].append(sk.ravel().astype(np.float16))
            skin16[k].append(np.clip(sk16 * 255, 0, 255).astype(np.uint8).ravel())
            skin32[k].append(np.clip(sk32 * 255, 0, 255).astype(np.uint8).ravel())
            prev[k] = cells
        i += 1
        if not quiet and i % 400 == 0:
            print(f"  {i}/{n_total} {i / (time.time() - t0):.1f} fps", flush=True)
    cap.release()

    payload = {"fps": np.float32(fps), "frames": np.int32(i), "grid": np.int32(grid),
               "rois": np.array([json.dumps({k: list(v) for k, v in rois.items()})])}
    if icons:
        payload["icons"] = np.array([json.dumps({k: list(v) for k, v in icons.items()})])
    for k in rois:
        payload[f"diff_{k}"] = np.array(diff[k], np.float16)
        payload[f"desc_{k}"] = np.array(desc[k], np.float16)
        payload[f"desc16_{k}"] = np.array(desc16[k], np.uint8)
        payload[f"desc32_{k}"] = np.array(desc32[k], np.uint8)
        payload[f"skin_{k}"] = np.array(skin[k], np.float16)
        payload[f"skin16_{k}"] = np.array(skin16[k], np.uint8)
        payload[f"skin32_{k}"] = np.array(skin32[k], np.uint8)
        payload[f"g96_{k}"] = np.array(g96[k], np.uint8)
    for k in icon:
        payload[f"iconc_{k}"] = np.array(icon[k], np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)) or ".", exist_ok=True)
    np.savez_compressed(out_npz, **payload)
    if not quiet:
        print(f"[scan] saved {out_npz} frames={i} 用时 {time.time() - t0:.1f}s", flush=True)
    return out_npz


# ----------------------------------------------------------------------------
# 事件提取
# ----------------------------------------------------------------------------
def _prep(z, key: str, p: dict):
    fps = float(z["fps"]); T = int(z["frames"]); G = int(z["grid"])
    diff = z[f"diff_{key}"].astype(np.float32)
    skin = z[f"skin_{key}"].astype(np.float32).reshape(T, G, G)
    desc = z[f"desc_{key}"].astype(np.float32).reshape(T, G, G)
    vis = skin < p["skin"]
    ch = (diff > p["thr"]) & vis
    nv = vis.reshape(T, -1).sum(1).astype(np.float32)
    nc = ch.reshape(T, -1).sum(1).astype(np.float32)
    r = np.where(nv > 8, nc / np.maximum(nv, 1), 0.0)
    return r, nc, desc, skin, fps, T, G, diff


def _stable_end(diff, vis, start, limit, win=6, thr=8.0):
    """start 之后，首个"连续 win 帧内可见格帧间差都 < thr"的帧。

    与"最后一个变化帧+1"相比，这里显式忽略幅度 <thr 的拖尾动画
    （跑马灯/呼吸灯），并要求连续 win 帧确认，减少完成时刻偏晚。
    找不到时返回 None（调用方回退旧口径）。
    """
    end = min(limit, len(diff))
    for f in range(max(0, start), end - win + 1):
        ok = True
        for g in range(f, f + win):
            if diff[g][vis[g]].max() >= thr:
                ok = False
                break
        if ok:
            return f
    return None


def _prep16(z, key: str, p: dict):
    """16×16 结构描述子，逐帧按可见格去全局亮度。

    旧缓存没有 desc16 通道时返回 None（调用方回退到 8×8 描述子）。
    去均值可消掉主屏壁纸渐变、曝光漂移这类全局分量，保留图标/卡片结构。
    """
    name = f"desc16_{key}"
    if name not in z:
        return None
    T = int(z["frames"])
    d = z[name].astype(np.float32).reshape(T, 16, 16)
    name16 = f"skin16_{key}"
    if name16 in z:
        vis = z[name16].astype(np.float32).reshape(T, 16, 16) / 255.0 < p["skin"]
    else:
        skin = z[f"skin_{key}"].astype(np.float32).reshape(T, int(z["grid"]), int(z["grid"]))
        vis = np.repeat(np.repeat(skin < p["skin"], 2, axis=1), 2, axis=2)
    n = vis.reshape(T, -1).sum(1)
    mean = np.where(n > 0, (d * vis).reshape(T, -1).sum(1) / np.maximum(n, 1), 0)
    d -= mean[:, None, None]
    return d, vis


def _segments(r, nc, fps, T, p):
    """滞回分段：返回 [(起始帧, 最后变化帧, 完成帧)]"""
    out, i = [], 0
    while i < T:
        if r[i] >= p["hi"] or nc[i] >= p["mincells"]:
            s = i
            j = last = i
            quiet = 0
            while j < T:
                if r[j] >= p["lo"]:
                    last = j
                    quiet = 0
                else:
                    quiet += 1
                    if quiet >= p["gap"]:
                        break
                j += 1
            k, run, done = last + 1, 0, last
            while k < T and run < 2:
                if r[k] < p["lo"] * 0.6:
                    run += 1
                    done = k
                else:
                    run = 0
                k += 1
            out.append((s, last, done))
            i = max(j, last + 1)
        else:
            i += 1
    merged = []
    for s, last, done in out:
        if merged and s - merged[-1][2] <= int(0.20 * fps):
            merged[-1] = (merged[-1][0], last, done)
        else:
            merged.append((s, last, done))
    return merged


def _seg_state(desc, skin, a_t, b_t, p, G):
    a_t = max(0, a_t); b_t = min(len(desc), b_t)
    if b_t - a_t < 2:
        return None
    block, sk = desc[a_t:b_t], skin[a_t:b_t]
    out = np.zeros((G, G), np.float32)
    for i in range(G):
        for j in range(G):
            m = sk[:, i, j] < p["skin"]
            out[i, j] = np.median(block[m, i, j]) if m.sum() >= 2 else np.median(block[:, i, j])
    return out


def _refine_completion(rows, desc, fps, G, key="?", verbose=False):
    """进入完成若停在加载页：后移到本轮“退出前内容页”首次出现处。"""
    d2 = desc.reshape(len(desc), G, G) if desc.ndim == 2 else desc
    for i in range(len(rows) - 1):
        e, x = rows[i], rows[i + 1]
        if not (e["kind"].startswith("进入") and x["kind"].startswith("退出")):
            continue
        ec, xc = e.get("_cand_last"), x.get("_cand")
        if not ec or not xc or ec["after"] is None or xc["before"] is None:
            continue
        refc = xc["before"]
        if float(np.abs(ec["after"] - refc).mean()) <= CONTENT_TOL:
            continue
        a = ec["done"] + 2
        b = xc["s"] - 3
        if b - a < 6:
            continue
        hit, run = None, 0
        for f in range(a, b):
            if float(np.abs(d2[f] - refc).mean()) < CONTENT_TOL:
                run += 1
                if run >= 3:
                    hit = f - 2
                    break
            else:
                run = 0
        if hit is not None:
            old = e["t"]
            e["t"] = round(hit / fps, 3)
            if verbose and abs(e["t"] - old) > 0.05:
                print(f"  [{key}] 完成修正 {old:.3f}s -> {e['t']:.3f}s (跳过加载页)")


def _page_thumb(flat, mask, T):
    """32×32 缩略图按掩膜去均值，消除曝光漂移。"""
    m = mask.astype(bool)
    if m.sum() < 32:
        m = np.ones(1024, bool)
    v = flat[:, m].astype(np.float32)
    v = v - v.mean(axis=1, keepdims=True)
    return v, m.sum()


def build_page_templates(z, labels: dict, key: str):
    """用人工标记帧建立关键页模板，并按同类邻帧噪声自动定阈值。"""
    fps = float(z["fps"]); T = int(z["frames"])
    flat = z[f"desc32_{key}"].astype(np.float32)
    skin = z[f"skin32_{key}"].astype(np.float32) / 255.0
    tpl = []
    for it in labels.get("labels", []):
        f = int(round(float(it["t"]) * fps))
        f = max(0, min(T - 1, f))
        mask = skin[f] < 0.35
        cur = flat[f:f + 1]
        v, cnt = _page_thumb(cur, mask, 1)
        tmpl = v[0].astype(np.float32)
        # 同类邻域噪声：标记帧 ±3 帧与模板的距离
        a, b = max(0, f - 3), min(T, f + 4)
        nb = flat[a:b]
        nv, _ = _page_thumb(nb, mask, b - a)
        d = np.abs(nv - tmpl).mean(axis=1) if len(nv) else np.array([0.0])
        noise = float(np.percentile(d, 95)) if len(d) else 0.0
        thr = float(np.clip(2.5 * noise + 4.0, 8.0, 20.0))
        tpl.append(dict(cls=int(it["cls"]), vec=tmpl, mask=np.where(mask)[0], thr=thr, t=float(it["t"])))
    return tpl


NCC_MIN = 0.78      # 96×96 容错相关的最低分（同页约 0.8~0.9，异页约 0.3~0.75）
NCC_MARGIN = 0.02   # 赢家要高出次优类，避免加载页/应用页这种细微差别来回跳
NCC_SCALES = (0.80, 0.84, 0.88, 0.92, 0.96, 1.0)


def _ncc_page_class(patch, tpls):
    """尺度+平移容错模板相关：tpls=[(cls, 96×96 灰度)]，返回 (类别, 最高分, 次高分)。"""
    scores: Dict[int, float] = {}
    for cls, tp in tpls:
        best = -1.0
        for s in NCC_SCALES:
            t = cv2.resize(tp, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if t.shape[0] > patch.shape[0] or t.shape[1] > patch.shape[1]:
                continue
            v = float(cv2.matchTemplate(patch, t, cv2.TM_CCOEFF_NORMED).max())
            if v > best:
                best = v
        if best > scores.get(cls, -2.0):
            scores[cls] = best
    if not scores:
        return -1, -1.0, -1.0
    order = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return int(order[0][0]), order[0][1], (order[1][1] if len(order) > 1 else -1.0)


def classify_pages(z, labels: dict, key: str):
    """逐帧在关键页模板中找最近类；返回 (T,) 类别数组，-1=未知。"""
    fps = float(z["fps"]); T = int(z["frames"])
    flat = z[f"desc32_{key}"].astype(np.float32)
    tpl = build_page_templates(z, labels, key)
    if not tpl:
        return np.full(T, -1, np.int16), []
    cls = np.full(T, -1, np.int16)
    best = np.full(T, 1e9, np.float32)
    thr_map = np.zeros(T, np.float32)
    for t in tpl:
        idx = t["mask"]
        vals = flat[:, idx]
        vals = vals - vals.mean(axis=1, keepdims=True)
        d = np.abs(vals - t["vec"]).mean(axis=1)
        m = d <= t["thr"]
        better = m & (d < best)
        cls[better] = t["cls"]
        best[better] = d[better]
        thr_map[better] = t["thr"]
    # 3 帧众数平滑，抑制单帧误配
    out = cls.copy()
    for i in range(1, T - 1):
        w = cls[i - 1:i + 2]
        w = w[w > 0]
        if len(w) >= 2:
            out[i] = int(np.bincount(w).argmax())
    # 手持拍摄时设备会平移/缩放，32×32 距离对不齐；对“没匹配上或匹配很勉强”的帧，
    # 用 96×96 灰度做尺度+平移容错相关（NCC）复核，解决加载页/应用页漂移漏检。
    gk = f"g96_{key}"
    if gk in z.files:
        g96 = z[gk]
        tpls = []
        for it in labels.get("labels", []):
            f = int(round(float(it["t"]) * fps))
            f = max(0, min(T - 1, f))
            tpls.append((int(it["cls"]), g96[f].astype(np.float32)))
        if tpls:
            for i in range(T):
                strong = out[i] > 0 and best[i] <= 0.60 * max(float(thr_map[i]), 1e-6)
                c, v, v2 = _ncc_page_class(g96[i].astype(np.float32), tpls)
                ok = (v >= (0.70 if strong else NCC_MIN)) and \
                     (v - v2 >= (0.05 if strong else NCC_MARGIN))
                if c > 0 and ok:
                    out[i] = c
            sm = out.copy()
            for i in range(1, T - 1):
                w = out[i - 1:i + 2]
                w = w[w > 0]
                if len(w) >= 2:
                    sm[i] = int(np.bincount(w).argmax())
            out = sm
    return out, tpl


def _family_distance(flat32, tpl):
    """逐帧到“主页”和“应用（加载/内容）”模板的最小距离。"""
    n = flat32.shape[0]
    dh = np.full(n, 1e9, np.float32)
    da = np.full(n, 1e9, np.float32)
    for t in tpl:
        idx = t["mask"]
        vals = flat32[:, idx]
        vals = vals - vals.mean(axis=1, keepdims=True)
        d = np.abs(vals - t["vec"]).mean(axis=1)
        if t["cls"] == 1:
            dh = np.minimum(dh, d)
        else:
            da = np.minimum(da, d)
    return dh, da


def _stable(arr, i, n=3):
    if i + n > len(arr):
        return False
    v = arr[i]
    return v != 0 and bool(np.all(arr[i:i + n] == v))


def _settle_frame(fdd, start, end, thr=PAGE_SETTLE, need=3, max_wait=6):
    """从 start 起最多看 max_wait 帧，返回“画面停住”的第一帧；找不到就返回 start。

    模板命中往往发生在淡入动画开始的那一帧（比真正稳定早 2~3 帧），
    这里用帧间差把完成时刻后移到画面不再变化的起点。
    """
    k = max(1, start)
    stop = min(end, start + max_wait)
    while k < stop and k + need - 1 < len(fdd):
        if all(fdd[d] < thr for d in range(k - 1, k + need - 1)):
            return k
        k += 1
    return start


def _tap_prominence(v: np.ndarray, k: int, peak: bool) -> float:
    """极值点 k 的突出度：与两侧“第一次遇到更高(峰)/更低(谷)”之间的落差。"""
    base = float(v[k])
    lb = rb = base
    x = k - 1
    while x >= 0 and (v[x] <= base if peak else v[x] >= base):
        lb = min(lb, v[x]) if peak else max(lb, v[x])
        x -= 1
    x = k + 1
    while x < len(v) and (v[x] <= base if peak else v[x] >= base):
        rb = min(rb, v[x]) if peak else max(rb, v[x])
        x += 1
    return (base - max(lb, rb)) if peak else (min(lb, rb) - base)


def detect_taps(z, key: str) -> List[float]:
    """识别 ROI 内“手指点击屏幕”的时刻（秒）。

    手指从画面一侧进入 ROI：左手从左往右、右手从右往左，前沿单向推进；
    点到屏幕时手指反向/停住，因此“前沿停住平台的末帧”就是点击时刻
    （极值是开始减速的位置，实测比真正触屏早 3~10 帧）。
    前沿定义：每帧逐列肤色总量，左进手取左侧 20 列里最右的“被盖住列”，
    右进手取右侧 20 列里最左的。整段视频里手可能一直没离开（长段），
    所以每段要找所有突出度足够的局部极值，而不是只取全局峰。

    画面里可能有肤色接近、位置固定的 UI 元素（0859 里在屏幕右中部：
    同一段内几乎每帧都在），会顶住前沿使其不再变化。因此先按“本段每列
    的低分位肤色量”当静止背景减掉，只保留手带来的增量；手停在同一位置
    的段也能保留手指继续前伸的那一段。分位数取 10%，只减“几乎每帧都有”
    的部分。
    """
    if isinstance(z, str):
        z = np.load(z)
    fps = float(z["fps"])
    a = z[f"skin32_{key}"].astype(np.float32).reshape(-1, 32, 32) / 255.0
    tot = a.mean(axis=(1, 2))
    hand = tot > TAP_SKIN_TOTAL
    N = len(hand)
    taps: List[float] = []
    i = 0
    while i < N:
        if not hand[i]:
            i += 1
            continue
        j = i
        # 允许 1 帧断点
        while j + 1 < N and (hand[j + 1] or (j + 2 < N and hand[j + 2])):
            j += 1
        if j - i + 1 >= TAP_MIN_SEG:
            seg = a[i:j + 1]
            colsum = seg.sum(axis=1)
            base = np.percentile(colsum, 10, axis=0)
            res = np.clip(colsum - base, 0.0, None)
            # 按进入侧判手性：只看两条外边缘列的增量。固定肤色块已被减掉。
            side = "L" if float(res[:, :8].sum()) >= float(res[:, -8:].sum()) else "R"
            fs = np.empty(len(seg), np.float32)
            for k in range(len(seg)):
                if side == "L":
                    idx = np.where(res[k, :20] > TAP_COL_SUM)[0]
                    fs[k] = idx.max() if len(idx) else 0
                else:
                    idx = np.where(res[k, 12:] > TAP_COL_SUM)[0]
                    fs[k] = idx.min() + 12 if len(idx) else 31
            sm = np.convolve(fs, np.ones(3) / 3.0, mode="same")
            peak = side == "L"
            # 候选：所有局部极值（含平台去重）；跳过两端各 2 帧，避免卷积边界伪峰
            cand = []
            for k in range(2, len(sm) - 2):
                if peak:
                    ok = sm[k] > sm[k - 1] and sm[k] >= sm[k + 1]
                else:
                    ok = sm[k] < sm[k - 1] and sm[k] <= sm[k + 1]
                if ok:
                    cand.append((_tap_prominence(sm, k, peak), k))
            cand.sort(reverse=True)          # 突出度大的优先
            # 短段（手只在阈值附近露出不到 0.2s）两端没有完整的谷，突出度会被
            # 低估；此时放宽对突出度的要求，否则像 1026 的快速关闭会漏掉。
            prom_min = TAP_PROM if (j - i + 1) >= 12 else 1.0
            kept = []
            for prom, k in cand:
                if prom < prom_min:
                    continue
                if all(abs(k - q) >= TAP_MIN_GAP for q in kept):
                    kept.append(k)
            if not kept:
                # 短段/平台：没有合格局部极值时退回全局极值
                k = int(np.argmax(sm) if peak else np.argmin(sm))
                if _tap_prominence(sm, k, peak) >= prom_min:
                    kept = [k]
            ends = []
            for k in kept:
                # 点击取“指尖停住”平台的末帧：极值只是开始减速的位置，
                # 真正触屏发生在停住的最后，实测比极值晚 3~10 帧。
                e = k
                while (e + 1 < len(sm) and e - k < TAP_PLATEAU_MAX
                       and abs(sm[e + 1] - sm[k]) <= TAP_PLATEAU_TOL):
                    e += 1
                ends.append(e)
            taps.extend((i + e) / fps for e in sorted(ends))
        i = j + 1
    return taps


def _rolling_min(x: np.ndarray, w: int) -> np.ndarray:
    """滑动窗口最小值（窗口 ±w 帧），O(n)。"""
    n = len(x)
    out = np.empty(n, np.float32)
    dq = deque()
    for i in range(n):
        while dq and x[dq[-1]] >= x[i]:
            dq.pop()
        dq.append(i)
        while dq[0] < i - 2 * w:
            dq.popleft()
        out[i] = x[dq[0]]
    return out


def detect_area_taps(z, key: str) -> List[float]:
    """按“手部面积平台末端”识别点击（前置信号的兜底）。

    屏幕里若有和手同色的固定 UI（黄色图标、肤色卡片），肤色前沿会被它钉住，
    手的推进不产生折返；这时整块 ROI 的肤色面积仍会随手的进出明显起伏。
    用 ±AREA_BASE_WIN 秒的滑动最小值当局部基线，面积高出基线的部分形成一个
    “手在画面里”的平台，取平台峰值（手覆盖最多的一帧）作为点击时刻。
    """
    if isinstance(z, str):
        z = np.load(z)
    fps = float(z["fps"])
    a = z[f"skin32_{key}"].astype(np.float32).reshape(-1, 32, 32) / 255.0
    area = a.mean(axis=(1, 2))
    base = _rolling_min(area, max(2, int(round(AREA_BASE_WIN * fps))))
    s = np.clip(area - base, 0.0, None)
    s = np.convolve(s, np.ones(3) / 3.0, mode="same")
    hand = s > AREA_THR
    n = len(s)
    taps: List[float] = []
    i = 0
    while i < n:
        if not hand[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (hand[j + 1] or (j + 2 < n and hand[j + 2])):
            j += 1
        if j - i + 1 >= 3:
            seg = s[i:j + 1]
            pk = float(seg.max())
            if pk >= AREA_MIN_PEAK:
                # 取面积峰值（手覆盖最多的一帧）作为触屏时刻
                taps.append((i + int(np.argmax(seg))) / fps)
        i = j + 1
    return taps


def detect_icon_taps(z, key: str, anchors: Sequence[float],
                     prev_ends: Optional[Sequence[float]] = None,
                     verbose: bool = False) -> List[float]:
    """在“目标应用图标小框”里找每次打开时手指按下的时刻（秒）。

    沿用原肤色前沿的“极值/平台末端”思路，只把信号换成图标框内“朝图标方向
    运动块的内边缘”：
      - 背景 = 上一轮退出完成到本次锚点之间的逐像素中位数（手只占一小段，
        中位数仍是干净图标）；
      - 每帧按颜色差得到手块，从进框一侧数“连续被覆盖的列数”= 内边缘推进
        深度；
      - 在 [锚点-0.8s, 锚点前3帧] 内，内边缘推进到极值后停住、再回撤；极值
        附近的平台末端就是按下时刻（与 TAP_PLATEAU_* 同口径）。
    锚点前 3 帧是页面切换动画、会淹没整框，必须排除。推进不足 ICON_MIN_PEN
    列就当没看到手（返回空，交给肤色前沿兜底）。

    返回识别到的起点秒数列表；没有缓存 iconc_{key} 时返回空列表。
    """
    if isinstance(z, str):
        z = np.load(z)
    if f"iconc_{key}" not in z.files:
        return []
    fps = float(z["fps"]); T = int(z["frames"])
    flat = z[f"iconc_{key}"].astype(np.float32).reshape(T, ICON_SIZE, ICON_SIZE, 3)
    taps: List[float] = []
    for n, a in enumerate(anchors or []):
        a = float(a)
        fa = int(round(a * fps))
        lo = max(0, int(round((a - TAP_BEFORE) * fps)))
        if prev_ends is not None and n < len(prev_ends) and prev_ends[n] is not None:
            # 上一轮关闭动画还没结束时，图标框整框都在变，会被误判成“手已压住、
            # 平台在窗口开头”。起点不可能早于上一轮关闭完成，窗口从这里开始。
            lo = max(lo, int(round((float(prev_ends[n]) + 0.04) * fps)))
        hi = min(T - 1, fa - ICON_EDGE_CUT)
        b0 = int(round(((prev_ends[n] + 0.06) if prev_ends is not None
                        and n < len(prev_ends) and prev_ends[n] is not None else 0.10) * fps))
        b0 = max(0, min(b0, fa - int(0.5 * fps)))
        b1 = min(T, fa)
        if b1 - b0 < 4 or hi <= lo:
            continue
        bg = np.median(flat[b0:b1], axis=0)
        pens_r, pens_l = [], []
        for i in range(lo, hi + 1):
            col = (np.abs(flat[i] - bg).max(axis=2) > ICON_PIX_DIFF).mean(axis=0)
            ok = col >= ICON_COL_THR
            r, j = 0, ICON_SIZE - 1
            while j >= 0 and ok[j]:
                r += 1; j -= 1
            l, j = 0, 0
            while j < ICON_SIZE and ok[j]:
                l += 1; j += 1
            pens_r.append(r); pens_l.append(l)
        side = "R" if max(pens_r) >= max(pens_l) else "L"
        p = np.array(pens_r if side == "R" else pens_l, np.float32)
        ps = np.array([np.median(p[max(0, i - 1):i + 2]) for i in range(len(p))])
        m = float(ps.max())
        if verbose:
            print(f"  [{key}] 图标框锚点 {a:.3f}s: 背景{max(0, b1 - b0)}帧 进框侧{side} "
                  f"内缘最大{m:.0f}列", end="", flush=True)
        if m < ICON_MIN_PEN:
            if verbose:
                print(" -> 没看到手，交给肤色兜底", flush=True)
            continue
        idx = np.where(ps >= m - ICON_PLATEAU_TOL)[0]
        j0 = int(idx[0]); k0 = min(int(idx[-1]), j0 + ICON_PLATEAU_MAX)
        t = (lo + k0) / fps
        taps.append(t)
        if verbose:
            print(f" 平台[{j0},{k0}] -> 按下 {t:.3f}s", flush=True)
    return taps


def attach_starts(rows: List[dict], taps: Sequence[float],
                  anchors: Optional[Sequence[float]] = None,
                  fallback: Optional[Sequence[float]] = None,
                  icon_taps: Optional[Sequence[float]] = None) -> None:
    """给事件填“起始时间 start”：优先用目标应用图标小框，其次手指点击。

    图标小框只用于“进入”事件（关闭时用户点的是返回键/其他位置，框里没有
    信号）。仍然识别不到的，再用肤色前沿 / 面积兜底。识别不到就留空，绝不
    用远处的点击顶替。anchor 缺省取 row["first"]；退出事件需要传真正的切回
    主页时刻。
    """
    anchors = anchors if anchors is not None else [float(r.get("first") or 0.0) for r in rows]
    for r in rows:
        r.setdefault("start", None)

    def _floor(n: int, r: dict) -> float:
        """打开起点不能早于上一轮事件的完成时刻（上一轮还没结束，用户不可能去点图标）。
        关闭不受限：用户可能没等页面完全打开就点了关闭。"""
        if n <= 0 or not r["kind"].startswith("进入"):
            return -1e9
        return float(rows[n - 1].get("t") or 0.0) - 0.04

    used = set()
    if icon_taps:
        for n, r in enumerate(rows):
            if not r["kind"].startswith("进入"):
                continue
            a = float(anchors[n]); done = float(r.get("t") or 0.0)
            near = [t for t in icon_taps
                    if a - TAP_BEFORE <= t <= a + TAP_AFTER
                    and t >= _floor(n, r)
                    and (done <= 0 or t <= done + TAP_AFTER)
                    and t not in used]
            if near:
                t = min(near, key=lambda t: abs(t - a))
                used.add(t)
                r["start"] = round(t, 3)
                r["start_src"] = "icon"
    miss = []
    for n, r in enumerate(rows):
        if r.get("start") is not None:
            continue
        a = float(anchors[n]); done = float(r.get("t") or 0.0)
        near = [t for t in taps
                if a - TAP_BEFORE <= t <= a + TAP_AFTER
                and t >= _floor(n, r)
                and (done <= 0 or t <= done - TAP_MIN_LEAD)
                and t not in used]
        if near:
            t = min(near, key=lambda t: abs(t - a))
            used.add(t)
            r["start"] = round(t, 3)
            r["start_src"] = "tap"
        else:
            r["start"] = None
            miss.append(n)
    if fallback and miss:
        used_f = set()
        for n in miss:
            r = rows[n]
            a = float(anchors[n]); done = float(r.get("t") or 0.0)
            near = [t for t in fallback
                    if a - TAP_BEFORE <= t <= a + TAP_AFTER
                    and t >= _floor(n, r)
                    and (done <= 0 or t <= done - TAP_MIN_LEAD)
                    and t not in used_f]
            if near:
                t = min(near, key=lambda t: abs(t - a))
                used_f.add(t)
                r["start"] = round(t, 3)
                r["start_src"] = "area"


def extract_audio(video: str, sr: int = VOICE_SR) -> Tuple[np.ndarray, int]:
    """用 ffmpeg 从视频里取 16k 单声道音频，返回 (float32 [-1,1], 采样率)。

    优先用 imageio-ffmpeg 自带的 ffmpeg；没有时退回系统 PATH 里的 ffmpeg。
    """
    import subprocess
    import tempfile
    import wave

    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ff = "ffmpeg"
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", video,
                        "-vn", "-ac", "1", "-ar", str(sr), wav], check=True)
        with wave.open(wav, "rb") as w:
            n = w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        try:
            os.remove(wav)
        except OSError:
            pass
    return x, sr


def detect_voice_segments(x: np.ndarray, sr: int = VOICE_SR,
                          db_margin: float = VOICE_DB_MARGIN) -> List[Tuple[float, float, float]]:
    """能量 VAD：返回 [(起点秒, 终点秒, 峰值dB)]。

    噪声底取全片 dB 的 20% 分位；阈值 = 噪声底 + db_margin（不低于 VOICE_MIN_THR），
    带回滞（低于阈值-VOICE_HYST 才算结束），再合并短停顿、丢弃过短段。
    """
    fr = max(1, int(round(VOICE_FRAME * sr)))
    hop = max(1, int(round(VOICE_HOP * sr)))
    if len(x) < fr:
        return []
    n = 1 + (len(x) - fr) // hop
    idx = np.arange(fr)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    noise = float(np.percentile(db, 20))
    thr = max(noise + db_margin, VOICE_MIN_THR)
    hi, lo = thr, thr - VOICE_HYST
    on = False
    s = 0
    raw: List[Tuple[int, int]] = []
    for i, v in enumerate(db):
        if not on and v >= hi:
            on, s = True, i
        elif on and v < lo:
            raw.append((s, i))
            on = False
    if on:
        raw.append((s, n))
    merged: List[Tuple[int, int]] = []
    for a, b in raw:
        if merged:
            prev_t1 = (merged[-1][1] * hop + fr) / sr
            if a * hop / sr - prev_t1 < VOICE_MERGE_GAP:
                merged[-1] = (merged[-1][0], b)
                continue
        merged.append((a, b))
    out: List[Tuple[float, float, float]] = []
    for a0, b1 in merged:
        # 段尾常拖着呼吸/房间混响，能量还在阈值附近；按“峰值-18dB”把拖尾剪掉，
        # 否则“说完”的时刻会比真实晚 0.2~0.5 秒。
        seg_db = db[a0:b1]
        if len(seg_db) == 0:
            continue
        thr_tail = max(thr, float(seg_db.max()) - VOICE_TAIL_DB)
        idx = np.where(seg_db >= thr_tail)[0]
        if len(idx) == 0:
            continue
        b1 = a0 + int(idx[-1]) + 1
        t0 = a0 * hop / sr
        t1 = (b1 * hop + fr) / sr
        if t1 - t0 < VOICE_MIN_LEN:
            continue
        a = max(0, int(t0 * sr))
        b = min(len(x), int(t1 * sr))
        pk = 20.0 * np.log10(max(1e-6, float(np.sqrt(np.mean(x[a:b] ** 2)))))
        out.append((round(t0, 3), round(t1, 3), round(pk, 1)))
    return out


def attach_voice_starts(rows: List[dict],
                        segs: Sequence[Tuple[float, float, float]]) -> None:
    """给“进入”事件填语音起点：用户说完命令的那一帧（段的终点）。

    录里除了命令，还会有设备的短应答（如唤醒后说“来了”）和后置播报（“好的…”），
    它们也都是一段人声。这里按“命令句”的特征挑：
      1) 先丢掉比全片最响人声段低 VOICE_CMD_DB 以上的轻声段（翻页/呼吸/噪声，
         否则会把 0.1 秒的杂音当成“说完”）；
      2) 每一轮只在本轮首次变化之前找，取窗口内最响的一段，再取“与它相差
         不超过 6dB、且不短于 0.45s”的第一段——短应答和较晚的播报会被跳过；
      3) 同一段不能配给两轮（避免上一轮的误检轮把命令抢走）。
    识别不到就留空，不猜。
    """
    if not segs:
        for r in rows:
            if r["kind"].startswith("进入"):
                r["start"] = None
        return
    loud = max(s[2] for s in segs)
    segs = [s for s in segs if s[2] >= loud - VOICE_CMD_DB]
    used = set()
    for r in rows:
        if not r["kind"].startswith("进入"):
            continue
        first = float(r["first"])
        cand = [s for s in segs if s[1] <= first + 0.12 and s not in used]
        if not cand:
            r["start"] = None
            continue
        pk = max(s[2] for s in cand)
        good = [s for s in cand if s[2] >= pk - 6.0 and (s[1] - s[0]) >= 0.45]
        seg = good[0] if good else max(cand, key=lambda s: (s[2], s[1]))
        used.add(seg)
        r["start"] = round(float(seg[1]), 3)      # 说完的时刻
        r["voice"] = (round(float(seg[0]), 3), round(float(seg[1]), 3))


def extract_events_by_pages(npz: str, labels: dict, params: Optional[dict] = None,
                            verbose: bool = False, with_start: bool = True,
                            with_close_start: bool = True) -> dict:
    """关键页判定：主页↔应用（加载页/子页均属应用内），稳定 3 帧才切换。

    逐帧族别：cls==1 → 主页；cls>=2 → 应用；未命中的帧比较“到主页模板”与
    “到应用模板”的最近距离，赢家要近出 FAM_MARGIN 才算数，否则不投票、保持原
    状态。切换动画的中段两族距离都很远且几乎相等，若按“谁略小算谁”会让状态在
    过渡里反复翻转（出现 0.1 秒的假轮次）。命中时刻会再用帧间差后移到“画面停住”
    的第一帧（模板常在淡入开始时命中）。

    with_start=False 时不识别“起始（手指点击）”，事件里不出现 start 字段，
    报告/CSV 也随之保持原来的列（用于从屏幕边缘滑动返回、不是点按的设备）。
    """
    p = dict(DEFAULTS)
    if params:
        p.update(params)
    z = np.load(npz)
    fps = float(z["fps"]); T = int(z["frames"])
    rois = json.loads(str(z["rois"][0]))
    res = {}
    for key in rois:
        cls, tpl = classify_pages(z, labels, key)
        flat32 = z[f"desc32_{key}"].astype(np.float32)
        dh, da = _family_distance(flat32, tpl)
        dem = flat32 - flat32.mean(axis=1, keepdims=True)
        fdd = np.abs(np.diff(dem, axis=0)).mean(axis=1)
        fam = np.zeros(T, np.int8)                     # 0=未知/过渡 1=主页 2=应用
        fam[cls == 1] = 1
        fam[cls >= 2] = 2
        unk = cls == -1
        fam[unk & (dh + FAM_MARGIN <= da)] = 1
        fam[unk & (da + FAM_MARGIN <= dh)] = 2

        changes, cur, i = [], 1, 0
        while i < T:
            f = int(fam[i])
            if f and f != cur and _stable(fam, i, 3):
                changes.append((i, f))
                cur = f
                i += 1
            else:
                i += 1

        rows, anchors, app_start = [], [], None
        load_only = []          # 只到加载页、没等到内容页的进入行（下标）
        for idx, f in changes:
            if f == 2:
                app_start = idx
            elif app_start is not None:
                # 进入完成 = 应用段内首个内容页（cls>=3）；没有内容页就用
                # 最后一个加载页帧。若这一段全是/停在加载页（cls==2），说明
                # 应用没真正打开：把完成时刻定在最后一个加载页帧（用户等到
                # 这里才放弃/关闭），避免把“加载中”当成已打开、打开耗时只
                # 剩 0.1~0.2s；随后再按关闭点击时刻钳制（见下方 load_only）。
                ca, j = None, app_start
                while j < idx:
                    if cls[j] >= 3:
                        ca = j
                        break
                    j += 1
                hi = ca if ca is not None else idx
                loads = [q for q in range(app_start, hi) if cls[q] == 2]
                lf = loads[0] if loads else None          # 加载页首次出现
                if ca is not None:
                    done = _settle_frame(fdd, ca, idx)
                    app_t = done
                else:
                    done = loads[-1] if loads else app_start
                    # 只有加载页、没有内容页：应用页并没有出现，留空
                    app_t = None if loads else app_start
                rows.append(dict(t=round(done / fps, 3), kind="进入完成",
                                 first=round(app_start / fps, 3),
                                 last=round(done / fps, 3),
                                 dur=round((done - app_start) / fps, 3),
                                 load=round(lf / fps, 3) if lf is not None else None,
                                 app=round(app_t / fps, 3) if app_t is not None else None))
                if ca is None:
                    load_only.append(len(rows) - 1)
                anchors.append(app_start / fps)
                xf = _settle_frame(fdd, idx, T)
                rows.append(dict(t=round(xf / fps, 3), kind="退出完成",
                                 first=round(app_start / fps, 3),
                                 last=round(xf / fps, 3),
                                 dur=round((xf - app_start) / fps, 3)))
                anchors.append(idx / fps)      # 退出：切回主页的第一帧
                app_start = None
        # 录像在“应用内”结束时，仍输出这一次打开（没有对应退出）。
        # 语音命令测速经常只录到应用打开就停止，不能因此丢掉这一轮。
        if app_start is not None:
            ca, j = None, app_start
            while j < T:
                if cls[j] >= 3:
                    ca = j
                    break
                j += 1
            hi = ca if ca is not None else T
            loads = [q for q in range(app_start, hi) if cls[q] == 2]
            lf = loads[0] if loads else None
            if ca is not None:
                done = _settle_frame(fdd, ca, T)
                app_t = done
            else:
                done = loads[-1] if loads else app_start
                app_t = None if loads else app_start
            rows.append(dict(t=round(done / fps, 3), kind="进入完成",
                             first=round(app_start / fps, 3),
                             last=round(done / fps, 3),
                             dur=round((done - app_start) / fps, 3),
                             load=round(lf / fps, 3) if lf is not None else None,
                             app=round(app_t / fps, 3) if app_t is not None else None))
            if ca is None:
                load_only.append(len(rows) - 1)
            anchors.append(app_start / fps)
        # 起始时刻（手指点击）只加字段，不改完成时刻；可选
        if with_start:
            icons = {}
            if "icons" in z.files:
                try:
                    icons = json.loads(str(z["icons"][0]))
                except (ValueError, IndexError, TypeError):
                    icons = {}
            ic_taps = []
            ent_n = [n for n, r in enumerate(rows) if r["kind"].startswith("进入")]
            if key in icons and ent_n:
                sub_anchors = [anchors[n] for n in ent_n]
                sub_prev = [rows[n - 1]["t"] if n > 0 else None for n in ent_n]
                ic_taps = detect_icon_taps(z, key, sub_anchors, sub_prev, verbose=verbose)
                if verbose and ic_taps:
                    print(f"  [{key}] 图标小框识别到 {len(ic_taps)}/{len(ent_n)} 次点击", flush=True)
            attach_starts(rows, detect_taps(z, key), anchors,
                          fallback=detect_area_taps(z, key), icon_taps=ic_taps)
            # 加载页超时轮：用户没等到应用打开就点了关闭。若“打开结束”被推到
            # 关闭动作之后（最后一个加载帧晚于关闭点击），钳到关闭起点：
            # 打开耗时 = 用户放弃前实际等待的时间，且不会出现“打开结束晚于
            # 关闭起始”的顺序倒挂。
            for n in load_only:
                if n + 1 >= len(rows) or not rows[n + 1]["kind"].startswith("退出"):
                    continue
                cs = rows[n + 1].get("start")
                e = rows[n]
                if cs is not None and float(cs) < float(e["t"]):
                    e["t"] = round(float(cs), 3)
                    e["last"] = e["t"]
                    e["dur"] = round(e["t"] - float(e["first"]), 3)
            # 关闭方式不是点按（如边缘滑动返回）时：只保留打开的点击起点，
            # 去掉退出的起点，报告里关闭耗时留空，打开的两个耗时不受伤。
            if not with_close_start:
                for r in rows:
                    if r["kind"].startswith("退出"):
                        r.pop("start", None)
        if verbose:
            n_enter = sum(1 for r in rows if r["kind"].startswith("进入"))
            print(f"  [{key}] 关键页判定：{len(rows)} 个事件（{n_enter} 次打开）", flush=True)
        res[key] = rows
    return res


def extract_events(npz: str, params: Optional[dict] = None, verbose: bool = False) -> dict:
    """返回 {"L": [ {t, kind, first, last, dur}, ... ], "R": [...] }"""
    p = dict(DEFAULTS)
    if params:
        p.update(params)
    z = np.load(npz)
    rois = json.loads(str(z["rois"][0]))
    res = {}
    for key in rois:
        r, nc, desc, skin, fps, T, G, diff = _prep(z, key, p)
        vis = skin < p["skin"]
        segs = _segments(r, nc, fps, T, p)
        g = int(p["guard"] * fps)
        cand, seen = [], set()
        for idx, (s, last, done) in enumerate(segs):
            if done in seen:
                continue
            seen.add(done)
            prev_done = segs[idx - 1][2] if idx > 0 else 0
            next_start = segs[idx + 1][0] if idx + 1 < len(segs) else T
            pre_a = max(prev_done + 2, s - int(0.45 * fps))
            pre_b = max(pre_a + 2, s - g)
            post_a = done + g
            post_b = min(next_start - 2, done + g + int(0.55 * fps))
            if post_b - post_a < 3:
                post_b = post_a + 3
            cand.append(dict(s=s, last=last, done=done,
                             end=_stable_end(diff, vis, last, next_start),
                             before=_seg_state(desc, skin, pre_a, pre_b, p, G),
                             after=_seg_state(desc, skin, post_a, min(T, post_b), p, G)))
        for i in range(len(cand) - 1):
            cand[i]["next_before"] = cand[i + 1]["before"]
        if cand:
            cand[-1]["next_before"] = None
        home = _seg_state(desc, skin, 0, int(1.2 * fps), p, G)
        if home is None:
            res[key] = []
            continue

        # 噪声基线：相邻两段之间的“稳定画面”距离（同屏漂移）
        gaps = []
        for i in range(len(cand) - 1):
            a, b = cand[i]["after"], cand[i + 1]["before"]
            if a is not None and b is not None:
                gaps.append(float(np.abs(a - b).mean()))
        noise = float(np.median(gaps)) if gaps else 3.0
        tau = max(8.0, 3.0 * noise)

        # v3.1：运行时 home 参考 + 相对距离方向判定（v2，已三个视频验证），
        # 加"同向延续合并"：打开/退出常是多段过渡（主屏→加载页→应用、
        # 应用→过渡页→主屏），紧邻的同向后续段视为同一过程的延续，
        # 完成时刻更新到后段，避免完成点落在加载页/过渡页上（偏早）。
        # 注：曾试验"贴近主屏"的绝对阈值三态分类，因主屏图标轮换高亮
        # 导致主屏自身帧间差异(14~20+)与应用界面重叠而失败，勿再尝试。
        ref = home
        rows, cur = [], "home"
        enter_cand = None
        round_home = None
        for c in cand:
            if c["before"] is None or c["after"] is None:
                continue
            dpre = float(np.abs(c["before"] - ref).mean())
            dpost = float(np.abs(c["after"] - ref).mean())
            if cur == "home":
                # 主屏参考随轮播漂移：以本段开始前的稳定画面为当前主屏
                ref = c["before"]
                dpre = 0.0
                dpost = float(np.abs(c["after"] - c["before"]).mean())
            if max(dpre, dpost) < tau:
                if verbose:
                    print(f"  [{key}] drop {c['s'] / fps:7.3f}s -> 同屏噪声 ({max(dpre, dpost):.1f}<{tau:.1f})")
                continue
            kind = "进入完成" if dpost >= dpre else "退出完成"
            st = "app" if kind == "进入完成" else "home"
            # 事件级一致性校验（8×8 状态距离，忽略时长，快速开关同样适用）：
            # 进入 = 从主屏出发、且停下画面要一直留到下一次退出前；
            # 退出 = 从应用页出发、且停下后确实回到主屏。
            # 例：主屏图标轮换/翻页被误判为进入时，其"应用页"到下一个
            # 退出前就变回主屏，与下一段前状态的距离明显偏大，据此剔除。
            nb = c.get("next_before")
            if cur == "app" and round_home is not None and st == "home":
                # 应用内页面切换（典型：加载页 → 内容页）：
                # 变化停下后仍远离“本轮开始时的主屏”，说明没有退出。
                # 变化大则把进入完成时刻后移到新页面（跳过加载页），
                # 变化小则视为应用内动画忽略。
                dback = float(np.abs(round_home - c["after"]).mean())
                if dback > ROUND_BACK_TOL:
                    chg = float(np.abs(c["before"] - c["after"]).mean())
                    if chg >= APP_PAGE_MIN and rows and rows[-1]["kind"].startswith("进入"):
                        rows[-1]["t"] = round((c["end"] if c["end"] is not None else c["done"] + 1) / fps, 3)
                        rows[-1]["last"] = round(c["last"] / fps, 3)
                        rows[-1]["dur"] = round((c["last"] - c["s"]) / fps, 3)
                        if verbose:
                            print(f"  [{key}] merge {c['s'] / fps:7.3f}s -> 进入完成 应用内页面切换"
                                  f" (完成后移到 {rows[-1]['t']:.3f}s)")
                    elif verbose:
                        print(f"  [{key}] drop {c['s'] / fps:7.3f}s -> 应用内动画 (未回主屏 {dback:.1f}>{ROUND_BACK_TOL:.0f})")
                    continue
            if st == "app":
                if dpre > HOME_TOL:
                    if verbose:
                        print(f"  [{key}] drop {c['s'] / fps:7.3f}s -> 假进入 (起点离主屏 {dpre:.1f}>{HOME_TOL:.0f})")
                    continue
                if nb is not None and float(np.abs(c["after"] - nb).mean()) > PERSIST_TOL:
                    if verbose:
                        print(f"  [{key}] drop {c['s'] / fps:7.3f}s -> 假进入 (页面未留到退出前 {float(np.abs(c['after'] - nb).mean()):.1f}>{PERSIST_TOL:.0f})")
                    continue
            else:
                if dpost > HOME_TOL:
                    if verbose:
                        print(f"  [{key}] drop {c['s'] / fps:7.3f}s -> 假退出 (停下后离主屏 {dpost:.1f}>{HOME_TOL:.0f})")
                    continue
                if dpre < APP_MIN:
                    if verbose:
                        print(f"  [{key}] drop {c['s'] / fps:7.3f}s -> 假退出 (起点仍在主屏 {dpre:.1f}<{APP_MIN:.0f})")
                    continue
            if st == cur:
                # 与上一事件同向：间隔近 → 过渡链延续，完成时刻后移到本段
                merged = False
                if rows:
                    prev = rows[-1]
                    if prev["kind"].startswith(kind[:2]) and \
                            c["s"] - int(prev["last"] * fps) < int(1.2 * fps):
                        prev["t"] = round((c["end"] if c["end"] is not None else c["done"] + 1) / fps, 3)
                        prev["last"] = round(c["last"] / fps, 3)
                        prev["dur"] = round((c["last"] - c["s"]) / fps, 3)
                        if st == "home":
                            ref = c["after"]
                            prev["_cand"] = c
                        else:
                            prev["_cand_last"] = c
                        merged = True
                        if verbose:
                            print(f"  [{key}] merge {c['s'] / fps:7.3f}s -> {prev['kind']} 延续 (完成时刻更新为 {prev['t']:.3f}s)")
                if not merged and verbose:
                    print(f"  [{key}] drop {c['s'] / fps:7.3f}s -> {kind} (状态连续={cur})")
                continue
            cur = st
            if st == "home":
                # 整轮校验：真实一轮“主屏 -> 退出前画面”的总变化应明显大于
                # 主屏自身翻页/图标轮播（实测翻页≈18，真实应用≥27）。
                # 主屏轮播会形成 进入+退出 的假轮次，这里整轮撤销。
                if rows and rows[-1]["kind"].startswith("进入") and enter_cand is not None:
                    d_app = float(np.abs(enter_cand["before"] - c["before"]).mean())
                    if d_app < ROUND_CHANGE_MIN:
                        if verbose:
                            print(f"  [{key}] drop {enter_cand['s'] / fps:7.3f}s~{c['s'] / fps:7.3f}s "
                                  f"-> 假轮次 (主屏翻页 {d_app:.1f}<{ROUND_CHANGE_MIN:.0f})")
                        rows.pop()
                        cur = "home"
                        ref = c["after"]
                        enter_cand = None
                        continue
                ref = c["after"]
            row = dict(t=round((c["end"] if c["end"] is not None else c["done"] + 1) / fps, 3),
                       kind=kind,
                       first=round(c["s"] / fps, 3),
                       last=round(c["last"] / fps, 3),
                       dur=round((c["last"] - c["s"]) / fps, 3))
            if st == "app":
                row["_cand_last"] = c
            else:
                row["_cand"] = c
            rows.append(row)
            if st == "app":
                enter_cand = c
                round_home = c["before"]
            else:
                enter_cand = None
                round_home = None
            if verbose:
                print(f"  [{key}] event {c['s'] / fps:7.3f}s -> {kind}")
        _refine_completion(rows, desc, fps, G, key, verbose)
        for r in rows:
            r.pop("_cand", None)
            r.pop("_cand_last", None)
        res[key] = rows
    return res


# ----------------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------------
def events_to_pairs(events: List[dict]) -> List[dict]:
    """把交替的进入/退出事件配对成轮次。"""
    rounds, i = [], 0
    while i < len(events):
        e = events[i]
        if e["kind"].startswith("进入"):
            nxt = events[i + 1] if i + 1 < len(events) else None
            if nxt and nxt["kind"].startswith("退出"):
                rounds.append(dict(enter=e, exit=nxt, dwell=round(nxt["t"] - e["t"], 3)))
                i += 2
            else:
                rounds.append(dict(enter=e, exit=None, dwell=None))
                i += 1
        else:
            rounds.append(dict(enter=None, exit=e, dwell=None))
            i += 1
    return rounds


def dump_csv(events: dict, out_csv: str) -> str:
    import csv
    has_start = any("start" in e for rows in events.values() for e in rows)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        head = ["设备", "序号", "类型", "完成时间(s)", "首次变化(s)", "最后变化(s)", "变化时长(s)"]
        if has_start:
            head.append("起始(s)")
        w.writerow(head)
        for dev, rows in events.items():
            for i, e in enumerate(rows, 1):
                line = [dev, i, e["kind"], e["t"], e["first"], e["last"], e["dur"]]
                if has_start:
                    line.append(e.get("start"))
                w.writerow(line)
    return out_csv


def _tc(t, fps: float):
    """秒 -> 剪映进度条样式 HH:MM:SS:FF（FF 为该秒内帧号）。"""
    if t is None:
        return None
    fr = max(1, int(round(fps)))
    n = int(round(float(t) * fr))
    ff = n % fr
    s = n // fr
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


def write_report(events: dict, fps: float, out_xlsx: str,
                 manual: Optional[dict] = None,
                 labels: Optional[dict] = None,
                 start_source: str = "tap") -> str:
    """生成 Excel：轮次汇总 / 全部事件 / 人工对比（可选）/ 说明

    start_source="tap" 为手指点击起点，"voice" 为语音命令说完的起点，
    只影响“说明”页的口径描述，列结构不变。
    """
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    labels = labels or {}
    thin = Side(style="thin", color="BFBFBF")
    bd = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor="4472C4")
    red = PatternFill("solid", fgColor="FFC7CE")
    yel = PatternFill("solid", fgColor="FFEB9C")

    def style_header(ws, ncol, height=32):
        for c in range(1, ncol + 1):
            cell = ws.cell(1, c)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = head_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = bd
        ws.row_dimensions[1].height = height
        ws.freeze_panes = "A2"

    wb = openpyxl.Workbook()
    # 关键页法的事件带“起始”（手指点击）字段；旧 8×8 法没有，旧报告不加空列
    has_start = any("start" in e for rows in events.values() for e in rows)

    # --- Sheet1 轮次汇总 ---
    ws = wb.active
    ws.title = "轮次汇总"
    devs = list(events)
    fr = max(1, int(round(fps)))
    if start_source == "voice" and has_start:
        # 语音模式只测“说完命令 → 打开完成”，不再输出关闭列
        head = ["设备", "测试轮次",
                "语音-起始(说完)(s)", "打开-结束(s)", "响应时长(秒)",
                "语音-起始帧@60", "打开-结束帧@60",
                f"语音-起始(时码@{fr})", f"打开-结束(时码@{fr})"]
        ws.append(head)
        style_header(ws, len(head))
        for dev in devs:
            enters = [e for e in events[dev] if e["kind"].startswith("进入")]
            for i, e in enumerate(enters, 1):
                se, oe = e.get("start"), e["t"]
                row = [f"{dev} {labels.get(dev, '')}".strip(), i,
                       se, oe,
                       round(oe - se, 3) if se is not None else None,
                       round(se * 60) if se is not None else None,
                       round(oe * 60),
                       _tc(se, fps), _tc(oe, fps)]
                ws.append(row)
                for c in range(1, len(head) + 1):
                    ws.cell(ws.max_row, c).border = bd
                    if c > 1:
                        ws.cell(ws.max_row, c).alignment = Alignment(horizontal="center")
                for c in (3, 4, 5):
                    ws.cell(ws.max_row, c).number_format = "0.000"
        widths = [22, 10, 20, 14, 13, 15, 15, 20, 18]
    else:
        if has_start:
            # 两种口径并列：加载页首次出现、应用页稳定出现（都从手指点下算起）。
            # 顺序与“应用开启退出响应时间”表一致，帧/时码复核列统一放在后面
            head = ["设备", "测试轮次",
                    "打开-起始时间", "加载页-时间", "点击→加载页(秒)",
                    "应用页-时间", "点击→应用页(秒)",
                    "关闭-起始时间", "关闭-结束时间", "关闭耗时(秒)",
                    "打开-起始帧@60", "加载页帧@60", "应用页帧@60",
                    "关闭-起始帧@60", "关闭-结束帧@60",
                    f"打开-起始(时码@{fr})", f"加载页(时码@{fr})",
                    f"应用页(时码@{fr})",
                    f"关闭-起始(时码@{fr})", f"关闭-结束(时码@{fr})"]
        else:
            head = ["设备", "轮次", "进入完成(s)", "进入完成帧@60",
                    "退出完成(s)", "退出完成帧@60", "界面停留(s)",
                    f"进入完成(时码@{fr})", f"退出完成(时码@{fr})"]
        ws.append(head)
        style_header(ws, len(head))
        for dev in devs:
            for i, rp in enumerate(events_to_pairs(events[dev]), 1):
                e, x = rp["enter"], rp["exit"]
                if has_start:
                    se = e.get("start") if e else None
                    sx = x.get("start") if x else None
                    li = e.get("load") if e else None
                    ae = e.get("app") if e else None
                    ox = x["t"] if x else None
                    row = [f"{dev} {labels.get(dev, '')}".strip(), i,
                           se,
                           li, round(li - se, 3) if (li is not None and se is not None) else None,
                           ae, round(ae - se, 3) if (ae is not None and se is not None) else None,
                           sx, ox, round(ox - sx, 3) if (ox is not None and sx is not None) else None,
                           round(se * 60) if se is not None else None,
                           round(li * 60) if li is not None else None,
                           round(ae * 60) if ae is not None else None,
                           round(sx * 60) if sx is not None else None,
                           round(ox * 60) if ox is not None else None,
                           _tc(se, fps), _tc(li, fps), _tc(ae, fps),
                           _tc(sx, fps), _tc(ox, fps)]
                else:
                    row = [f"{dev} {labels.get(dev, '')}".strip(), i,
                           e["t"] if e else None, round(e["t"] * 60) if e else None,
                           x["t"] if x else None, round(x["t"] * 60) if x else None,
                           rp["dwell"],
                           _tc(e["t"], fps) if e else None, _tc(x["t"], fps) if x else None]
                ws.append(row)
                for c in range(1, len(head) + 1):
                    ws.cell(ws.max_row, c).border = bd
                    if c > 1:
                        ws.cell(ws.max_row, c).alignment = Alignment(horizontal="center")
                if has_start:
                    for c in range(3, 11):
                        ws.cell(ws.max_row, c).number_format = "0.000"
                else:
                    for c in (3, 5, 7):
                        ws.cell(ws.max_row, c).number_format = "0.000"
        widths = ([22, 10, 13, 13, 14, 13, 14, 13, 13, 12,
                   15, 15, 15, 15, 15, 17, 17, 17, 17, 17] if has_start
                  else [22, 7, 13, 15, 13, 15, 13, 17, 17])
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    # --- Sheet2 全部事件 ---
    ws2 = wb.create_sheet("全部事件")
    head2 = ["设备", "序号", "类型", "首次变化(s)", "最后变化(s)", "变化时长(s)",
             "完成(s)", "完成帧@60", f"完成(时码@{fr})"]
    if has_start:
        head2.append("起始(s)")
    ws2.append(head2)
    style_header(ws2, len(head2))
    for dev in devs:
        for i, e in enumerate(events[dev], 1):
            row = [dev, i, e["kind"], e["first"], e["last"], e["dur"], e["t"],
                   round(e["t"] * 60), _tc(e["t"], fps)]
            if has_start:
                row.append(e.get("start"))
            ws2.append(row)
            for c in range(1, len(head2) + 1):
                ws2.cell(ws2.max_row, c).border = bd
                if c > 1:
                    ws2.cell(ws2.max_row, c).alignment = Alignment(horizontal="center")
            ws2.cell(ws2.max_row, 7).number_format = "0.000"
            if has_start:
                ws2.cell(ws2.max_row, 10).number_format = "0.000"
    widths2 = [10, 7, 11, 13, 13, 12, 11, 13, 17] + ([11] if has_start else [])
    for i, w in enumerate(widths2, 1):
        ws2.column_dimensions[get_column_letter(i)].width = w

    # --- Sheet3 人工对比（可选） ---
    if manual:
        ws3 = wb.create_sheet("人工对比")
        ws3.append(["标记", "设备", "类型", "自动(s)", "自动帧@60", "人工(s)", "人工帧@60",
                    "误差(帧)", "误差(ms)", "判定"])
        style_header(ws3, 10)
        n = 2
        for dev in devs:
            for i, e in enumerate(events[dev], 1):
                key = f"{dev}{i}"
                if key not in manual:
                    continue
                tm = manual[key]
                fa, fm = round(e["t"] * 60), round(tm * 60)
                df = fa - fm
                judge = "一致" if abs(df) <= 2 else ("轻微" if abs(df) <= 5 else "需复核")
                ws3.append([key, dev, e["kind"], e["t"], fa, round(tm, 3), fm,
                            f"=E{n}-G{n}", f"=ROUND((D{n}-F{n})*1000,1)", judge])
                for c in range(1, 11):
                    ws3.cell(n, c).border = bd
                    if c > 1:
                        ws3.cell(n, c).alignment = Alignment(horizontal="center")
                if abs(df) > 5:
                    for c in (8, 9, 10):
                        ws3.cell(n, c).fill = red
                elif abs(df) > 2:
                    for c in (8, 9, 10):
                        ws3.cell(n, c).fill = yel
                n += 1
        errs = [round(events[d][i - 1]["t"] * 60) - round(manual[f"{d}{i}"] * 60)
                for d in devs for i in range(1, len(events[d]) + 1) if f"{d}{i}" in manual]
        if errs:
            a = np.array(errs, dtype=float)
            ws3.append([])
            for k, v in (("样本数", len(a)), ("帧误差均值", round(a.mean(), 2)),
                         ("帧误差中位数", float(np.median(a))), ("最大绝对误差(帧)", int(np.abs(a).max())),
                         ("±1 帧内", f"{int((np.abs(a) <= 1).sum())}/{len(a)}"),
                         ("±2 帧内", f"{int((np.abs(a) <= 2).sum())}/{len(a)}")):
                ws3.append([k, v])
                ws3.cell(ws3.max_row, 1).font = Font(bold=True)
        for i, w in enumerate([9, 10, 11, 10, 12, 10, 12, 10, 11, 9], 1):
            ws3.column_dimensions[get_column_letter(i)].width = w

    # --- Sheet4 说明 ---
    ws4 = wb.create_sheet("说明")
    if has_start and start_source == "voice":
        start_note = ("开始时刻（语音）",
                      "用户说完语音命令的时刻：从视频音轨做能量 VAD 找人声段，"
                      "按能量/时长挑出你的命令句（设备的短应答如“来了”、后置播报会被跳过），"
                      "取命令句的末尾；识别不到的留空，需人工在剪映补")
    elif has_start:
        start_note = ("开始时刻", "手指按下屏幕的时刻：优先用目标应用图标小框内“运动块朝图标方向"
                                  "内边缘”的极值/平台末端（推进-停住-回撤）；没框图标时退回 "
                                  "32×32 肤色通道前沿折返。只匹配“首次变化前 0.8s 内最近一次"
                                  "点击”，识别不到的留空，需人工在剪映补")
    else:
        start_note = ("开始时刻（未启用）", "本视频未启用自动识别起始时间（适合从屏幕边缘滑动返回的设备），"
                                            "本表只给完成时刻；开始时刻需人工在剪映标记后填入")
    notes = [
        ("两种耗时口径", "点击→加载页 = 手指按下 → 加载页首次出现（这一轮没标/没匹配到"
                        "加载页时留空）；点击→应用页 = 手指按下 → 应用内容页稳定出现"
                        "（完全进入应用）。两者都以手指点下屏幕为起点"),
        ("完成时刻口径", "首个连续 6 帧内所有可见格帧间差都 <8 的帧；忽略低幅拖尾动画"),
        ("帧号口径", f"视频实际 {fps:.4f} fps；表中帧号按 60fps 换算，便于与剪映时间轴直接比对"),
        ("时码口径", f"HH:MM:SS:FF 按视频 {fr}fps 换算，FF=该秒内帧号，可直接对照剪映进度条"),
        start_note,
        ("判定阈值", "P90/中位数请用“轮次汇总”里的耗时列自行计算；不建议只报均值"),
        ("误检过滤", "已过滤应用内部动画（如换表情、跑马灯）造成的伪事件：要求前后状态真的 home<->app 翻转"),
        ("手部遮挡", "YCrCb 肤色掩膜，被手遮住的网格不计入变化判定"),
        ("复算", "调整阈值后只需重跑 events 子命令，不必重新解码视频"),
    ]
    ws4.append(["项目", "说明"])
    style_header(ws4, 2, height=24)
    for k, v in notes:
        ws4.append([k, v])
        ws4.cell(ws4.max_row, 1).font = Font(bold=True)
        ws4.cell(ws4.max_row, 2).alignment = Alignment(wrap_text=True, vertical="center")
        for c in (1, 2):
            ws4.cell(ws4.max_row, c).border = bd
    ws4.column_dimensions["A"].width = 16
    ws4.column_dimensions["B"].width = 88

    os.makedirs(os.path.dirname(os.path.abspath(out_xlsx)) or ".", exist_ok=True)
    wb.save(out_xlsx)
    return out_xlsx


def verify_images(video: str, events: dict, rois: Dict[str, tuple], outdir: str,
                  samples: int = 3, width: int = 300) -> List[str]:
    """为每个设备的若干事件生成“前 0.35s / 完成 / 后 0.45s”三联图，用于目视确认。"""
    os.makedirs(outdir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    for dev, rows in events.items():
        if dev not in rois or not rows:
            continue
        idxs = np.linspace(0, len(rows) - 1, min(samples, len(rows))).round().astype(int)
        fr0 = _grab(cap, int(round(rows[0]["t"] * fps)))
        crop0 = roi_crop(fr0, rois[dev]) if fr0 is not None else np.zeros((2, 2, 3), np.uint8)
        ch = max(1, int(width * crop0.shape[0] / max(1, crop0.shape[1])))
        sheet = np.zeros((ch * len(idxs), width * 3, 3), np.uint8)
        for i, ix in enumerate(idxs):
            e = rows[ix]
            for j, dt in enumerate((-0.35, 0.0, 0.45)):
                fr = _grab(cap, int(round(max(0.0, e["t"] + dt) * fps)))
                if fr is None:
                    continue
                crop = roi_crop(fr, rois[dev])
                if crop.size == 0:
                    continue
                tile = cv2.resize(crop, (width, ch))
                cv2.putText(tile, f"{dev}{ix + 1} {e['kind'][:2]} {e['t'] + dt:.2f}s",
                            (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
                sheet[i * ch:(i + 1) * ch, j * width:(j + 1) * width] = tile
        p = os.path.join(outdir, f"verify_{dev}.png")
        cv2.imwrite(p, sheet)
        out.append(p)
    cap.release()
    return out


# ----------------------------------------------------------------------------
# 剪映草稿标记读取（可选，用于人工对比）
# ----------------------------------------------------------------------------
def _jy_install_dir(jy_exe: str) -> Optional[str]:
    """从 exe 同目录的 .env 里读 JY_INSTALL_DIR（剪映安装目录，含 videoeditor.dll）。"""
    envp = os.path.join(os.path.dirname(os.path.abspath(jy_exe)), ".env")
    if not os.path.exists(envp):
        return None
    for line in open(envp, encoding="utf-8", errors="ignore"):
        if line.strip().startswith("JY_INSTALL_DIR"):
            v = line.split("=", 1)[1].strip().strip('"').strip("'")
            return v or None
    return None


def decrypt_draft(draft_dir: str, jy_exe: str, out_dir: str, jy_dir: Optional[str] = None) -> str:
    """解密草稿到 out_dir。

    注意：不做目录删除。jy-draftc 会直接覆盖同名文件，而 read_marks 只读
    draft_content.json，所以复用同一目录是安全的（删除反而容易误伤）。
    """
    os.makedirs(out_dir, exist_ok=True)
    # -o 必须是绝对路径：subprocess 的 cwd 在 exe 目录，相对路径会落到 exe 旁边
    cmd = [jy_exe, "-dc", draft_dir, "-o", os.path.abspath(out_dir), "-f"]
    if jy_dir:
        cmd += ["--jy-dir", jy_dir]
    r = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(jy_exe)),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0 or not os.path.exists(os.path.join(out_dir, "draft_content.json")):
        msg = (r.stderr or r.stdout or b"").decode("utf-8", "ignore")[-400:]
        raise SystemExit(f"草稿解密失败（返回码 {r.returncode}）：{draft_dir}\n{msg}")
    return out_dir


def read_marks(dec_dir: str) -> Dict[str, float]:
    """读取剪映草稿里的时间轴标记 + 片段标记，返回 {标题: 秒}"""
    p = os.path.join(dec_dir, "draft_content.json")
    d = json.load(open(p, encoding="utf-8"))
    marks = {}
    for m in (d.get("time_marks", {}) or {}).get("mark_items", []) or []:
        t = str(m.get("title", "")).strip()
        if t:
            marks[t] = m["time_range"]["start"] / 1e6
    for mat in (d.get("materials", {}) or {}).get("time_marks", []) or []:
        for m in mat.get("mark_items", []) or []:
            t = str(m.get("title", "")).strip()
            if t and t not in marks:
                marks[t] = m["time_range"]["start"] / 1e6
    return marks
