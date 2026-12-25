# -*- coding: utf-8 -*-
"""标记锚定完成点提取（v3：加类型门）
以人工开始标记为锚、逐帧定位完成点：
  打开完成 = 点击后(有变化爆发),画面距离"本轮关闭前内容页"<13 的首帧
  关闭完成 = 点击后(有变化爆发),画面完全静止(nc<=1 连续3帧)且
             更贴近"下一轮打开前主屏"的首帧
适用:带加载页/渐变过渡/快速连拍的素材。含逐级降级与人工复核标记。

v3：若缓存含 16×16 结构描述子（scan 新格式），打开完成额外过一道"类型门"——
该帧必须更贴近内容页参考、而不是主屏参考，否则继续往后找；全部不达标时
回退到首个满足旧准则的帧并打 `开:TYPE?`，供人工复核。8×8 计时结果本身不变。"""
import numpy as np, sys, json, argparse
sys.path.insert(0, r'C:/Users/Huawei02/WorkBuddy/bench-toolkit')
import benchlib as bl

OPEN_THR = 13.0    # 内容页接受阈值（8×8 描述子尺度，沿用基线）
GATE_RATIO = 1.25  # 类型门：主屏距离须 > 内容距离 × 该倍数


def _same_block(j, i, blocks):
    s = 0
    for size in blocks:
        if s <= i < s + size:
            return s <= j < s + size
        s += size
    return False


def guided(sig_path, marks_path, blocks, verbose=True):
    z = np.load(sig_path)
    p = dict(bl.DEFAULTS)
    r, nc, desc, skin, fps, T, G, _ = bl._prep(z, 'L', p)
    vis = skin < p['skin']
    ext = bl._prep16(z, 'L', p)
    if verbose:
        print('[desc] ' + ('8×8 计时 + 16×16 类型门' if ext is not None else '8×8（缓存无 desc16，不启用类型门）'))
    marks = json.load(open(marks_path, encoding='utf-8'))
    ms = sorted(marks.items(), key=lambda kv: kv[1])
    if len(ms) % 2:
        raise SystemExit(f'标记数 {len(ms)} 为奇数,无法配对')
    pairs = [(ms[2*i][1], ms[2*i+1][1]) for i in range(len(ms)//2)]
    n = len(pairs)
    assert sum(blocks) == n, f'块大小 {blocks} 与轮数 {n} 不符'

    def fr(t): return max(0, min(T - 1, int(round(t * fps))))

    # 参考帧: 关闭前3帧=内容页; 下一轮打开前3帧=主屏(最后一轮用片尾)
    ref_app = [desc[fr(tc) - 3] for (_, tc) in pairs]
    next_O = [pairs[i+1][0] if i + 1 < n else None for i in range(n)]
    ref_home = [desc[fr(next_O[i]) - 3] if next_O[i] is not None else desc[T - 6]
                for i in range(n)]

    def dv(f, ref):
        v = vis[f]
        return float(np.abs(desc[f][v] - ref[v]).mean())

    # 16×16 结构描述子：只用于"内容页/主屏"类型判定，不参与计时
    if ext is not None:
        d16, v16 = ext
        ref_app16 = [d16[fr(tc) - 3] for (_, tc) in pairs]
        ref_app16_vis = [v16[fr(tc) - 3] for (_, tc) in pairs]
        ref_home16 = [d16[fr(next_O[i]) - 3] if next_O[i] is not None else d16[T - 6]
                      for i in range(n)]
        ref_home16_vis = [v16[fr(next_O[i]) - 3] if next_O[i] is not None else v16[T - 6]
                          for i in range(n)]

        def dv16(f, ref, rvis):
            v = v16[f] & rvis
            if v.sum() < 4:
                return 99.0
            return float(np.abs(d16[f][v] - ref[v]).mean())

        def gate_ok(f, i):
            return dv16(f, ref_home16[i], ref_home16_vis[i]) > \
                GATE_RATIO * dv16(f, ref_app16[i], ref_app16_vis[i])
    else:
        def gate_ok(f, i):
            return True

    # 参考有效性: 同块相邻轮内容页距离应小 -> 否则疑似中止轮/页面变化
    flags = [''] * n
    start = 0
    for size in blocks:
        for k in range(size):
            i = start + k
            j = i + 1 if k + 1 < size else i - 1
            if j != i:
                v = vis[fr(pairs[i][1]) - 3]
                dd = float(np.abs((ref_app[i] - ref_app[j])[v]).mean())
                if dd > 20:
                    flags[i] += 'ABORT?'
        start += size

    rows = []
    for i in range(n):
        to, tc = pairs[i]
        fo, fc = fr(to), fr(tc)
        # ---------- 打开完成 ----------
        upper = fc - 2
        burst = False
        f_open, w_open, first_ok = None, '', None
        for f in range(fo + 1, upper):
            if nc[f] >= 5:
                burst = True
            if not burst:
                continue
            if dv(f, ref_app[i]) >= OPEN_THR:
                continue
            if first_ok is None:
                first_ok = f
            if not gate_ok(f, i):
                continue
            f_open = f
            if nc[f:f + 3].max() > 6:
                w_open = 'mid-anim'
            break
        if f_open is None and first_ok is not None:
            f_open, w_open = first_ok, 'TYPE?'
        if f_open is None and burst:
            f_open, w_open = None, 'no-accept'
        if not burst:
            w_open = 'NOBURST'
        # ---------- 关闭完成 ----------
        nh = fr(next_O[i]) - 2 if next_O[i] is not None else T - 3
        upper = min(nh, fc + int(2.0 * fps))
        burst = False
        f_close, w_close = None, ''
        # 第1级: 完全静止 + 相对贴近主屏
        for f in range(fc + 1, upper):
            if nc[f] >= 5:
                burst = True
            if not burst:
                continue
            if nc[f:f + 3].max() <= 1:
                dh, da = dv(f, ref_home[i]), dv(f, ref_app[i])
                if dh < da or dh < 8:
                    f_close = f
                    break
        # 第2级: nc<=2 静止
        if f_close is None and burst:
            for f in range(fc + 1, upper):
                if nc[f] >= 4:
                    burst = True
                if burst and nc[f:f + 3].max() <= 2:
                    dh, da = dv(f, ref_home[i]), dv(f, ref_app[i])
                    if dh < da or dh < 8:
                        f_close, w_close = f, 'Q2'
                        break
        # 第3级: 窗口内最贴近主屏的帧
        if f_close is None and burst:
            cands = [(dv(f, ref_home[i]), f) for f in range(fc + 1, upper)]
            if cands:
                f_close, w_close = min(cands)[1], 'BESTMATCH'
        if not burst:
            w_close = 'NOBURST'
            f_close = fc + 1

        t_o = round(f_open / fps, 3) if f_open else None
        t_c = round(f_close / fps, 3) if f_close else None
        od = round(t_o - to, 3) if t_o else None
        cd = round(t_c - tc, 3) if t_c else None
        warn = flags[i]
        # 内容页到达校验: 接受帧应贴近同块其他轮的内容页参考
        if f_open is not None:
            others = [ref_app[j] for j in range(n)
                      if j != i and (start <= j < start) is False and _same_block(j, i, blocks)]
            if others:
                dmin = min(dv(f_open, o) for o in others)
                if dmin > 15:
                    warn += ' NOCONTENT(中止轮?)'
        # 标记晚打点: 扫描起点画面已达目标状态
        if f_open is not None and f_open <= fo + 2 and dv(fo + 1, ref_app[i]) < OPEN_THR:
            warn += ' 开ALREADY(标记晚)'
        if w_open: warn += ' 开:' + w_open
        if w_close: warn += ' 关:' + w_close
        if t_o and not (0 < od < 4): warn += ' OD!'
        if t_c and not (-0.1 < cd < 3): warn += ' CD!'
        rows.append(dict(block=0, round=i + 1, o_start=to, o_done=t_o, o_dur=od,
                         c_start=tc, c_done=t_c, c_dur=cd, warn=warn.strip()))
        if verbose:
            print(f"轮{i+1:>2}  开{to:7.3f}->{t_o if t_o is not None else 'None':>8} ({od})   "
                  f"关{tc:7.3f}->{t_c if t_c is not None else 'None':>8} ({cd})   {warn.strip()}")
    return rows, fps


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('sig'); ap.add_argument('marks')
    ap.add_argument('--blocks', default='10,10,10')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rows, fps = guided(a.sig, a.marks, [int(x) for x in a.blocks.split(',')])
    if a.out:
        json.dump(dict(fps=fps, rows=rows), open(a.out, 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=1)
        print('saved', a.out)
