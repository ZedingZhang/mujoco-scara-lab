"""Render week-four dataset, learning curves and paired assembly results."""
import csv
import json
import math

import numpy as np
from PIL import Image

from benchmark import DOMAINS, METHODS, OUT, cases, episode, mj, model
from plot_study import Figure, INK, MUTED, GREEN, BLUE, RED, GRID, S

LABELS = ("原始几何", "亮度归一化＋几何", "基础 CNN", "增强 CNN")
TITLES = ("常规", "变暗", "琥珀色工件", "画面平移", "位移放大")
COLORS = {"plain": BLUE, "aug": GREEN}


def read(file):
    with (OUT/(file+".csv")).open() as f:
        return list(csv.DictReader(f))


def plot_training():
    meta = json.loads((OUT/"training.json").read_text())
    fig = Figure(865)
    fig.label(32, 42, "从专家示范学习横向纠偏", 32, bold=True)
    fig.label(32, 87, "同一输入的上半部为工件，下半部为夹具标记。图下是专家给出的横向偏差，正值向右。", 19, MUTED)
    data = np.load(OUT/"expert.npz", allow_pickle=False)["rgb"]
    labels = read("labels")
    for i, idx in enumerate([1, 12, 23, 0]):
        x = 32+288*i
        fig.rect(x, 128, 272, 247)
        # Integer nearest-neighbour display preserves each training pixel.
        crop = Image.fromarray(data[idx]).resize((224*S,168*S), Image.Resampling.NEAREST)
        fig.image.paste(crop, ((x+24)*S, 148*S))
        r = labels[idx]
        tag = f"{float(r['residual_mm']):+.3f} mm" if r["valid"]=="1" else "不可见，等待"
        fig.label(x+136, 343, tag, 21, INK, "mm", True)

    history = read("training")
    fig.label(34, 423, "验证集平均绝对误差（mm）", 23, bold=True)
    fig.label(1164, 423, "细线为 3 次独立训练，粗线为每轮中位数。纵轴为对数刻度。", 17, MUTED, "rm")
    fig.rect(32, 460, 1136, 371)

    def xy(epoch, error):
        return 116+(epoch-1)*640/(meta["epochs"]-1), 504+(1-math.log10(max(error,.001)))*64

    for val in [10, 1, .1, .01, .001]:
        x, y = xy(1, val)
        fig.path([(x,y), (760,y)], GRID)
        fig.label(100,y,f"{val:g}",16,MUTED,"rm")
    for v in [1,10,20,30,40]:
        x,_ = xy(v,1)
        fig.label(x,791,str(v),16,MUTED,"mm")
    fig.label(440,812,"训练轮次",15,MUTED,"mm")
    for i, (variant, color) in enumerate(COLORS.items()):
        curves = [[float(r["dev_mae_mm"]) for r in history
                   if r["variant"]==variant and int(r["seed"])==seed] for seed in meta["seeds"]]
        for values in curves:
            fig.path([xy(e,v) for e,v in enumerate(values,1)], ("#B3BCEA","#9CD3C8")[i], 1)
        fig.path([xy(e,v) for e,v in enumerate(np.median(curves,axis=0),1)], color, 3)
        x, y = 831, 524+142*i
        best = meta[variant]
        fig.label(x,y,LABELS[2+i]+"  /  选中权重",20,color,bold=True)
        fig.label(x,y+46,f"{best['dev_mae_mm']:.3f} mm",30,color,bold=True)
        fig.label(x,y+88,f"种子 {best['seed']}   ·   第 {best['epoch']} 轮",18,MUTED)
    fig.image.save(OUT/"learning.png", optimize=True)


def plot_scores():
    scores = {(r["method"], r["domain"]):r for r in read("scores")}
    fig = Figure(868)
    fig.label(32, 42, "换一种条件，装配还能成功吗？", 32, bold=True)
    fig.label(32, 85, "同一组 60 条运动与遮挡脚本，逐项改变外观或运动。每格显示稳定落座次数，拒放也计入分母。", 19, MUTED)
    fig.rect(28, 127, 1144, 376)
    fig.label(52,169,"策略",20,INK,bold=True)
    for j, title in enumerate(TITLES):
        fig.label(333+149*j,169,title,19,INK,"mm",True)
    fig.label(1085,169,"总计",19,INK,"mm",True)
    for i, p in enumerate(METHODS):
        y = 225+72*i
        fig.label(50,y,LABELS[i],19,INK,bold=True)
        total = 0
        for j, domain in enumerate(DOMAINS):
            row = scores[p,domain]
            val = int(row["ok"])
            total += val
            x = 333+149*j
            color = ("#EEF2F6", "#D9ECE7", "#BDE3D6", "#89D0BE", "#339F8D", "#087766")[min(val//10,5)]
            fig.rect(x-69,y-31,138,62,color,6)
            fig.label(x,y,str(val),25,"white" if val>=40 else INK,"mm",True)
        fig.label(1085,y,f"{total}/300",20,INK,"mm",True)

    fig.label(34,548,"同一工况下的相机观测",23,INK,bold=True)
    fig.label(1160,548,"工况 10   /   首次悬停   /   4.00 s",18,MUTED,"rm")
    m = model()
    with mj.Renderer(m, 480, 640) as renderer:
        for i, task in enumerate(t for t in cases() if t[0]==10):
            frames = {}
            episode(m,renderer,task,"geometry",{},observe=lambda tick,img: frames.update({tick:img.copy()}))
            x = 31+230*i
            fig.rect(x,586,218,218)
            view = Image.fromarray(frames[800]).resize((208*S,156*S), Image.Resampling.LANCZOS)
            fig.image.paste(view, ((x+5)*S,593*S))
            fig.label(x+109,775,TITLES[i],18,INK,"mm",True)
    fig.label(600,835,"位移放大只改变夹具运动幅度。画面平移以像素为单位，不改变物理位姿。",18,MUTED,"mm")
    fig.image.save(OUT/"generalization.png", optimize=True)


def plot_stress():
    fig = Figure(565)
    fig.label(32, 43, "四种扰动叠加后，落座率和松爪精度如何变化？", 31, bold=True)
    fig.label(32, 87, "另取 60 个场景，同时改变亮度、工件颜色、画面位置与夹具位移。最后一行是追加的几何对照。", 19, MUTED)
    fig.rect(28, 124, 1144, 372)
    fig.label(52, 165, "策略", 20, bold=True)
    fig.label(430, 165, "落座次数", 20, INK, "mm", True)
    fig.label(847, 165, "松爪时的横向绝对误差（mm）", 20, INK, "mm", True)
    for v in range(4):
        x = 600+v*165
        fig.path([(x,200),(x,447)], GRID)
        fig.label(x,469,str(v),17,MUTED,"mm")
    runs = read("stress_rollouts")
    for i, row in enumerate(read("stress_scores")):
        y = 220+51*i
        fig.label(52, y, (*LABELS, "归一化＋放宽颜色阈值")[i], 18, bold=True)
        fig.rect(310, y-10, 170, 20, GRID, 4)
        n = int(row["ok"])
        if n:
            fig.rect(310, y-10, round(170*n/60), 20, GREEN, 4)
        fig.label(550,y,f"{n}/60",18,INK,"rm",True)
        errors = [abs(float(r["release_error_mm"])) for r in runs
                  if r["method"] == row["method"] and r["release_error_mm"]]
        if not errors:
            fig.label(615,y,"全部拒放",16,MUTED)
        for j, value in enumerate(sorted(errors)):
            x = 600+value*165
            yy = y + (j%5-2)*6
            fig.rect(x-3,yy-3,6,6,BLUE if value <= 1 else RED,3)
    fig.label(600,529,"每个点代表一次实际松爪，红点表示绝对误差超过 1 mm。控制器在悬停时用视觉估计值决定是否下降。",18,MUTED,"mm")
    fig.image.save(OUT/"stress.png", optimize=True)


if __name__ == "__main__":
    plot_training()
    plot_scores()
    plot_stress()
