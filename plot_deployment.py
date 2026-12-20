"""ROS 2 latency and robustness figures generated from the persisted measurements."""
import json

import numpy as np
from deployment import DOMAINS, METHODS, OUT, read
from plot_study import Figure, GREEN, BLUE, INK, RED, MUTED, GRID

TITLES = ("参考", "感知噪声", "延迟 100 ms", "延迟 260 ms", "动力学偏差", "组合扰动")
LABELS = ("混合视觉","自适应步长","残差 PPO","等待后再观测")


def timing():
    f = Figure(818)
    info = json.loads((OUT/"runtime.json").read_text())
    f.label(30,44,"从相机与指尖到纠偏指令",32,bold=True)
    f.label(30,90,f"两个本机进程通过 ROS 2 Jazzy 和 Fast DDS 完成 {info['replies']:,} 次往返。下方是实测墙钟时间，不含仿真中另加的延迟。",19,MUTED)
    f.rect(28,128,1144,228)
    for x,name,role,lines,color in [
            (49,"scara_mujoco","MuJoCo 仿真节点",("渲染与传感器采样","运动执行与落座评分"),BLUE),
            (864,"scara_policy","策略节点",("几何与 CNN 视觉融合","自适应步长或残差 PPO"),GREEN)]:
        f.rect(x,150,286,184,"#EDF3F8" if color==BLUE else "#E3F5F0")
        f.label(x+20,184,name,23,color,bold=True)
        f.label(x+20,222,role,20,INK,bold=True)
        for j,line in enumerate(lines):
            f.label(x+20,266+32*j,line,18,MUTED)
    for j,(txt,color) in enumerate([("/scara_sim/rgb    ·    640 × 480 RGB",BLUE),
                                    ("/scara_sim/probe    ·    载荷与动作历史",BLUE),
                                    ("/scara_sim/residual    ·    纠偏指令",GREEN)]):
        y = 195+j*63
        a,b = (352,846) if j<2 else (846,352)
        f.label(600,y-21,txt,18,color,"mm",True)
        f.path([(a,y),(b,y)],color,2)
        tip = b+(-10 if j<2 else 10)
        f.path([(tip,y-6),(b,y),(tip,y+6)],color,2)
    data = read("timing")
    for i,(sensor,txt,color) in enumerate([("rgb","图像",BLUE),("probe","接触读数",GREEN)]):
        rows = [r for r in data if r["sensor"]==sensor]
        x = 28+i*580
        f.rect(x,382,564,359)
        f.label(x+23,417,txt+"往返",21,INK,bold=True)
        f.label(x+540,417,f"{len(rows):,} 次",18,MUTED,"rm")
        values = np.sort([float(r["rtt_ms"]) for r in rows])
        limit = np.quantile(values,.99)*1.12
        for j in range(3):
            y = 619-j*75
            f.path([(x+67,y),(x+526,y)],GRID)
            f.label(x+55,y,f"{limit*j/2:.2f}",15,MUTED,"rm")
        pct = np.linspace(0,.99,200)
        f.path([(x+67+459*t/.99,619-150*v/limit)
                for t,v in zip(pct,np.quantile(values,pct))],color,3)
        for q in (0,.5,.95,.99):
            xx = x+67+459*q/.99
            if q!=.95:
                f.label(xx,641,f"P{int(q*100)}",15,MUTED,"mm")
        for j,q in enumerate((.5,.95,.99)):
            xx = x+102+180*j
            f.label(xx,677,f"P{int(q*100)}",16,MUTED,"mm")
            f.label(xx,708,f"{np.quantile(values,q):.3f} ms",20,color,"mm",True)
    f.label(600,782,"曲线按往返耗时排序，横轴为百分位，纵轴为毫秒。计时从构造消息开始，到收到同一请求的回复为止。",17,MUTED,"mm")
    f.image.save(OUT/"latency.png",optimize=True)


def comparison():
    table = {(r["domain"],r["method"]):r for r in read("scores")}
    f = Figure(875)
    f.label(30,43,"下一帧，什么时候拍？",32,bold=True)
    f.label(30,87,"每格上行为 36 次尝试中的稳定落座次数，下行为平均仿真周期。最后一行在两次纠偏之后各多等待一个延迟周期。",18,MUTED)
    f.rect(28,126,1144,424)
    f.label(51,164,"策略",19,bold=True)
    for j,name in enumerate(TITLES):
        f.label(294+j*145,164,name,18,INK,"mm",True)
    for i,m in enumerate(METHODS):
        y = 232+i*87
        f.label(51,y,LABELS[i],19,INK,bold=True)
        for j,d in enumerate(DOMAINS):
            r = table[d,m]
            x = 294+j*145
            n = int(r["ok"])
            fill = ("#FBE4D7","#E7EEF5","#BDE5DA","#80CFBC","#087766")[sum(n>=a for a in (8,17,23,29))]
            ink = "white" if n>=29 else INK
            f.rect(x-68,y-39,136,78,fill,6)
            f.label(x,y-12,str(n),25,ink,"mm",True)
            f.label(x,y+17,f"{float(r['avg_s']):.2f} s",17,ink,"mm")
    f.label(32,597,"延迟 260 ms    /    固定采样与延后采样逐例对照",23,INK,bold=True)
    f.rect(28,636,1144,208)
    outcomes = {(r["case"],r["method"]):r["outcome"] for r in read("runs") if r["domain"]=="lag260"}
    colors = dict(ok=GREEN,reject="#A5B5C4",unseated=RED,miss=RED,slip=RED)
    for j, (label,key) in enumerate([("稳定落座","ok"),("拒放","reject"),("其他失败","unseated")]):
        x = 650+j*167
        f.rect(x,663,18,18,colors[key],3)
        f.label(x+28,672,label,17,MUTED)
    f.label(55,672,"每列对应同一条运动与遮挡脚本",18,MUTED)
    for j,m in enumerate(METHODS[2:]):
        y = 720+j*47
        f.label(55,y,LABELS[j+2],18,INK,bold=True)
        for i in range(36):
            f.rect(220+25*i,y-17,21,34,colors[outcomes[str(i),m]],3)
    for i in [0,5,10,15,20,25,30,35]:
        f.label(230+25*i,808,str(i),15,MUTED,"mm")
    f.image.save(OUT/"robustness.png",optimize=True)


if __name__ == "__main__":
    timing()
    comparison()
