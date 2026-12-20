"""Recreate the fifth-week figures from measured logs and an RGB replay."""
from PIL import Image

from hybrid import DOMAINS, METHODS, ROLL_METHODS, OUT, read, tasks, run_one, frozen, model, mj, policies
from plot_study import Figure, S, INK, BLUE, GREEN, RED, MUTED, GRID

NAMES = ("改进几何", "增强 CNN", "几何优先回退", "置信度混合")
DOM = ("常规", "外观随机化", "组合扰动", "组合＋旋转")


def overview():
    table = {(r["domain"], r["method"]): r for r in read("scores")}
    f = Figure(910)
    f.label(32, 44, "看见两个绿色标记时，该相信哪个估计？", 32, bold=True)
    f.label(32, 89, "每格上行是 80 次尝试中的稳定落座次数，下行是实际松爪时的平均绝对误差。拒放只计入成功率分母。", 19, MUTED)
    f.rect(28, 127, 1144, 440)
    f.label(53, 166, "控制策略", 20, bold=True)
    for j, label in enumerate(DOM):
        f.label(340+194*j,166,label,20,INK,"mm",True)
    f.label(1090,166,"总成功率",19,INK,"mm",True)
    for i, method in enumerate(METHODS):
        y = 238+89*i
        f.label(53,y,NAMES[i],21,INK,bold=True)
        for j, d in enumerate(DOMAINS):
            x = 340+194*j
            row = table[d, method]
            n = int(row["ok"])
            color = ("#EEF2F6","#D3EDE7","#A6DDCE","#63C3B0","#087766")[sum(n>=k for k in (45,55,60,65))]
            f.rect(x-92,y-40,184,80,color,6)
            ink = "white" if n>=65 else INK
            f.label(x,y-14,str(n),26,ink,"mm",True)
            f.label(x,y+17,f"{float(row['mae_mm']):.3f} mm",17,ink,"mm")
        f.label(1090,y,f"{float(table['all',method]['pct']):.1f}%",24,INK,"mm",True)

    task = next(t for t in tasks() if t[:2] == (69, "mixed"))
    m, images = model(), []
    with mj.Renderer(m, 480, 640) as sensor:
        run_one(m, sensor, task, policies(["aug"])["aug"], "hybrid", frozen(), capture=images)
    f.rect(28,588,1144,294)
    preview = Image.fromarray(images[0]).resize((352*S,264*S), Image.Resampling.LANCZOS)
    f.image.paste(preview, (43*S,603*S))
    f.label(430,629,"工况 69    /    组合扰动    /    首次悬停",23,INK,bold=True)
    f.label(430,674,"右下方的绿色干扰点拉偏了像素质心。混合策略切换到 CNN。",19,MUTED)
    first = next(r for r in read("frames") if r["case"]=="69" and r["domain"]=="mixed"
                 and r["method"]=="hybrid" and r["time_s"]=="4.0")
    for j, (key, title, color) in enumerate([("geo","几何估计", RED), ("cnn","CNN 估计", GREEN),
                                               ("truth_mm","实际所需修正",INK)]):
        x = 540+226*j
        f.label(x,733,title,18,MUTED,"mm")
        f.label(x,773,f"{float(first[key]):+.2f} mm",25,color,"mm",True)
    outcomes = {r["method"]:r for r in read("runs") if r["domain"]=="mixed" and r["case"]=="69"}
    for j, (key, name, color) in enumerate([("warm","几何",RED), ("hybrid","混合",GREEN)]):
        r = outcomes[key]
        label = "落座" if r["outcome"]=="ok" else "未落座"
        f.label(430+370*j,834,f"{name}松爪偏差 {float(r['release_error_mm']):+.3f} mm   ·   {label}",18,color,bold=True)
    f.image.save(OUT/"overview.png", optimize=True)


def rotation():
    f = Figure(875)
    f.label(32, 43, "两种估计都会被画面旋转带偏", 32, bold=True)
    f.label(32, 87, "追加测试用 80 条新脚本。下图只看叠加旋转的组，每个点代表一次实际松爪，阴影表示 ±1 mm。", 19, MUTED)
    rows = [r for r in read("roll_runs") if r["domain"]=="unseen"]
    scores = {r["method"]:r for r in read("roll_scores") if r["domain"]=="unseen"}
    colors = (BLUE, GREEN)
    for j, name in enumerate(("增强 CNN", "置信度混合")):
        left = 28+j*580
        f.rect(left,126,564,460)
        f.label(left+23,161,name,23,bold=True)
        f.label(left+540,161,"松爪横向偏差（mm）",17,MUTED,"rm")
        def xy(x,y):
            return left+294+57*x, 368-y*17
        f.rect(left+66,351,456,34,"#DBEFEA",0)
        for y in [-8,-4,0,4,8]:
            u,v = xy(-4,y)
            f.label(u-12,v,str(y),16,MUTED,"rm")
            f.path([(u,v),xy(4,y)],GRID if y else MUTED)
        for x in [-4,-2,0,2,4]:
            u,v = xy(x,-9)
            f.label(u,v+12,str(x),16,MUTED,"mm")
            f.path([xy(x,-9),xy(x,9)],GRID)
        f.label(left+294,560,"画面旋转角（°）",17,MUTED,"mm")
        for k, color in enumerate(colors):
            method = ROLL_METHODS[j+2*k]
            for r in rows:
                if r["method"] == method and r["release_error_mm"]:
                    u,v = xy(float(r["roll"]), float(r["release_error_mm"]))
                    f.rect(u-4,v-4,8,8,color,4)
            f.rect(left+26+162*k,193,10,10,color,5)
            f.label(left+45+162*k,198,("原图","校正后")[k],16,color,bold=True)
    f.rect(28,604,1144,242)
    for x, label in zip((63,423,567,701,856,1043),
                        ("控制策略","落座","拒放","未落座","松爪 MAE","松爪 P95")):
        f.label(x,638,label,18,MUTED,"lm" if x==63 else "mm",True)
    for i, (method, name) in enumerate(zip(ROLL_METHODS,("增强 CNN","置信度混合","校正后＋增强 CNN","校正后＋置信度混合"))):
        y = 682+i*41
        r = scores[method]
        f.label(63,y,name,19,colors[i//2],bold=True)
        for x, txt in zip((423,567,701,856,1043),
                          (r["ok"],r["reject"],r["unseated"],f"{float(r['mae_mm']):.3f} mm",
                           f"{float(r['p95_mm']):.3f} mm")):
            f.label(x,y,txt,19,INK,"mm",True)
    f.image.save(OUT/"rotation.png",optimize=True)


if __name__ == "__main__":
    overview()
    rotation()
