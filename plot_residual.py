"""Plot paired assembly results and learning curves directly from week6 CSVs."""
import json

from contact import OUT
from plot_study import Figure, INK, MUTED, GREEN, RED, BLUE, GRID
from residual_eval import METHODS, CONDITIONS, read

LABELS = ("混合视觉", "只探测", "固定步长", "自适应步长", "残差 PPO")
DOMAINS = ("常规", "组合视觉", "下降中漂移", "高摩擦＋噪声", "大位移")
SEEDS = ("601", "611", "621")
COLORS = (GREEN, BLUE, RED)


def results():
    rows = {(r["domain"], r["method"]):r for r in read("scores")}
    f = Figure(895)
    f.label(32,43,"松爪前的接触反馈，能挽回多少次装配？",32,bold=True)
    f.label(32,88,"每格上行是 64 次尝试中的落座次数，下行是松爪平均绝对误差。拒放计入成功率分母，误差只统计已松爪的试次。",18,MUTED)
    f.rect(28,125,1144,480)
    for x,label in zip([52,266,435,604,773,942,1101],["策略",*DOMAINS,"合计"]):
        f.label(x,160,label,19,INK,"lm" if x==52 else "mm",True)
    for i,m in enumerate(METHODS):
        y = 224+82*i
        f.label(52,y,LABELS[i],20,INK,bold=True)
        for j,domain in enumerate(CONDITIONS):
            r = rows[domain,m]
            x = 266+169*j
            n = int(r["ok"])
            bg = ("#FBE5D9","#E9EEF5","#C1E6DD","#8CD6C3","#087766")[sum(n>=t for t in (10,33,45,52))]
            fg = "white" if n>=52 else INK
            f.rect(x-80,y-37,160,74,bg,6)
            f.label(x,y-12,str(n),25,fg,"mm",True)
            f.label(x,y+16,f"{float(r['mae_mm']):.3f} mm",16,fg,"mm")
        f.label(1101,y,f"{rows['all',m]['ok']}/320",19,INK,"mm",True)

    f.label(32,647,"大位移组    /    同样落座 52 次，松爪时有多准？",23,bold=True)
    f.rect(28,684,1144,180)
    runs = read("runs")
    for j in range(6):
        x = 246+140*j
        f.path([(x,704),(x,815)],GRID)
        f.label(x,837,f"{j} mm",16,MUTED,"mm")
    for i, (m,color) in enumerate([("adaptive", BLUE),("ppo",GREEN)]):
        y = 733+58*i
        f.label(52,y,LABELS[i+3],19,color,bold=True)
        values = sorted(abs(float(r["release_error_mm"])) for r in runs
                        if r["domain"]=="large" and r["method"]==m and r["release_error_mm"])
        for j,v in enumerate(values):
            f.rect(243+v*140, y+(j%5-2)*7-3, 6, 6, color, 3)
        f.label(1142,y,f"≤ 1 mm    {sum(v<=1 for v in values)}/{len(values)}",18,color,"rm",True)
    f.image.save(OUT/"assembly.png", optimize=True)


def learning():
    f = Figure(775)
    f.label(32,43,"从指尖载荷学习横向修正",32,bold=True)
    f.label(32,87,"三次训练均使用 64 个回合更新一次策略。左图来自带探索的训练回合，右图用相同的 64 个验证场景选择权重。",18,MUTED)
    for j, (title, file, field, low, high, ticks) in enumerate([
            ("训练平均回报", "train", "reward", -4, 6, [-4,-2,0,2,4,6]),
            ("验证集松爪误差 ≤ 1 mm 的次数", "dev", "within", 0, 64, [0,16,32,48,64])]):
        left = 28+578*j
        f.rect(left,126,566,386)
        f.label(left+24,165,title,21,bold=True)
        def xy(t,v):
            return left+64+t*5.8,438-(v-low)*224/(high-low)
        for v in ticks:
            x,y = xy(0,v)
            f.path([(x,y),xy(80,v)],GRID)
            f.label(x-11,y,str(v),15,MUTED,"rm")
        for t in range(0,81,20):
            x,y = xy(t,low)
            f.label(x,y+20,str(t),15,MUTED,"mm")
        f.label(left+290,490,"PPO 更新轮次",16,MUTED,"mm")
        for seed,color in zip(SEEDS,COLORS):
            prefix = "" if seed=="601" else seed+"/"
            points = [xy(int(r["update"]),float(r[field])) for r in read(prefix+file)]
            f.path(points,color,2)
            if j:
                for x,y in points:
                    f.rect(x-3,y-3,6,6,color,3)
    table = {r["method"]:r for r in read("seed_scores") if r["domain"]=="all"}
    for j,(seed,color) in enumerate(zip(SEEDS,COLORS)):
        r = table[seed]
        meta = json_load(seed)
        x = 28+j*386
        f.rect(x,538,372,175)
        f.label(x+18,570,"训练种子 "+seed,19,color,bold=True)
        f.label(x+351,570,f"选中第 {meta['best_update']} 轮",17,MUTED,"rm")
        f.label(x+18,621,f"{r['ok']}/320 次落座",25,color,bold=True)
        f.label(x+18,674,f"松爪 MAE    {float(r['mae_mm']):.3f} mm",19,INK)
    f.label(600,746,"下方为完整视觉闭环测试。三个策略共用相同的 320 个工况，曲线重叠处只显示最上层颜色。",17,MUTED,"mm")
    f.image.save(OUT/"learning.png", optimize=True)


def json_load(seed):
    folder = OUT if seed=="601" else OUT/seed
    return json.loads((folder/"training.json").read_text())


if __name__ == "__main__":
    results()
    learning()
