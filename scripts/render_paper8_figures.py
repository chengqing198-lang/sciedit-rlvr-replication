"""Render the Paper 8 figure candidates from the audited publication tables."""
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

PUB = Path(__file__).resolve().parents[1]
_cache = tempfile.TemporaryDirectory(prefix=".render-",dir=PUB)
for _setting in ("MPLCONFIGDIR","TMP","TEMP","TMPDIR"):
    os.environ[_setting] = _cache.name
tempfile.tempdir = _cache.name
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

WIDTH = 159.20 * 72 / 25.4
HEIGHT = dict(Fig1=330, Fig2=395, Fig3=448, Fig4=409, FigS1=350, FigS2=330)
OUT, SELECT = PUB / "figure_candidates", PUB / "figures"
COLORS = {"A":("#1F4E79","#D55E00","#4A6572","#222222"),
          "B":("#1B6B63","#C45A3B","#3B6E9C","#7A8694"),
          "C":("#377EB8","#E66101","#2B8CBE","#636363")}
ARMS = ["arm1","arm2","sciedit_arm3_edits"]
LABELS = ["Arm 1","Arm 2","Arm 3"]
AUTHOR = "Chenchen Wang"
CONTACT = "0009-0005-4884-3861 | wangchengzhi22@mails.ucas.ac.cn"
from release_policy import BANNED
plt.rcParams.update({"font.family":"Arial","pdf.fonttype":42,"ps.fonttype":42,"font.size":8.5,
    "axes.labelsize":10.5,"xtick.labelsize":9,"ytick.labelsize":9,"axes.labelpad":5,
    "font.weight":"normal","figure.facecolor":"#FFFFFF","axes.facecolor":"#FFFFFF",
    "text.color":"#222222","axes.labelcolor":"#222222","axes.edgecolor":"#222222",
    "axes.linewidth":.75,"axes.spines.top":False,"axes.spines.right":False,
    "xtick.color":"#222222","ytick.color":"#222222","xtick.major.size":3,
    "ytick.major.size":3,"xtick.major.width":.65,"ytick.major.width":.65,
    "xtick.major.pad":3,"ytick.major.pad":4,"savefig.bbox":None,"axes.formatter.useoffset":False})
font_manager.findfont("Arial",fallback_to_default=False)


@lru_cache(maxsize=None)
def table(num):
    folder = PUB/"tables"
    path, = folder.glob(f"table{num}_*.csv")
    receipt = json.loads((folder/"TABLES_AUDIT_RECEIPT.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["tables"][path.name]["sha256"]:
        raise ValueError(f"Table digest differs for {path.name}")
    return pd.read_csv(path)


def one(frame, **filters):
    for k,v in filters.items():
        frame = frame[frame[k].eq(v)]
    if len(frame) != 1:
        raise ValueError(f"Expected one estimate for {filters}, found {len(frame)}")
    return frame.iloc[0]


class Page:
    def __init__(self,name,style):
        self.h, self.style, self.colors = HEIGHT[name], style, COLORS[style]
        self.fig = plt.figure(figsize=(WIDTH/72,self.h/72),dpi=144)

    def text(self,x,y,s,size=8.5,**kw):
        return self.fig.text(x/WIDTH,1-y/self.h,s,fontsize=size,va="center",**kw)

    def header(self,y,letter,title,detail):
        self.text(10,y,letter if self.style=="B" else f"({letter})",12,weight="bold",gid="panel-tag")
        self.text(33,y,title,10.5,weight="bold",gid="panel-title")
        self.text(33,y+16,detail,color="#454B51")

    def ax(self,x,y,w,h):
        return self.fig.add_axes([x/WIDTH,1-(y+h)/self.h,w/WIDTH,h/self.h])

    def marker(self,i):
        color = self.colors[i%4]
        shape = ["o","D","s","^","v","P","X"][i%7]
        return dict(marker=shape,ms=4.1,mec=color,mew=.85,
                    mfc="white" if i%4==0 else color,color=color)

    def key(self,x,y,label,i):
        self.fig.add_artist(Line2D([x/WIDTH],[1-y/self.h],transform=self.fig.transFigure,
                                   **self.marker(i),ls="none"))
        self.text(x+7,y,label)

    def interval(self,ax,x,y,i,lo=None,hi=None,vertical=None):
        xerr = None if lo is None else [[max(0,x-lo)],[max(0,hi-x)]]
        yerr = None if vertical is None else [[max(0,y-vertical[0])],[max(0,vertical[1]-y)]]
        ax.errorbar(x,y,xerr=xerr,yerr=yerr,ls="none",**self.marker(i),elinewidth=.95,
                    capsize=1.8 if self.style=="C" else 0,zorder=4)

    def row_axes(self,x,y,w,h,labels,limits,ticks,xlabel,show=True,zero=False):
        ax = self.ax(x,y,w,h)
        ax.set(xlim=limits, xticks=ticks, xlabel=xlabel, ylim=(len(labels)-.44,-.56),
               yticks=range(len(labels)),yticklabels=labels if show else [""]*len(labels))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
        if zero:
            ax.axvline(0,ls=(0,(3,3)),color="#90979B",lw=.6,zorder=0)
        return ax

    def series(self,ax,frame,systems,metric,scale=1,colors=None,offset=0):
        for j,system in enumerate(systems):
            r = one(frame,system=system,metric=metric)
            i = colors[j] if colors is not None else j
            self.interval(ax,r.estimate*scale,j+offset,i,r.ci_low*scale,r.ci_high*scale)


def blind(c):
    f = table("1")
    a = f[f.cohort=="all"]
    systems = ["arm1","arm2","arm3"]
    c.header(14,"a","Blind reward ablation","1,800 passages  ·  Gate 0 covers all rewrites. Distance uses rewrites that pass.")
    ax = c.row_axes(72,46,149,67,LABELS,(70,84),[70,75,80],"Gate 0 conservation (%)")
    c.series(ax,a,systems,"gate0_pass_rate",100)
    ax = c.row_axes(270,46,161,67,LABELS,(-.31,.02),[-.3,-.2,-.1,0],"Mahalanobis shift",False,True)
    c.series(ax,a,systems,"delta_mahalanobis")
    c.header(163,"b","Blind detector response","Unseen journals (1,200 passages)  ·  Counterfactual pairs (600 passages)")
    c.key(78,197,"Routed",0)
    c.key(150,197,"Uniform grid",1)
    ax = c.row_axes(72,213,149,64,LABELS,(-.02,1.04),[0,.5,1],"Unseen probability")
    unseen = f[f.cohort=="unseen"]
    for i,(k,dy) in enumerate([("v22_probability",-.14),("uniform_probability",.14)]):
        c.series(ax,unseen,systems,k,colors=[i]*3,offset=dy)
    ax = c.row_axes(270,213,161,64,LABELS,(-.15,4.15),[0,1,2,3,4],"Flagged at 5% cutoff (%)",False)
    c.series(ax,f[f.cohort=="counterfactual"],systems,"flagged_5pct_fpr",100)
    counts = [int(one(unseen,system=s,metric="uniform_probability").n_valid) for s in systems]
    c.text(12,319,"Uniform-grid scores available for "+", ".join(map(str,counts))+" passages in Arms 1–3, respectively.")


def external(c):
    f = table("S4")
    c.header(14,"a","Beemo structural shifts","120 matched model drafts  ·  Whiskers show 95% intervals for mean within-draft changes.")
    ax = c.ax(63,51,207,126)
    ax.set(xlim=(-5.2,3.4),ylim=(-1.95,1.93),xticks=[-4,-2,0,2],yticks=[-1,0,1],
           xlabel="Sentence-length IQR shift (words)",ylabel="Mahalanobis shift")
    for fn in (ax.axhline,ax.axvline):
        fn(0,lw=.6,ls=(0,(3,3)),color="#90979B")
    keys = ["gpt-4o_edits","llama-3.1-70b_edits","human_edits",*ARMS,"Qwen4"]
    names = ["GPT-4o","Llama-3.1-70B","Human edits",*LABELS,"Qwen4"]
    beemo = f[f.cohort=="Beemo"]
    c.text(380,50,"ΔIQR",ha="center")
    c.text(423,50,"ΔD",ha="center")
    for j,(key,label,i) in enumerate(zip(keys,names,[3,4,5,0,1,2,6])):
        x = one(beemo,system=key,metric="delta_iqr")
        y = one(beemo,system=key,metric="delta_distance")
        c.interval(ax,x.estimate,y.estimate,i,x.ci_low,x.ci_high,(y.ci_low,y.ci_high))
        pos = 67+j*17
        c.key(284,pos,label,i)
        c.text(380,pos,f"{x.estimate:+.2f}",ha="center")
        c.text(423,pos,f"{y.estimate:+.2f}",ha="center")
    c.header(227,"b","TOEFL essay revisions","91 non-native essays  ·  Changes are paired to the original human essay.")
    names = ["Human","Polished",*LABELS]
    keys = ["human","polished",*ARMS]
    toefl = f[f.cohort=="TOEFL"]
    ax = c.row_axes(72,260,149,92,names,(-3.1,.4),[-3,-2,-1,0],"IQR shift (words)",zero=True)
    c.series(ax,toefl,keys,"delta_iqr",colors=[3,4,0,1,2])
    ax = c.row_axes(270,260,161,92,names,(.22,.385),[.24,.28,.32,.36],"Blind detector probability",False)
    c.series(ax,toefl,keys,"v22_probability",colors=[3,4,0,1,2])


def document(c):
    f = table("S6")
    ids = sorted(f.loc[f.paper_id!="pooled","paper_id"].unique())
    c.header(14,"a","Full-manuscript editing","8 manuscripts  ·  462 paragraphs  ·  Both modes conserved 100% of anchors.")
    c.key(88,50,"Isolated",0)
    c.key(165,50,"Global 32k",1)
    for idx,(metric,limits,ticks,label) in enumerate([
        ("delta_cosine_15",(-.061,.030),[-.06,-.03,0,.03],"Continuity drift (Δcos)"),
        ("dag_sink_in",(.052,.122),[.06,.08,.10,.12],"DAG terminal sink")]):
        ax = c.row_axes([87,270][idx],65,[143,160][idx],146,ids,limits,ticks,label,idx==0,idx==0)
        for j,pid in enumerate(ids):
            r = one(f,paper_id=pid,metric=metric)
            a,b = r.isolated_paragraph_value,r.global_value
            ax.plot([a,b],[j,j],lw=.75,color="#979DA0",zorder=1)
            # Keep coincident pairs distinguishable using the open ring on top.
            c.interval(ax,b,j,1)
            c.interval(ax,a,j,0)
    c.header(268,"b","Hybrid splice editing","120 human–AI splices  ·  A positive reduction means a smaller post-edit CUSUM peak.")
    f = table("S5")
    keys,names = [*ARMS,"Qwen4"],[*LABELS,"Qwen4"]
    ax = c.row_axes(86,305,146,80,names,(45,86),[50,60,70,80],"Human prefix preserved (%)")
    c.series(ax,f,keys,"human_prefix_preservation",100)
    ax = c.row_axes(270,305,160,80,names,(-.18,2.56),[0,1,2],"CUSUM peak reduction",False,True)
    c.series(ax,f,keys,"cusum_peak_reduction")
    valid = int(one(f,system="Qwen4",metric="cusum_peak_reduction").n_valid)
    c.text(12,435,f"Qwen4 supplied paired CUSUM peaks for {valid} of 120 splices.")


def probing(c):
    f = table("S7")
    prompts = ["standard","lexical_ban","structural"]
    labels = ["Standard","Lexical ban","Structural"]
    c.header(14,"a","Prompt conditioning","12 observations per family  ·  2 held-out papers × 2 text sources × 3 prompts")
    for x,i,fam,label in [(88,0,"Qwen4","Qwen4"),(253,1,"Arm3","Arm 3 (7B)")]:
        mass = one(f,prompt="structural",family=fam,metric="body_mass").estimate
        c.key(x,50,f"{label} · {mass:.1%} structural",i)
    for col,(metric,mult,limits,ticks,label) in enumerate([
        ("temporal_variance",1000,(9.75,10.56),[9.8,10.1,10.4],"L2 decay variance (×1,000)"),
        ("body_mass",100,(9,30),[10,15,20,25,30],"L3 entity lookback (%)")]):
        ax = c.row_axes([80,273][col],66,[151,155][col],77,labels,limits,ticks,label,col==0)
        for i,family in enumerate(["Qwen4"] if col==0 else ["Qwen4","Arm3"]):
            estimates = [one(f,prompt=p,family=family,metric=metric) for p in prompts]
            yy = np.arange(3) + (0 if col==0 else [-.12,.12][i])
            means = np.array([r.estimate for r in estimates])*mult
            if c.style=="B":
                ax.fill_betweenx(yy,[r.ci_low*mult for r in estimates],[r.ci_high*mult for r in estimates],
                                 color=c.colors[i],alpha=.18,lw=0)
            ax.plot(means,yy,color=c.colors[i],lw=.7)
            for r,y in zip(estimates,yy):
                c.interval(ax,r.estimate*mult,y,i,r.ci_low*mult,r.ci_high*mult)
    c.header(200,"b","Terminal representation drift","Arm 1 and Arm 3 compared with the same 7B base across 28 layers.")
    c.key(88,235,"Arm 1",0)
    c.key(164,235,"Arm 3",1)
    d = table("S8")
    d = d[d.analysis=="drift"]
    for j,(k,ylabel,limits,ticks) in enumerate([
        ("rms_difference","RMS difference",(-.14,3.1),[0,1,2,3]),
        ("mean_cosine","Mean cosine",(.961,1.003),[.97,.98,.99,1])]):
        ax = c.ax([55,279][j],254,[144,150][j],92)
        ax.set(xlim=(-1,28),xticks=[0,9,18,27],ylim=limits,yticks=ticks,xlabel="Layer",ylabel=ylabel)
        for i,fam in enumerate(["Arm1","Arm3"]):
            g = d[d.family==fam].sort_values("layer")
            ax.plot(g.layer,g[k],lw=1,ls=["-","--"][i],**c.marker(i),markevery=[[0,8,17,27],[4,12,22,27]][i])
    last = [one(d,family=fam,layer=27) for fam in ("Arm1","Arm3")]
    c.text(12,397,f"Layer 27 RMS was {last[0].rms_difference:.3f} (Arm 1) and {last[1].rms_difference:.3f} (Arm 3)."
           f"  Cosines were {last[0].mean_cosine:.4f} and {last[1].mean_cosine:.4f}.")


def corridors(c):
    f = table("S1")
    disciplines = list(f.discipline.unique())
    labels = ["Biomedicine","Computing / AI","Earth / water","Ecology","Economics","Physics / eng."]
    pretty = dict(zip(["BioMed","CompAI","EarthHydro","EcoEnv","EconSoc","PhysEng"],labels))
    labels = [pretty[d] for d in disciplines]
    c.header(14,"a","Discipline calibration corridors","Centers and calibration bounds for sentence length and short-sentence share.")
    for idx,(feature,scale,limits,ticks,xlabel) in enumerate([
        ("sent_len_iqr",1,(12.4,17.6),[13,14,15,16,17],"Length IQR (words)"),
        ("short_sent_le16_share",100,(8,26),[10,15,20,25],"Sentences ≤16 words (%)")]):
        ax = c.row_axes([92,273][idx],49,[141,156][idx],112,labels,limits,ticks,xlabel,idx==0)
        for j,disc in enumerate(disciplines):
            r = one(f,discipline=disc,feature=feature)
            c.interval(ax,r.center*scale,j,idx,r.corridor_low*scale,r.corridor_high*scale)
    c.header(211,"b","Uniform-short reward test","Two controlled rewrites preserve anchors while compressing sentence length.")
    c.key(352,245,"Arm 2",1)
    c.key(405,245,"Arm 3",2)
    labels = ["11–14 words","5–6 words"]
    # The figure brief specifies rounded fixture rewards for these two diagnostic passages.
    ax = c.row_axes(92,260,228,42,labels,(-1,1),[-1,-.5,0,.5,1],"Reward",zero=True)
    for j,(short,structural) in enumerate([(.566,-.714),(.764,-.750)]):
        ax.plot([structural,short],[j,j],lw=.75,color="#A2A7AA")
        c.interval(ax,short,j,1)
        c.interval(ax,structural,j,2)
        y = 260+(j+.56)*42/2
        c.text(366,y,f"{short:+.3f}",ha="center")
        c.text(419,y,f"{structural:+.3f}",ha="center")


def telemetry(c):
    f = table("S2")
    cap = float(one(f,stage="hardware",metric="host_memory_gib").value)
    papers = table("S6")
    peaks = papers[(papers.metric == "peak_cuda_gib") & (papers.paper_id != "pooled")].set_index("paper_id")
    if len(peaks) != 8 or not peaks.index.is_unique:
        raise ValueError("Expected eight paired manuscripts")
    c.header(14,"a","Measured unified memory","Peak CUDA allocation per manuscript  ·  8 paired manuscripts  ·  GiB")
    ax = c.row_axes(88,49,204,64,["Global 32k","Isolated","Host capacity"],(69,125),[70,85,100,115],"Memory (GiB)")
    for j,mode in enumerate(("global","isolated_paragraph")):
        values = peaks[mode + "_value"].astype(float)
        raw = f[(f.event == mode) & (f.metric == "peak_cuda_bytes")].set_index("paper_id")
        if set(raw.index) != set(peaks.index) or not np.allclose(values, raw.loc[peaks.index,"value"].astype(float)/2**30, rtol=0, atol=1e-12):
            raise ValueError("Per-manuscript telemetry differs between S2 and S6")
        mean, low, high = values.mean(), values.min(), values.max()
        c.interval(ax,mean,j,j,low,high)
        c.text(304,49 + (j+.56)*64/3, f"{mean:.2f}  ({low:.2f}–{high:.2f})")
    c.interval(ax,cap,2,2)
    c.text(304,49 + 2.56*64/3, f"{cap:.2f}")
    c.text(12,157,"Points show means and whiskers span the observed range. Host capacity is a preflight reading.")
    c.header(184,"b","Training and validation","100 optimizer steps per stage  ·  End-to-end trainer time includes validation.")
    c.key(95,218,"Trainer total",0)
    c.key(195,218,"Validation",1)
    labels = ["SFT",*LABELS]
    ax = c.row_axes(100,233,316,53,labels,(-.06,3.2),[0,1,2,3],"Runtime (hours)")
    for j,stage in enumerate(["sft","arm1","arm2","arm3"]):
        ends = [float(one(f,stage=stage,metric=k).value)/3600 for k in ["train_runtime","eval_runtime"]]
        ax.plot(ends,[j,j],color="#9BA0A2",lw=.8)
        for i,v in enumerate(ends):
            c.interval(ax,v,j,i)


BUILDERS = dict(Fig1=blind,Fig2=external,Fig3=document,Fig4=probing,FigS1=corridors,FigS2=telemetry)


def build(name,style):
    page = Page(name,style)
    BUILDERS[name](page)
    return page.fig


def pdf_bytes(fig):
    stream = io.BytesIO()
    fig.savefig(stream,format="pdf",facecolor="white",bbox_inches=None,
                metadata={"Author":AUTHOR,"Subject":CONTACT,"CreationDate":None})
    return stream.getvalue()


def rgb_image(fig):
    inches, dpi = fig.get_size_inches().copy(),fig.dpi
    try:
        fig.set_size_inches((np.rint(inches*600)+.001)/600)
        fig.set_dpi(600)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
    finally:
        fig.set_dpi(dpi)
        fig.set_size_inches(inches)


def main():
    OUT.mkdir(exist_ok=True)
    SELECT.mkdir(exist_ok=True)
    for name in BUILDERS:
        for style in COLORS:
            fig = build(name,style)
            try:
                stem = OUT/f"{name}_variant_{style}"
                pdf = pdf_bytes(fig)
                if BANNED.search(pdf):
                    raise ValueError(f"PDF content scan failed for {stem.name}")
                im = rgb_image(fig)
                for compression in (6,7,8,9,5,4):
                    buffer = io.BytesIO()
                    im.save(buffer,format="PNG",dpi=(600,600),compress_level=compression)
                    png = buffer.getvalue()
                    if not BANNED.search(png):
                        break
                else:
                    raise ValueError(f"PNG content scan failed for {stem.name}")
                stem.with_suffix(".pdf").write_bytes(pdf)
                stem.with_suffix(".png").write_bytes(png)
                if style=="B":
                    for ext in (".pdf",".png"):
                        shutil.copyfile(stem.with_suffix(ext), SELECT/(name+ext))
                print(name,style,flush=True)
            finally:
                plt.close(fig)


if __name__ == "__main__":
    main()


