"""Render language-specific assets and a captioned vector atlas from the same evidence."""
import argparse
import csv
import os
import tempfile
import textwrap
import unicodedata
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.transforms import Bbox
from matplotlib.text import Text

import figures
from catalogue import ITEMS
from diagnostics import summarize
from sources import HERE, verify_sources
from tables import content

META = {"Creator":"Quadrotor Predictive Control", "CreationDate":None, "ModDate":None}


def configure(lang):
    families=["DejaVu Sans"]
    if lang=="zh":
        paths = (os.environ.get("UAV_CJK_FONT"),
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        path=next((Path(p) for p in paths if p and Path(p).is_file()),None)
        if path is None:
            raise FileNotFoundError("Set UAV_CJK_FONT to a CJK font with embedding permission")
        font_manager.fontManager.addfont(path)
        bold=path.with_name("msyhbd.ttc")
        if bold.is_file():
            font_manager.fontManager.addfont(bold)
        families.insert(0,font_manager.FontProperties(fname=path).get_name())
    mpl.rcParams.update({"font.family":families,"font.sans-serif":families,"font.size":8.2,
        "axes.labelsize":8.3,"xtick.labelsize":7.7,"ytick.labelsize":7.7,"legend.fontsize":7.6,
        "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#768590",
        "axes.linewidth":.65,"axes.labelcolor":figures.INK,"text.color":figures.INK,
        "xtick.color":figures.INK,"ytick.color":figures.INK,"xtick.major.size":2.5,"ytick.major.size":2.5,
        "grid.color":"#DAE1E5","grid.linewidth":.6,"axes.axisbelow":True,
        "lines.linewidth":1.55,"lines.markersize":4.3,"pdf.fonttype":42,"ps.fonttype":42,
        "figure.facecolor":"white","savefig.facecolor":"white","savefig.dpi":300,
        "axes.unicode_minus":True})
    warnings.filterwarnings("error", message=r"Glyph .* missing from font.*")


def table_figure(headers, rows, widths):
    height=.33*(len(rows)+1)+.15
    fig,ax=plt.subplots(figsize=(7.08,height))
    fig.subplots_adjust(left=.013,right=.987,top=.98,bottom=.02)
    ax.axis("off")
    table=ax.table(cellText=rows,colLabels=headers,colWidths=widths,cellLoc="center",bbox=(0,0,1,1))
    table.auto_set_font_size(False)
    table.set_fontsize(8.0)
    for (r,c),cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor("#E2EBEF" if r==0 else ("#F4F7F8" if r%2==0 else "#FFFFFF"))
        cell.get_text().set_color(figures.INK)
        if r==0:
            cell.get_text().set_fontweight("bold")
        if c==0:
            cell.PAD=.04
            cell.get_text().set_ha("left")
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for cell in table.get_celld().values():
        text=cell.get_text().get_window_extent(renderer)
        box=cell.get_window_extent(renderer)
        if text.width>box.width-3 or text.height>box.height-2:
            raise ValueError(f"Table cell overflow: {cell.get_text().get_text()}")
    return fig


def caption_lines(text,lang):
    if lang=="en":
        return textwrap.wrap(text, width=104,break_long_words=False)
    lines, line, used=[], "", 0
    for ch in text:
        width=2 if unicodedata.east_asian_width(ch) in ("W","F") else 1
        if used+width>104 and ch not in "，。；：、）〉】％！？":
            lines.append(line)
            line,used="",0
        line+=ch
        used+=width
    return lines+[line]


def record_figure(fig,key,lang,output,book):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    box=fig.bbox
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text() and text.get_clip_on() is False:
            extent=text.get_window_extent(renderer)
            if extent.x0 < -2 or extent.y0 < -2 or extent.x1>box.x1+2 or extent.y1>box.y1+2:
                raise ValueError(f"Out-of-page text in {key}: {text.get_text()}")
    fig.savefig(output/(key+".pdf"),metadata=META)
    fig.savefig(output/(key+".png"),dpi=300,metadata={"Software":"Matplotlib"})
    width,height=fig.get_size_inches()
    ix=int(lang=="zh")
    label=(("Fig.","图") if key[0]=="F" else ("Table","表"))[ix]+f" {int(key[1:])}."
    caption=caption_lines(ITEMS[key][ix],lang)
    tex=fig.text(.018,-.06/height,label+"  "+"\n".join(caption),ha="left",va="top",fontsize=8.25,linespacing=1.38)
    tex.set_in_layout(False)
    book.savefig(fig,bbox_inches=Bbox.from_extents(0,-(.19*len(caption)+.16),width,height))
    plt.close(fig)


def render(lang,out):
    verify_sources()
    configure(lang)
    tr=lambda en,zh: en if lang=="en" else zh
    bins=figures.tau_pulse_bins()
    diagnostics=summarize()
    drawers=(figures.f01,figures.f02,figures.f03,figures.f04,figures.f05,
             lambda tr:figures.f06(tr,bins),figures.f07,figures.f08)
    out.mkdir(parents=True,exist_ok=True)
    final=out/lang
    final.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".render-",dir=out) as temporary:
        temp=Path(temporary)
        with PdfPages(temp/"atlas.pdf",metadata=META) as book:
            for i,draw in enumerate(drawers,1):
                record_figure(draw(tr),f"F{i:02}",lang,temp,book)
            for i in range(1,9):
                key=f"T{i:02}"
                headers,records,widths=content(key,lang,diagnostics)
                figures.write_csv(temp/(key+".csv"),headers,records)
                record_figure(table_figure(headers,records,widths),key,lang,temp,book)
        with (temp/"F06_bins.csv").open("w",encoding="utf-8",newline="") as stream:
            records=[item for group in bins.values() for item in group]
            writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        for file in sorted(temp.iterdir()):
            os.replace(file,final/file.name)
    print(f"{lang}: 8 figures, 8 tables, source values and captioned atlas in {final}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lang", choices=("en","zh"), required=True)
    p.add_argument("--out",type=Path,required=True,help="Parent of en/ and zh/")
    args=p.parse_args()
    render(args.lang,args.out)
