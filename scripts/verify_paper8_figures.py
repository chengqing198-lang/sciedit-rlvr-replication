"""Check live renderer extents, exported PDF geometry and final RGB pixels.

Run with the designated python -B and PYTHONDONTWRITEBYTECODE=1.
The receipt is written only after all eighteen pairs pass all checks.
"""
import itertools
import json
from math import floor, ceil
import re

from render_paper8_figures import (PUB as ROOT, OUT, SELECT, WIDTH, HEIGHT, COLORS, BUILDERS,
                                  AUTHOR, CONTACT, BANNED, build, pdf_bytes, rgb_image)
import hashlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import to_rgb
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np
import pymupdf
from PIL import Image, ImageChops


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pairs(boxes):
    return [(a, b) for (a, x), (b, y) in itertools.combinations(boxes, 2)
            if x.fully_overlaps(y)]


def geometry_mask(fig, artists):
    w, h = fig.canvas.get_width_height()
    target = RendererAgg(w, h, fig.dpi)
    for artist in artists:
        if artist.get_visible():
            artist.draw(target)
    return np.asarray(target.buffer_rgba())[:, :, 3].copy()


def ink_in_box(mask, bbox):
    h, w = mask.shape
    # Round outwards to include boundary pixels as a conservative clearance test.
    x0, x1 = max(0, floor(bbox.x0)), min(w, ceil(bbox.x1))
    y0, y1 = max(0, floor(h-bbox.y1)), min(h, ceil(h-bbox.y0))
    return bool(np.any(mask[y0:y1, x0:x1]))


def check_renderer(fig, name, style, dpi):
    if dpi == 600:
        fig.set_size_inches((np.rint(fig.get_size_inches()*dpi)+.001)/dpi)
    fig.set_dpi(dpi)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    texts = [a for a in fig.findobj(Text) if a.get_visible() and a.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(rend)) for t in texts]
    tags = [t for t in texts if t.get_gid() == "panel-tag"]
    titles = [t for t in texts if t.get_gid() == "panel-title"]
    letters = "ab"
    require([t.get_text() for t in tags] == [i if style == "B" else f"({i})" for i in letters], "Panel tags")
    require(all(t.get_fontsize()==12 and t.get_weight()=="bold" for t in tags), "Panel tag ladder")
    require(len(titles) == len(letters) and all(len(t.get_text().split())<=4 and
            t.get_fontsize()==10.5 and t.get_weight()=="bold" and
            not re.search(r"Prose[Ss]hield|WS\d|v\d", t.get_text()) for t in titles), "Panel titles")
    require(min(t.get_fontsize() for t in texts) >= 8.5, "Type floor")
    require(to_rgb(fig.get_facecolor()) == (1, 1, 1), "Page color")
    graphics = list(fig.artists)
    axes_ink = []
    for ax in fig.axes:
        require(not any(ax.spines[k].get_visible() for k in ("top", "right")), "Boxed axis")
        require(to_rgb(ax.get_facecolor()) == (1, 1, 1), "Axis background")
        graphics.extend(ax.lines)
        graphics.extend(ax.collections)
        graphics.extend(ax.patches)
        graphics.extend(ax.artists)
        axes_ink.extend(ax.spines.values())
        for axis in (ax.xaxis, ax.yaxis):
            if axis.label.get_text():
                require(axis.label.get_fontsize()==10.5, "Axis label size")
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if tick.label1.get_text():
                    require(tick.label1.get_fontsize()==9, "Tick size")
                axes_ink.extend([tick.tick1line, tick.tick2line, tick.gridline])
    for t in texts:
        if t.get_gid() == "axis-label":
            require(t.get_fontsize()==10.5, "Shared axis label size")
    mark_mask = geometry_mask(fig, graphics)
    axis_mask = geometry_mask(fig, axes_ink)
    trouble = {
        "text_text": pairs(boxes),
        "text_marker_or_line": [s for s,b in boxes if ink_in_box(mark_mask, b)],
        "text_axis": [s for s,b in boxes if ink_in_box(axis_mask, b)],
        "out_of_canvas": [s for s,b in boxes if not fig.bbox.contains(b.x0,b.y0)
                          or not fig.bbox.contains(b.x1,b.y1)],
    }
    require(not any(trouble.values()), f"{dpi} DPI geometry: {trouble}")
    return {"dpi": dpi, "text_boxes": len(boxes), **{k:len(v) for k,v in trouble.items()}}


def check_artifacts(name, style):
    fig = build(name, style)
    stem = OUT / f"{name}_variant_{style}"
    pdf, png = stem.with_suffix(".pdf"), stem.with_suffix(".png")
    try:
        if style == "B":
            for path in (pdf, png):
                require(path.read_bytes() == (SELECT/(name+path.suffix)).read_bytes(), "Selected copy mismatch")
        # The measured scene must be the scene that produced the delivered files.
        require(pdf_bytes(fig)==pdf.read_bytes(), "PDF differs from the current renderer and inputs")
        with Image.open(png) as im:
            require(im.mode=="RGB" and im.width==3761, (im.mode,im.width))
            require(all(abs(d-600)<.01 for d in im.info["dpi"]), im.info)
            require(im.size == tuple(np.rint(fig.get_size_inches()*600)), im.size)
            require(ImageChops.difference(im, rgb_image(fig)).getbbox() is None, "PNG render mismatch")
            size = im.size
            dpi = im.info["dpi"]
            pix = np.asarray(im)
            require(all((edge==255).all() for edge in [pix[0],pix[-1],pix[:,0],pix[:,-1]]),
                    "Ink reaches the canvas edge")
        expected_titles = [t.get_text() for t in fig.findobj(Text) if t.get_gid()=="panel-title"]
        live = [check_renderer(fig, name, style, resolution) for resolution in (144, 600)]
    finally:
        plt.close(fig)

    with pymupdf.open(pdf) as doc:
        require(len(doc)==1, "Page count")
        require(doc.metadata["author"]==AUTHOR and doc.metadata["subject"]==CONTACT, "PDF author")
        page = doc[0]
        w, h = page.mediabox.width, page.mediabox.height
        require(abs(w-WIDTH)<.0001 and abs(h-HEIGHT[name])<.0001, (w,h))
        require(page.rect==page.mediabox, "PDF crop")
        images = page.get_images(full=True)
        require(len(images)==0 and not page.get_image_info(), "Raster PDF content")
        fonts = page.get_fonts()
        require(len(fonts)>=2, "Missing regular or bold face")
        for xref, ext, kind, family, *_ in fonts:
            require("Arial" in family and ext=="ttf" and len(doc.extract_font(xref)[3])>0, (kind,family))
        spans = [s for b in page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_SPANS,
                                         clip=pymupdf.INFINITE_RECT())["blocks"]
                 for line in b.get("lines",[]) for s in line["spans"] if s["text"].strip()]
        extracted = page.get_text()
        require(all(title in extracted for title in expected_titles), "Missing selectable panel title")
        minimum = min(s["size"] for s in spans)
        require(minimum >= 8.5, f"PDF minimum text size {minimum}")
        pboxes = [(s["text"], Bbox.from_extents(*s["bbox"])) for s in spans]
        hits = pairs(pboxes)
        require(not hits, f"PDF text boxes touch: {hits}")
        paths = page.get_drawings()
        require(len(paths)>1, "Missing vector geometry")
        for rect in [pymupdf.Rect(s["bbox"]) for s in spans]+[p["rect"] for p in paths]:
            require(rect.x0 >= -.0001 and rect.y0 >= -.0001 and
                    rect.x1 <= w+.0001 and rect.y1 <= h+.0001, f"Outside PDF page {rect}")
        return {"pdf": pdf.relative_to(ROOT).as_posix(), "png": png.relative_to(ROOT).as_posix(),
                "sha256_pdf":hashlib.sha256(pdf.read_bytes()).hexdigest(),
                "sha256_png":hashlib.sha256(png.read_bytes()).hexdigest(),
                "width_pt":round(w,2), "width_pt_measured":w, "width_mm":round(w*25.4/72,2),
                "height_mm":round(h*25.4/72,2), "pdf_raster_images":len(images),
                "embedded_fonts":[f[3] for f in fonts], "min_fontsize_pt":minimum,
                "pdf_vector_paths":len(paths), "pdf_text_boxes":len(spans),
                "pdf_text_collisions":len(hits), "out_of_canvas":0, "renderer_checks":live,
                "png_pixels":size, "png_mode":"RGB", "png_dpi_measured":dpi}


def release_scan():
    from release_policy import BANNED as pattern
    count = 0
    for path in itertools.chain(OUT.rglob("*"), SELECT.rglob("*")):
        rel = path.relative_to(ROOT)
        require(not pattern.search(rel.as_posix().encode("utf-8")),path.name)
        if path.is_file():
            require(not pattern.search(path.read_bytes()),"Content scan failed for "+path.name)
            count += 1
    return count


def main():
    records = []
    for name,style in itertools.product(BUILDERS,COLORS):
        print(f"Checking {name} {style}",flush=True)
        records.append(check_artifacts(name,style))
    # Check each series of exported files, including the six provisional selections.
    for ext in ("pdf","png"):
        require({p.stem for p in OUT.glob("*."+ext)} ==
                {f"{k}_variant_{s}" for k in BUILDERS for s in COLORS},"Candidate inventory")
        require({p.stem for p in SELECT.glob("*."+ext)}==set(BUILDERS),"Selected inventory")
    target = OUT/"FIGURES_PAPER8_GEOMETRY_RECEIPT.json"
    release_scan()
    receipt = dict(status="passed",author=AUTHOR,orcid=CONTACT.split(" | ")[0],
                   email=CONTACT.split(" | ")[1],candidates=len(records),
                   selected={k:"B" for k in BUILDERS},width_mm=159.20,width_pt=round(WIDTH,2),
                   raster_images=0,text_collisions=0,text_to_marker_or_line_collisions=0,
                   text_to_axis_collisions=0,out_of_canvas=0,staging_pattern_matches=0,figures=records)
    payload = (json.dumps(receipt,indent=2)+"\n").encode("utf8")
    require(not BANNED.search(payload),target.name)
    target.write_bytes(payload)
    print("Passed all eighteen candidates and six selected pairs.",flush=True)


if __name__=="__main__":
    main()



