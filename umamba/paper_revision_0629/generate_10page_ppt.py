from __future__ import annotations

import html
import os
import shutil
import struct
import zipfile
from pathlib import Path


BASE = Path(__file__).resolve().parent
ASSETS = BASE / "paper_assets"
OUT = BASE / "脑肿瘤MRI分割_10页汇报PPT.pptx"
BUILD = BASE / ".ppt_build_tmp"

SLIDE_W = 13_333_333
SLIDE_H = 7_500_000
MARGIN_X = 650_000
TITLE_Y = 300_000
TITLE_H = 520_000
FOOT_Y = 7_080_000

COLORS = {
    "ink": "1E293B",
    "muted": "64748B",
    "blue": "2563EB",
    "blue_dark": "1D4ED8",
    "green": "059669",
    "red": "DC2626",
    "amber": "D97706",
    "panel": "F8FAFC",
    "line": "CBD5E1",
    "white": "FFFFFF",
}


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a PNG: {path}")
        chunk_len = f.read(4)
        chunk_type = f.read(4)
        if chunk_type != b"IHDR":
            raise ValueError(f"Missing IHDR: {path}")
        data = f.read(8)
        return struct.unpack(">II", data)


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def sp_pr(fill: str | None = None, line: str | None = None, radius: bool = False) -> str:
    prst = "roundRect" if radius else "rect"
    parts = [f'<a:prstGeom prst="{prst}"><a:avLst/></a:prstGeom>']
    if fill:
        parts.append(f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>')
    else:
        parts.append("<a:noFill/>")
    if line:
        parts.append(f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>')
    else:
        parts.append("<a:ln><a:noFill/></a:ln>")
    return "<p:spPr>" + "".join(parts) + "</p:spPr>"


def text_body(
    paragraphs: list[str],
    size: int = 2200,
    color: str = COLORS["ink"],
    bold: bool = False,
    bullet: bool = False,
    align: str = "l",
    font: str = "PingFang SC",
) -> str:
    p_xml = []
    for text in paragraphs:
        bullet_xml = "<a:buChar char=\"•\"/>" if bullet else "<a:buNone/>"
        p_xml.append(
            f"""
            <a:p>
              <a:pPr algn="{align}">{bullet_xml}</a:pPr>
              <a:r>
                <a:rPr lang="zh-CN" sz="{size}" b="{1 if bold else 0}">
                  <a:solidFill><a:srgbClr val="{color}"/></a:solidFill>
                  <a:latin typeface="{font}"/><a:ea typeface="{font}"/>
                </a:rPr>
                <a:t>{esc(text)}</a:t>
              </a:r>
              <a:endParaRPr lang="zh-CN" sz="{size}"/>
            </a:p>
            """
        )
    return "<p:txBody><a:bodyPr wrap=\"square\"/><a:lstStyle/>" + "".join(p_xml) + "</p:txBody>"


def textbox(
    sid: int,
    x: int,
    y: int,
    w: int,
    h: int,
    paragraphs: list[str],
    size: int = 2200,
    color: str = COLORS["ink"],
    bold: bool = False,
    bullet: bool = False,
    fill: str | None = None,
    line: str | None = None,
    align: str = "l",
    radius: bool = False,
) -> str:
    shape_pr = sp_pr(fill, line, radius).replace("<p:spPr>", "").replace("</p:spPr>", "")
    body_inner = (
        text_body(paragraphs, size, color, bold, bullet, align)
        .replace('<p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>', "")
        .replace("</p:txBody>", "")
    )
    return f"""
    <p:sp>
      <p:nvSpPr><p:cNvPr id="{sid}" name="Text {sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
        {shape_pr}
      </p:spPr>
      <p:txBody>
        <a:bodyPr wrap="square" lIns="152400" rIns="152400" tIns="76200" bIns="76200"/>
        <a:lstStyle/>
        {body_inner}
      </p:txBody>
    </p:sp>
    """


def line_shape(sid: int, x1: int, y1: int, x2: int, y2: int, color: str = COLORS["line"], width: int = 19050) -> str:
    return f"""
    <p:cxnSp>
      <p:nvCxnSpPr><p:cNvPr id="{sid}" name="Line {sid}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{min(x1, x2)}" y="{min(y1, y2)}"/><a:ext cx="{abs(x2-x1)}" cy="{abs(y2-y1)}"/></a:xfrm>
        <a:prstGeom prst="line"><a:avLst/></a:prstGeom>
        <a:ln w="{width}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:ln>
      </p:spPr>
    </p:cxnSp>
    """


def image_xml(sid: int, rel_id: str, x: int, y: int, w: int, h: int) -> str:
    return f"""
    <p:pic>
      <p:nvPicPr><p:cNvPr id="{sid}" name="Picture {sid}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
      <p:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
      <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
    </p:pic>
    """


def fit_image(path: Path, x: int, y: int, max_w: int, max_h: int) -> tuple[int, int, int, int]:
    px_w, px_h = png_size(path)
    scale = min(max_w / px_w, max_h / px_h)
    w = int(px_w * scale)
    h = int(px_h * scale)
    return x + (max_w - w) // 2, y + (max_h - h) // 2, w, h


def table_xml(sid: int, x: int, y: int, w: int, h: int, rows: list[list[str]], header_fill: str = COLORS["blue"]) -> str:
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    col_w = w // n_cols
    row_h = h // n_rows
    grid = "".join(f'<a:gridCol w="{col_w}"/>' for _ in range(n_cols))
    tr_xml = []
    for ri, row in enumerate(rows):
        cells = []
        for ci in range(n_cols):
            val = row[ci] if ci < len(row) else ""
            fill = header_fill if ri == 0 else ("F1F5F9" if ri % 2 == 0 else "FFFFFF")
            color = "FFFFFF" if ri == 0 else COLORS["ink"]
            bold = ri == 0
            cells.append(
                f"""
                <a:tc>
                  <a:txBody><a:bodyPr/><a:lstStyle/>
                    <a:p><a:pPr algn="ctr"/><a:r><a:rPr lang="zh-CN" sz="1350" b="{1 if bold else 0}">
                      <a:solidFill><a:srgbClr val="{color}"/></a:solidFill>
                      <a:latin typeface="PingFang SC"/><a:ea typeface="PingFang SC"/>
                    </a:rPr><a:t>{esc(val)}</a:t></a:r></a:p>
                  </a:txBody>
                  <a:tcPr><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr>
                </a:tc>
                """
            )
        tr_xml.append(f'<a:tr h="{row_h}">{"".join(cells)}</a:tr>')
    return f"""
    <p:graphicFrame>
      <p:nvGraphicFramePr><p:cNvPr id="{sid}" name="Table {sid}"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>
      <p:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></p:xfrm>
      <a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">
        <a:tbl><a:tblPr firstRow="1"/><a:tblGrid>{grid}</a:tblGrid>{"".join(tr_xml)}</a:tbl>
      </a:graphicData></a:graphic>
    </p:graphicFrame>
    """


def title_xml(title: str, subtitle: str | None = None) -> str:
    parts = [
        textbox(10, MARGIN_X, TITLE_Y, 9_200_000, TITLE_H, [title], size=2600, color=COLORS["ink"], bold=True),
        line_shape(11, MARGIN_X, 950_000, 12_700_000, 950_000, COLORS["blue"], 28575),
    ]
    if subtitle:
        parts.append(textbox(12, 9_900_000, 360_000, 2_800_000, 380_000, [subtitle], size=1200, color=COLORS["muted"], align="r"))
    return "".join(parts)


def footer_xml(page: int) -> str:
    return textbox(900 + page, 10_900_000, FOOT_Y, 1_700_000, 260_000, [f"{page}/10"], size=1100, color=COLORS["muted"], align="r")


def slide_xml(shapes: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {shapes}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def content_types(image_count: int, slide_count: int) -> str:
    slides = "".join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for i in range(1, slide_count + 1))
    images = "".join(f'<Default Extension="png" ContentType="image/png"/>' for _ in [0])
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  {images}
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>
  <Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>
  <Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>
  {slides}
</Types>"""


def presentation_xml(slide_count: int) -> str:
    ids = "".join(f'<p:sldId id="{255+i}" r:id="rId{i}"/>' for i in range(1, slide_count + 1))
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="wide"/>
  <p:notesSz cx="6858000" cy="9144000"/>
  <p:sldIdLst>{ids}</p:sldIdLst>
</p:presentation>"""


def presentation_rels(slide_count: int) -> str:
    rels = [f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>' for i in range(1, slide_count + 1)]
    rels += [
        f'<Relationship Id="rId{slide_count+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>',
        f'<Relationship Id="rId{slide_count+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>',
        f'<Relationship Id="rId{slide_count+3}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>',
    ]
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>"""


def image_rel_xml(image_targets: list[str]) -> str:
    rels = []
    for i, target in enumerate(image_targets, 1):
        rels.append(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{target}"/>')
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{''.join(rels)}</Relationships>"""


def make_dirs() -> None:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    for path in [
        BUILD / "_rels",
        BUILD / "ppt" / "_rels",
        BUILD / "ppt" / "slides" / "_rels",
        BUILD / "ppt" / "slides",
        BUILD / "ppt" / "media",
        BUILD / "docProps",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def add_media(name: str, src: Path) -> None:
    shutil.copyfile(src, BUILD / "ppt" / "media" / name)


def build_slides() -> list[tuple[str, list[str]]]:
    arch = ASSETS / "overall_architecture_v4.png"
    etsm = ASSETS / "etsm_block_v2.png"
    skip = ASSETS / "skip_fusion_gate.png"
    vis = ASSETS / "brats_visualization_all_modalities5.png"
    fail = ASSETS / "brats_f3_failure_cases_zoom.png"

    slides: list[tuple[str, list[str]]] = []

    shapes = [
        textbox(20, 850_000, 1_320_000, 11_600_000, 1_000_000, ["基于高效三视图状态空间建模的脑肿瘤MRI分割网络"], size=3200, color=COLORS["ink"], bold=True, align="ctr"),
        textbox(21, 1_600_000, 2_520_000, 10_200_000, 600_000, ["BraTS2020五折验证 | 轻量化三视图建模 | 边界距离误差改善"], size=1600, color=COLORS["muted"], align="ctr"),
        textbox(22, 2_000_000, 4_050_000, 2_650_000, 1_050_000, ["Dice", "85.27 → 85.53"], size=1550, color=COLORS["blue"], bold=True, align="ctr", fill="EFF6FF", line="BFDBFE", radius=True),
        textbox(23, 5_350_000, 4_050_000, 2_650_000, 1_050_000, ["HD95", "4.606 → 4.077"], size=1550, color=COLORS["green"], bold=True, align="ctr", fill="ECFDF5", line="A7F3D0", radius=True),
        textbox(24, 8_700_000, 4_050_000, 2_650_000, 1_050_000, ["Peak memory", "4.22 → 2.46 GiB"], size=1550, color=COLORS["amber"], bold=True, align="ctr", fill="FFFBEB", line="FDE68A", radius=True),
        footer_xml(1),
    ]
    slides.append((slide_xml("".join(shapes)), []))

    shapes = [
        title_xml("研究背景与问题", "Background"),
        textbox(20, 900_000, 1_420_000, 3_650_000, 4_700_000, ["脑肿瘤MRI分割难点", "边界模糊、形态不规则", "增强肿瘤区域体积小", "跨切片结构连续性要求高"], size=1700, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        textbox(21, 4_850_000, 1_420_000, 3_650_000, 4_700_000, ["现有方法不足", "CNN局部感受野有限", "Transformer在体数据上开销高", "直接三维Mamba序列规模较大"], size=1700, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        textbox(22, 8_800_000, 1_420_000, 3_650_000, 4_700_000, ["本文切入点", "三视图降低体建模规模", "共享SS2D减少重复参数", "解码端兼顾语义与边界细节"], size=1700, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        footer_xml(2),
    ]
    slides.append((slide_xml("".join(shapes)), []))

    shapes = [
        title_xml("相关工作与方法定位", "Motivation"),
        table_xml(20, 850_000, 1_280_000, 11_650_000, 3_900_000, [
            ["方法类别", "代表方法", "主要特点", "不足"],
            ["CNN/nnU-Net", "U-Net, 3D U-Net, nnU-Net", "局部细节强、训练策略成熟", "长程依赖建模有限"],
            ["Transformer", "TransUNet, UNETR", "全局关联能力强", "三维体数据开销较高"],
            ["医学Mamba", "U-Mamba, SegMamba", "线性序列建模", "体特征扫描仍受DHW影响"],
            ["多视图方法", "Multiplanner U-Net", "利用正交视图互补", "独立分支参数重复、交互偏晚"],
            ["本文ETSM", "三视图共享SS2D", "HW+DW+DH序列项、重建前融合", "极小病灶响应仍需加强"],
        ]),
        textbox(21, 1_100_000, 5_550_000, 10_900_000, 700_000, ["定位：不是简单增加模块，而是在三维结构表达、边界恢复和资源开销之间做折中。"], size=1800, color=COLORS["blue_dark"], bold=True, align="ctr"),
        footer_xml(3),
    ]
    slides.append((slide_xml("".join(shapes)), []))

    ix, iy, iw, ih = fit_image(arch, 750_000, 1_250_000, 7_200_000, 4_700_000)
    shapes = [
        title_xml("总体网络结构", "Architecture"),
        image_xml(20, "rId1", ix, iy, iw, ih),
        textbox(21, 8_350_000, 1_420_000, 3_850_000, 3_600_000, ["整体流程", "编码端：ETSM增强多方向上下文", "解码端：低分辨率阶段补全局结构", "跳跃连接：语义引导标定浅层细节", "输出：WT / TC / ET三类区域评估"], size=1500, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        textbox(22, 8_350_000, 5_300_000, 3_850_000, 600_000, ["主模型中：解码端ETSM与Skip Fusion Gate仅在前两个低分辨率阶段启用。"], size=1350, color=COLORS["muted"]),
        footer_xml(4),
    ]
    slides.append((slide_xml("".join(shapes)), ["image1.png"]))

    ix, iy, iw, ih = fit_image(etsm, 650_000, 1_260_000, 7_100_000, 4_600_000)
    shapes = [
        title_xml("核心模块：ETSM", "Efficient Tri-view State-space Modeling"),
        image_xml(20, "rId1", ix, iy, iw, ih),
        textbox(21, 8_150_000, 1_350_000, 4_200_000, 3_000_000, ["关键设计", "三维特征投影为 axial / coronal / sagittal 三视图", "三个视图共享SS2D扫描参数", "跨视图门控在三维重建前融合信息"], size=1450, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        textbox(22, 8_150_000, 4_650_000, 4_200_000, 1_250_000, ["序列规模直观变化", "DHW  →  HW + DW + DH"], size=1700, color=COLORS["blue"], bold=True, align="ctr", fill="EFF6FF", line="BFDBFE", radius=True),
        footer_xml(5),
    ]
    slides.append((slide_xml("".join(shapes)), ["image2.png"]))

    ix, iy, iw, ih = fit_image(skip, 6_900_000, 1_420_000, 5_100_000, 2_550_000)
    shapes = [
        title_xml("阶段感知解码与跳跃标定", "Decoder"),
        textbox(20, 850_000, 1_380_000, 5_500_000, 2_100_000, ["阶段感知解码", "低分辨率层：使用ETSM补偿全局结构", "高分辨率层：保留卷积细化局部边界", "避免全层ETSM带来的额外显存开销"], size=1500, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        textbox(21, 850_000, 3_850_000, 5_500_000, 1_850_000, ["语义引导跳跃标定", "浅层skip包含边缘细节，也可能包含背景噪声", "解码端高级语义生成门控", "残差式双向调节，减少过度抑制"], size=1500, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        image_xml(22, "rId1", ix, iy, iw, ih),
        textbox(23, 7_100_000, 4_400_000, 4_850_000, 1_000_000, ["门控输出映射至[-1,1]，并由初始化为0.1的可学习系数控制扰动幅度。"], size=1350, color=COLORS["muted"]),
        footer_xml(6),
    ]
    slides.append((slide_xml("".join(shapes)), ["image3.png"]))

    shapes = [
        title_xml("实验设置", "BraTS2020"),
        textbox(20, 950_000, 1_280_000, 3_350_000, 4_400_000, ["数据集", "BraTS2020", "多模态MRI：T1、T1ce、T2、FLAIR", "评价区域：WT、TC、ET", "五折交叉验证"], size=1500, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        textbox(21, 4_900_000, 1_280_000, 3_350_000, 4_400_000, ["训练配置", "3d_fullres", "图像块：128×128×128", "批大小：2", "训练轮数：150", "SGD + Poly LR"], size=1500, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        textbox(22, 8_850_000, 1_280_000, 3_350_000, 4_400_000, ["评价指标", "Dice：区域重叠精度", "HD95：边界距离误差", "资源指标：参数量、前向时间、峰值显存", "统计：病例级配对检验"], size=1500, bullet=True, fill=COLORS["panel"], line=COLORS["line"], radius=True),
        footer_xml(7),
    ]
    slides.append((slide_xml("".join(shapes)), []))

    shapes = [
        title_xml("核心实验结果", "Results"),
        table_xml(20, 800_000, 1_250_000, 6_250_000, 3_050_000, [
            ["模型", "Dice/%", "HD95/mm"],
            ["nnU-Net", "85.49", "4.04"],
            ["SegMamba", "84.28", "4.78"],
            ["U-Mamba", "85.27", "4.606"],
            ["本文方法", "85.53", "4.077"],
        ]),
        textbox(21, 7_450_000, 1_260_000, 4_700_000, 820_000, ["相较U-Mamba"], size=1900, color=COLORS["ink"], bold=True, align="ctr"),
        textbox(22, 7_450_000, 2_250_000, 1_420_000, 1_050_000, ["Dice", "+0.26 pct"], size=1350, color=COLORS["blue"], bold=True, align="ctr", fill="EFF6FF", line="BFDBFE", radius=True),
        textbox(23, 8_980_000, 2_250_000, 1_420_000, 1_050_000, ["HD95", "-11.49%"], size=1350, color=COLORS["green"], bold=True, align="ctr", fill="ECFDF5", line="A7F3D0", radius=True),
        textbox(24, 10_510_000, 2_250_000, 1_420_000, 1_050_000, ["Memory", "-41.71%"], size=1350, color=COLORS["amber"], bold=True, align="ctr", fill="FFFBEB", line="FDE68A", radius=True),
        textbox(25, 7_600_000, 4_000_000, 4_350_000, 1_250_000, ["结论口径：保持区域重叠精度，同时降低状态空间基线的边界误差和资源开销。"], size=1550, color=COLORS["ink"], bold=True, align="ctr", fill=COLORS["panel"], line=COLORS["line"], radius=True),
        footer_xml(8),
    ]
    slides.append((slide_xml("".join(shapes)), []))

    ix1, iy1, iw1, ih1 = fit_image(vis, 650_000, 1_200_000, 5_700_000, 3_700_000)
    ix2, iy2, iw2, ih2 = fit_image(fail, 6_850_000, 1_200_000, 5_700_000, 3_700_000)
    shapes = [
        title_xml("可视化与失败案例", "Visualization"),
        image_xml(20, "rId1", ix1, iy1, iw1, ih1),
        image_xml(21, "rId2", ix2, iy2, iw2, ih2),
        textbox(22, 650_000, 5_100_000, 5_700_000, 850_000, ["典型病例：部分肿瘤核心、水肿区域和不规则边界预测更连续。"], size=1350, color=COLORS["ink"], fill=COLORS["panel"], line=COLORS["line"], radius=True),
        textbox(23, 6_850_000, 5_100_000, 5_700_000, 850_000, ["失败案例：极小ET区域存在漏分或响应减弱，f3波动主要受少数困难病例影响。"], size=1350, color=COLORS["red"], fill="FEF2F2", line="FECACA", radius=True),
        footer_xml(9),
    ]
    slides.append((slide_xml("".join(shapes)), ["image4.png", "image5.png"]))

    shapes = [
        title_xml("总结与展望", "Conclusion"),
        textbox(20, 950_000, 1_250_000, 5_350_000, 2_400_000, ["主要结论", "ETSM以三视图共享SS2D降低体建模开销", "阶段感知解码更关注边界距离改善", "语义引导跳跃标定有助于协调全局结构与局部细节"], size=1500, bullet=True, fill="EFF6FF", line="BFDBFE", radius=True),
        textbox(21, 7_000_000, 1_250_000, 5_350_000, 2_400_000, ["局限与后续", "极小增强肿瘤区域仍不稳定", "平均池化投影可能削弱细粒度响应", "后续考虑尺度感知投影、自适应视图权重和边界约束"], size=1500, bullet=True, fill="FFF7ED", line="FED7AA", radius=True),
        textbox(22, 1_600_000, 4_600_000, 10_100_000, 900_000, ["一句话总结：在保持分割精度的同时，降低三维状态空间基线的边界误差和资源开销。"], size=1900, color=COLORS["blue_dark"], bold=True, align="ctr"),
        textbox(23, 4_450_000, 6_100_000, 4_450_000, 450_000, ["谢谢，请批评指正"], size=1800, color=COLORS["ink"], bold=True, align="ctr"),
        footer_xml(10),
    ]
    slides.append((slide_xml("".join(shapes)), []))
    return slides


def main() -> None:
    make_dirs()
    slides = build_slides()

    media_sources = {
        "image1.png": ASSETS / "overall_architecture_v4.png",
        "image2.png": ASSETS / "etsm_block_v2.png",
        "image3.png": ASSETS / "skip_fusion_gate.png",
        "image4.png": ASSETS / "brats_visualization_all_modalities5.png",
        "image5.png": ASSETS / "brats_f3_failure_cases_zoom.png",
    }
    for name, src in media_sources.items():
        add_media(name, src)

    write(BUILD / "[Content_Types].xml", content_types(len(media_sources), len(slides)))
    write(
        BUILD / "_rels" / ".rels",
        """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>""",
    )
    write(BUILD / "ppt" / "presentation.xml", presentation_xml(len(slides)))
    write(BUILD / "ppt" / "_rels" / "presentation.xml.rels", presentation_rels(len(slides)))
    write(BUILD / "ppt" / "presProps.xml", "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><p:presentationPr xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\"/>")
    write(BUILD / "ppt" / "viewProps.xml", "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><p:viewPr xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\"/>")
    write(BUILD / "ppt" / "tableStyles.xml", "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><a:tblStyleLst xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" def=\"{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}\"/>")
    write(BUILD / "docProps" / "app.xml", "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><Properties xmlns=\"http://schemas.openxmlformats.org/officeDocument/2006/extended-properties\"><Application>Codex</Application><Slides>10</Slides></Properties>")
    write(BUILD / "docProps" / "core.xml", "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><cp:coreProperties xmlns:cp=\"http://schemas.openxmlformats.org/package/2006/metadata/core-properties\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:title>脑肿瘤MRI分割汇报PPT</dc:title><dc:creator>Codex</dc:creator></cp:coreProperties>")

    for i, (xml, image_names) in enumerate(slides, 1):
        write(BUILD / "ppt" / "slides" / f"slide{i}.xml", xml)
        if image_names:
            write(BUILD / "ppt" / "slides" / "_rels" / f"slide{i}.xml.rels", image_rel_xml(image_names))

    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(BUILD):
            for file in files:
                path = Path(root) / file
                zf.write(path, path.relative_to(BUILD))
    shutil.rmtree(BUILD)
    print(OUT)


if __name__ == "__main__":
    main()
