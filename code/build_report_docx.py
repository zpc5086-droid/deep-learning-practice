"""把 report/实验7实验报告.md 转换为排版后的 Word 文档。

支持本报告用到的 Markdown 子集：
- 一级/二级/三级标题、封面、目录
- 段落、粗体、行内代码、斜体、引用
- 管道表格（自动表头底色、重复表头）
- 代码块（灰底等宽）
- 图片 + 图注
- LaTeX 行内/行间公式（转 OMML，Word 原生公式）
- 分页标记 <!-- pagebreak -->
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

import latex2mathml.converter as latex2mathml
import mathml2omml
from lxml import etree

import matplotlib
matplotlib.use("Agg")
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from PIL import Image

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
ROOT = LAB.parent
MD_PATH = LAB / "report" / "PB23231832+赵鹏程+电商客服FAQ自动问答系统.md"
OUT_PATH = LAB / "report" / "PB23231832+赵鹏程+电商客服FAQ自动问答系统.docx"
EQ_DIR = LAB / "report" / "equations"
EQ_DIR.mkdir(parents=True, exist_ok=True)

BODY_EA = "宋体"
HEAD_EA = "微软雅黑"
BODY_ASCII = "Times New Roman"
CODE_ASCII = "Consolas"
DARK_BLUE = RGBColor(0x1F, 0x38, 0x64)
MID_BLUE = RGBColor(0x2E, 0x54, 0x96)
GRAY = RGBColor(0x59, 0x59, 0x59)
LIGHT_RED = RGBColor(0x9C, 0x27, 0x00)


def set_run_font(run, ascii_font=BODY_ASCII, eastasia=BODY_EA, size=10.5,
                 bold=None, italic=None, color=None):
    run.font.name = ascii_font
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), eastasia)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def shade(element, fill):
    pPr = element.get_or_add_pPr() if hasattr(element, "get_or_add_pPr") else element
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def strip_omml_boxes(omml):
    """mathml2omml 会把每个分组包进 <m:box>；LibreOffice 会把它画成可见方框。

    这里递归去掉 m:box 外壳，只保留 m:e 的内容，Word/LibreOffice 都能正常显示。
    """
    if "xmlns:m=" not in omml:
        omml = omml.replace("<m:oMath>", f'<m:oMath {nsdecls("m")}>', 1)
    root = etree.fromstring(omml.encode("utf-8"))

    def walk(el):
        for child in list(el):
            walk(child)
            if child.tag == f"{{{MATH_NS}}}box":
                idx = list(el).index(child)
                e = child.find(f"{{{MATH_NS}}}e")
                kids = list(e) if e is not None else list(child)
                el.remove(child)
                for k, kid in enumerate(kids):
                    el.insert(idx + k, kid)

    walk(root)
    etree.register_namespace("m", MATH_NS)
    return etree.tostring(root, encoding="unicode")


def add_math(paragraph, latex_text, display=False):
    """把 LaTeX 转成 OMML 并挂到段落上；失败则退化为等宽文本。"""
    try:
        mathml = latex2mathml.convert(latex_text.strip())
        omml = mathml2omml.convert(mathml)
        if not omml.lstrip().startswith("<m:oMath"):
            raise ValueError("not an oMath")
        omml = strip_omml_boxes(omml)
        if "xmlns:m=" not in omml:
            omml = omml.replace("<m:oMath>", f'<m:oMath {nsdecls("m")}>', 1)
        paragraph._p.append(parse_xml(omml))
        if display:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.space_after = Pt(5)
        return True
    except Exception:
        run = paragraph.add_run(latex_text)
        set_run_font(run, CODE_ASCII, "宋体", 9, color=LIGHT_RED)
        return False


def latex_to_plain(s):
    """行内公式转纯文本：只保留符号，避免 LibreOffice 给每个行内公式画框。"""
    s = s.strip()
    repl = {
        r"\mathbb{R}": "R",
        r"\|": "‖",
        r"\in": "∈",
        r"\odot": "⊙",
        r"\cdot": "·",
        r"\sigma": "σ",
        r"\tanh": "tanh",
        r"\partial": "∂",
        r"\sum": "Σ",
        r"\prod": "Π",
        r"\sqrt": "√",
        r"\left": "",
        r"\right": "",
        r"\big": "",
        r"\ldots": "…",
        r"\quad": "  ",
        r"\qquad": "    ",
    }
    for a, b in repl.items():
        s = s.replace(a, b)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    return s


def clean_math_for_mathtext(s):
    s = s.strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\\mathrm{\1}", s)
    s = s.replace(r"\operatorname{diag}", r"\mathrm{diag}")
    s = s.replace(r"\mathbb{R}", "R")
    s = s.replace(r"\big(", "(").replace(r"\big)", ")")
    s = s.replace(r"\big[", "[").replace(r"\big]", "]")
    s = s.replace(r"\odot", r"\circ")
    s = s.replace("\n", " ")
    return s


def add_equation_image(doc, latex_text, idx):
    """把行间公式渲染成高分辨率 PNG，避免 OMML 在不同阅读器中的边框/缺字。"""
    try:
        clean = clean_math_for_mathtext(latex_text)
        path = EQ_DIR / f"eq_{idx:02d}.png"
        mathtext.math_to_image(
            "$" + clean + "$",
            str(path),
            dpi=600,
            format="png",
            prop=FontProperties(size=12),
        )
        with Image.open(path) as im:
            w, h = im.size
        # 按 600 dpi 的物理尺寸放大 1.35 倍，正文 10.5pt 时公式约 16pt，清晰可读
        width_cm = max(4.0, min(15.5, (w / 600.0) * 2.54 * 1.35))
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(6)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        return True
    except Exception:
        p = doc.add_paragraph()
        return add_math(p, latex_text, display=True)


TOKEN_RE = re.compile(r"(\*\*.+?\*\*|`[^`\n]+`|\*[^*\n]+\*|\\\(.+?\\\))")


def add_inline(paragraph, text, size=10.5, base_bold=False, color=None):
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            run = paragraph.add_run(text[pos:m.start()])
            set_run_font(run, size=size, bold=base_bold, color=color)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            # 递归处理粗体内部的 `code` / *italic* / \(公式\)
            add_inline(paragraph, tok[2:-2], size=size, base_bold=True, color=color)
        elif tok.startswith("`") and tok.endswith("`"):
            run = paragraph.add_run(tok[1:-1])
            set_run_font(run, CODE_ASCII, "宋体", size - 0.8, color=LIGHT_RED)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            run = paragraph.add_run(tok[1:-1])
            set_run_font(run, size=size, italic=True, bold=base_bold, color=color)
        elif tok.startswith("\\(") and tok.endswith("\\)"):
            run = paragraph.add_run(latex_to_plain(tok[2:-2]))
            set_run_font(run, size=size, italic=True, bold=base_bold, color=color)
        pos = m.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_font(run, size=size, bold=base_bold, color=color)


def add_code_block(doc, code_lines):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.25)
    p.paragraph_format.right_indent = Cm(0.1)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = 1.0
    shade(p._p, "F4F6F8")
    for idx, line in enumerate(code_lines):
        run = p.add_run(line)
        set_run_font(run, CODE_ASCII, "宋体", 8.3)
        if idx != len(code_lines) - 1:
            run.add_break()
    return p


def add_picture(doc, path, width_cm=16.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(9)
    run = p.add_run(text.strip().strip("*").replace("`", ""))
    set_run_font(run, size=9, color=GRAY, italic=True)


def add_table(doc, header, rows):
    ncols = len(header)
    table = doc.add_table(rows=1, cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    font_size = 9.0 if ncols <= 5 else 7.8
    # 表头
    hdr = table.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)
    for j, text in enumerate(header):
        cell = hdr.cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        add_inline(p, text, size=font_size, base_bold=True)
        shade(cell._tc.get_or_add_tcPr(), "DCE6F1")
    # 数据行
    for row in rows:
        cells = table.add_row().cells
        for j, text in enumerate(row[:ncols]):
            cell = cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            add_inline(p, text, size=font_size)
    # 防止一行跨页被拆成两半
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        cantSplit = OxmlElement("w:cantSplit")
        cantSplit.set(qn("w:val"), "true")
        trPr.append(cantSplit)
    # 表后间距
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_bullet(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.65)
    p.paragraph_format.first_line_indent = Cm(-0.35)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("• ")
    set_run_font(run, size=10.5)
    add_inline(p, text)


def add_numbered(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.65)
    p.paragraph_format.first_line_indent = Cm(-0.45)
    p.paragraph_format.space_after = Pt(2)
    add_inline(p, text)


def add_quote(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.right_indent = Cm(0.3)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    # 左侧竖线
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "12")
    left.set(qn("w:space"), "6")
    left.set(qn("w:color"), "8EA9DB")
    pBdr.append(left)
    pPr.append(pBdr)
    add_inline(p, text, size=10, color=GRAY)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    set_run_font(run, size=9, color=GRAY)


def setup_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = BODY_ASCII
    normal.font.size = Pt(10.5)
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), BODY_EA)
    pf = normal.paragraph_format
    pf.line_spacing = 1.28
    pf.space_after = Pt(4)
    pf.space_before = Pt(0)

    specs = [
        ("Heading 1", 16, DARK_BLUE, 14, 7),
        ("Heading 2", 13, MID_BLUE, 10, 5),
        ("Heading 3", 11.5, MID_BLUE, 8, 4),
    ]
    for name, size, color, before, after in specs:
        st = doc.styles[name]
        st.font.name = HEAD_EA
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), HEAD_EA)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True


def setup_section(doc):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(1.9)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)

    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = hp.add_run("大作业　电商客服 FAQ 自动问答系统")
    set_run_font(run, HEAD_EA, HEAD_EA, 8.5, color=GRAY)
    # 页眉下边线
    pPr = hp._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "BFBFBF")
    pBdr.append(bottom)
    pPr.append(pBdr)

    add_page_number(section.footer.paragraphs[0])


def parse_table(lines, start):
    header = [c.strip() for c in lines[start].strip().strip("|").split("|")]
    rows = []
    i = start + 2
    while i < len(lines) and lines[i].strip().startswith("|"):
        if set(lines[i].strip().replace("|", "").replace(":", "")) <= {"-", " "}:
            i += 1
            continue
        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        rows.append(cells)
        i += 1
    return header, rows, i


def main():
    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    doc = Document()
    setup_styles(doc)
    setup_section(doc)
    doc.core_properties.title = "《深度学习实践》大作业：电商客服 FAQ 自动问答系统"
    doc.core_properties.subject = "深度学习实践 大作业 进阶题4"
    doc.core_properties.author = "PB23231832 赵鹏程"

    buf = []
    title_done = False
    subtitle_done = False
    cover_break_done = False
    eq_idx = 0

    def flush():
        nonlocal buf
        if not buf:
            return
        text = "".join(buf).strip()
        buf = []
        if not text:
            return
        p = doc.add_paragraph()
        add_inline(p, text)

    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()
        s = line.strip()

        if not s:
            flush()
            i += 1
            continue

        if s == "<!-- pagebreak -->":
            flush()
            doc.add_page_break()
            i += 1
            continue

        # 图片
        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", s)
        if m:
            flush()
            img = (MD_PATH.parent / m.group(2)).resolve()
            if img.exists():
                width = 15.0 if "attention" in img.name else 16.2
                add_picture(doc, img, width)
            # 跳过空行，找图注
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*图"):
                add_caption(doc, lines[j].strip())
                i = j + 1
            else:
                i += 1
            continue

        # 代码块
        if s.startswith("```"):
            flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            add_code_block(doc, code)
            continue

        # 表格
        if s.startswith("|") and i + 1 < len(lines) and "---" in lines[i + 1]:
            flush()
            header, rows, i = parse_table(lines, i)
            add_table(doc, header, rows)
            continue

        # 标题
        if s.startswith("# "):
            flush()
            text = s[2:].strip()
            if not title_done:
                spacer = doc.add_paragraph()
                spacer.paragraph_format.space_before = Pt(30)
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(20)
                p.paragraph_format.space_after = Pt(8)
                run = p.add_run(text)
                set_run_font(run, HEAD_EA, HEAD_EA, 24, bold=True, color=DARK_BLUE)
                title_done = True
            else:
                p = doc.add_paragraph(style="Heading 1")
                add_inline(p, text, size=16, base_bold=True, color=DARK_BLUE)
            i += 1
            continue

        if s.startswith("## "):
            flush()
            text = s[3:].strip()
            if not subtitle_done and not cover_break_done and text.startswith("基于"):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(6)
                run = p.add_run(text)
                set_run_font(run, HEAD_EA, HEAD_EA, 14, bold=True, color=MID_BLUE)
                subtitle_done = True
            else:
                p = doc.add_paragraph(style="Heading 1")
                add_inline(p, text, size=16, base_bold=True, color=DARK_BLUE)
            i += 1
            continue

        if s.startswith("### "):
            flush()
            p = doc.add_paragraph(style="Heading 2")
            add_inline(p, s[4:].strip(), size=13, base_bold=True, color=MID_BLUE)
            i += 1
            continue

        if s.startswith("#### "):
            flush()
            p = doc.add_paragraph(style="Heading 3")
            add_inline(p, s[4:].strip(), size=11.5, base_bold=True, color=MID_BLUE)
            i += 1
            continue

        # 行间公式
        if s.startswith("\\["):
            flush()
            formula = s[2:]
            i += 1
            while i < len(lines) and "\\]" not in lines[i]:
                formula += "\n" + lines[i]
                i += 1
            if i < len(lines):
                formula += "\n" + lines[i].split("\\]")[0]
                i += 1
            add_equation_image(doc, formula, eq_idx)
            eq_idx += 1
            continue

        # 水平线：第一个作为封面结束分页，其余忽略
        if s in ("---", "***", "___"):
            flush()
            if not cover_break_done and title_done:
                doc.add_page_break()
                cover_break_done = True
            i += 1
            continue

        # 封面元信息（**实验日期：** ... 等）单独成段，避免被合并成一行
        if s.startswith("**") and s.find("**", 2) > 0:
            label_end = s.find("**", 2)
            if s[2:label_end].rstrip().endswith("："):
                flush()
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(2)
                add_inline(p, s, size=10.5)
                i += 1
                continue

        if s.startswith(">"):
            flush()
            add_quote(doc, s.lstrip("> ").strip())
            i += 1
            continue

        if s.startswith("- ") or s.startswith("* "):
            flush()
            add_bullet(doc, s[2:].strip())
            i += 1
            continue

        if re.match(r"^\d+\.\s+", s):
            flush()
            add_numbered(doc, s)
            i += 1
            continue

        # 图注（未被图片消费时）
        if s.startswith("*图") and s.endswith("*"):
            flush()
            add_caption(doc, s)
            i += 1
            continue

        # 普通段落；连续行合并
        buf.append(s)
        i += 1

    flush()
    doc.save(OUT_PATH)

    # 重新打开做基础校验
    check = Document(OUT_PATH)
    n_paras = len(check.paragraphs)
    n_tables = len(check.tables)
    n_images = len(check.inline_shapes)
    print(f"saved: {OUT_PATH}")
    print(f"paragraphs={n_paras} tables={n_tables} images={n_images}")
    assert n_paras > 80 and n_tables >= 8 and n_images >= 8, "docx content looks incomplete"


if __name__ == "__main__":
    main()
