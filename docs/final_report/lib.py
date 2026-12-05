"""python-docx helpers for the DATA 298B final report (APA 7 student-paper style)."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
FONT = "Times New Roman"


class Report:
    def __init__(self) -> None:
        self.doc = Document()
        self.tables: list[tuple[int, str]] = []
        self.figures: list[tuple[int, str]] = []
        self._setup()

    # ------------------------------------------------------------------ setup
    def _setup(self) -> None:
        d = self.doc
        sec = d.sections[0]
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Inches(1))
        st = d.styles
        normal = st["Normal"]
        normal.font.name = FONT
        normal.font.size = Pt(12)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = normal.paragraph_format
        pf.line_spacing = 2.0
        pf.space_after = Pt(0)
        pf.space_before = Pt(0)
        for name, size, bold, italic, center in [
            ("Heading 1", 14, True, False, True),
            ("Heading 2", 12, True, False, False),
            ("Heading 3", 12, True, True, False),
        ]:
            h = st[name]
            h.font.name = FONT
            h.font.size = Pt(size)
            h.font.bold = bold
            h.font.italic = italic
            h.font.color.rgb = RGBColor(0, 0, 0)
            rpr = h.element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts")
                rpr.append(fonts)
            for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                fonts.set(qn(attr), FONT)
            for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if fonts.get(qn(theme_attr)) is not None:
                    del fonts.attrib[qn(theme_attr)]
            h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
            h.paragraph_format.space_before = Pt(12)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.line_spacing = 2.0
            h.paragraph_format.keep_with_next = True
        for name in ("List Bullet",):
            s = st[name]
            s.font.name = FONT
            s.font.size = Pt(12)
            s.paragraph_format.line_spacing = 2.0
        # Ask Word to refresh TOC / PAGEREF fields when the file is opened.
        settings = d.settings.element
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)
        self._footer_page_number(sec)

    def _footer_page_number(self, sec) -> None:
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._field(p, "PAGE", "1")

    # ---------------------------------------------------------------- fields
    @staticmethod
    def _field(paragraph, instr: str, placeholder: str = "") -> None:
        run = paragraph.add_run()
        fld = OxmlElement("w:fldChar")
        fld.set(qn("w:fldCharType"), "begin")
        fld.set(qn("w:dirty"), "true")
        run._r.append(fld)
        run2 = paragraph.add_run()
        it = OxmlElement("w:instrText")
        it.set(qn("xml:space"), "preserve")
        it.text = f" {instr} "
        run2._r.append(it)
        run3 = paragraph.add_run()
        sep = OxmlElement("w:fldChar")
        sep.set(qn("w:fldCharType"), "separate")
        run3._r.append(sep)
        paragraph.add_run(placeholder)
        run4 = paragraph.add_run()
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        run4._r.append(end)

    @staticmethod
    def _bookmark(paragraph, name: str, bid: int) -> None:
        start = OxmlElement("w:bookmarkStart")
        start.set(qn("w:id"), str(bid))
        start.set(qn("w:name"), name)
        end = OxmlElement("w:bookmarkEnd")
        end.set(qn("w:id"), str(bid))
        paragraph._p.insert(0, start)
        paragraph._p.append(end)

    # ----------------------------------------------------------------- text
    @staticmethod
    def _runs(paragraph, text: str, size: float | None = None, italic: bool = False) -> None:
        """Add text with **bold** and *italic* markup."""
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not part:
                continue
            if part.startswith("**"):
                r = paragraph.add_run(part[2:-2])
                r.bold = True
            elif part.startswith("*"):
                r = paragraph.add_run(part[1:-1])
                r.italic = True
            else:
                r = paragraph.add_run(part)
            if italic:
                r.italic = True
            if size:
                r.font.size = Pt(size)

    def _toc_heading(self, text: str, level: int):
        h = self.doc.add_heading(text, level=level)
        if not hasattr(self, "headings"):
            self.headings = []
        n = len(self.headings) + 1
        self._bookmark(h, f"_TocH{n}", 3000 + n)
        self.headings.append((n, level, text))
        return h

    def h1(self, text: str, new_page: bool = True):
        if new_page:
            self.page_break()
        return self._toc_heading(text, 1)

    def h2(self, text: str):
        return self._toc_heading(text, 2)

    def h3(self, text: str):
        return self.doc.add_heading(text, level=3)

    def p(self, text: str, indent: bool = True, align=None, italic: bool = False, spacing: float | None = None):
        para = self.doc.add_paragraph()
        if indent:
            para.paragraph_format.first_line_indent = Inches(0.5)
        if align is not None:
            para.alignment = align
        if spacing is not None:
            para.paragraph_format.line_spacing = spacing
        self._runs(para, text, italic=italic)
        return para

    def center(self, text: str, bold: bool = False, size: float | None = None, spacing: float | None = None):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if spacing is not None:
            para.paragraph_format.line_spacing = spacing
        r = para.add_run(text)
        r.bold = bold
        if size:
            r.font.size = Pt(size)
        return para

    def eq(self, text: str):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = para.add_run(text)
        r.italic = True
        return para

    def bullets(self, items: list[str]):
        for it in items:
            para = self.doc.add_paragraph(style="List Bullet")
            self._runs(para, it)

    def numbered(self, items: list[str]):
        for i, it in enumerate(items, 1):
            para = self.doc.add_paragraph()
            para.paragraph_format.left_indent = Inches(0.5)
            para.paragraph_format.first_line_indent = Inches(-0.3)
            self._runs(para, f"{i}. {it}")

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # --------------------------------------------------------------- tables
    def table(self, title: str, headers: list[str], rows: list[list], note: str | None = None,
              widths: list[float] | None = None, size: float = 9.5):
        n = len(self.tables) + 1
        self.tables.append((n, title))
        lab = self.doc.add_paragraph()
        lab.paragraph_format.keep_with_next = True
        lab.paragraph_format.space_before = Pt(6)
        lab.paragraph_format.line_spacing = 2.0
        lab.add_run(f"Table {n}").bold = True
        self._bookmark(lab, f"_Tab{n}", 1000 + n)
        tt = self.doc.add_paragraph()
        tt.paragraph_format.keep_with_next = True
        tt.paragraph_format.line_spacing = 2.0
        tt.add_run(title).italic = True
        t = self.doc.add_table(rows=1, cols=len(headers))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._borders(t)
        for i, h in enumerate(headers):
            c = t.rows[0].cells[i]
            c.text = ""
            para = c.paragraphs[0]
            r = para.add_run(str(h))
            r.bold = True
            r.font.size = Pt(size)
            para.paragraph_format.line_spacing = 1.0
            self._shade(c, "E8ECF1")
        self._repeat_header(t.rows[0])
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                para = cells[i].paragraphs[0]
                para.paragraph_format.line_spacing = 1.0
                self._runs(para, str(v), size=size)
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Inches(w)
        if note:
            np_ = self.doc.add_paragraph()
            np_.paragraph_format.line_spacing = 1.0
            np_.paragraph_format.space_before = Pt(4)
            r = np_.add_run("Note. ")
            r.italic = True
            r.font.size = Pt(10)
            self._runs(np_, note, size=10)
        self.doc.add_paragraph().paragraph_format.line_spacing = 1.0
        return t

    @staticmethod
    def _shade(cell, hex_color: str) -> None:
        tcpr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hex_color)
        tcpr.append(shd)

    @staticmethod
    def _repeat_header(row) -> None:
        trpr = row._tr.get_or_add_trPr()
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        trpr.append(el)

    @staticmethod
    def _borders(table) -> None:
        tblpr = table._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), "4")
            e.set(qn("w:color"), "A6ADB5")
            borders.append(e)
        tblpr.append(borders)

    # -------------------------------------------------------------- figures
    def figure(self, path: str | Path, title: str, note: str | None = None, width: float = 6.0):
        path = Path(path)
        if not path.is_absolute():
            path = HERE / path
        n = len(self.figures) + 1
        self.figures.append((n, title))
        lab = self.doc.add_paragraph()
        lab.paragraph_format.keep_with_next = True
        lab.paragraph_format.space_before = Pt(6)
        lab.add_run(f"Figure {n}").bold = True
        self._bookmark(lab, f"_Fig{n}", 2000 + n)
        tt = self.doc.add_paragraph()
        tt.paragraph_format.keep_with_next = True
        tt.add_run(title).italic = True
        pic = self.doc.add_paragraph()
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.paragraph_format.line_spacing = 1.0
        pic.paragraph_format.keep_with_next = bool(note)
        pic.add_run().add_picture(str(path), width=Inches(width))
        if note:
            np_ = self.doc.add_paragraph()
            np_.paragraph_format.line_spacing = 1.0
            r = np_.add_run("Note. ")
            r.italic = True
            r.font.size = Pt(10)
            self._runs(np_, note, size=10)
        self.doc.add_paragraph().paragraph_format.line_spacing = 1.0
        return n

    # ------------------------------------------------------------ contents
    def toc(self):
        """Return an anchor; fill_toc() writes chapter/section lines with PAGEREF page numbers."""
        return self.doc.add_paragraph()

    @staticmethod
    def _hints() -> dict:
        import json
        f = Path(__file__).with_name("page_hints.json")
        return json.loads(f.read_text()) if f.exists() else {}

    def fill_toc(self, anchor) -> None:
        from docx.text.paragraph import Paragraph
        pages = self._hints().get("toc", [])
        cursor = anchor
        for n, level, text in getattr(self, "headings", []):
            new_p = OxmlElement("w:p")
            cursor._p.addnext(new_p)
            para = Paragraph(new_p, cursor._parent)
            para.paragraph_format.line_spacing = 1.5
            para.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            para.paragraph_format.left_indent = Inches(0.0 if level == 1 else 0.4)
            run = para.add_run(f"{text}\t")
            run.bold = level == 1
            self._field(para, f"PAGEREF _TocH{n} \\h", str(pages[n - 1]) if n <= len(pages) else "–")
            cursor = para

    def caption_list_placeholder(self, kind: str):
        """Return a paragraph after which the list of tables/figures is inserted at the end."""
        para = self.doc.add_paragraph()
        para._kind = kind  # type: ignore[attr-defined]
        return para

    def fill_caption_list(self, anchor, kind: str) -> None:
        items = self.tables if kind == "Table" else self.figures
        prefix = "_Tab" if kind == "Table" else "_Fig"
        pages = self._hints().get(kind, {})
        cursor = anchor
        for n, title in items:
            new_p = OxmlElement("w:p")
            cursor._p.addnext(new_p)
            from docx.text.paragraph import Paragraph
            para = Paragraph(new_p, cursor._parent)
            para.paragraph_format.line_spacing = 1.5
            para.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            para.paragraph_format.left_indent = Inches(0.9)
            para.paragraph_format.first_line_indent = Inches(-0.9)
            para.add_run(f"{kind} {n}\t" if False else f"{kind} {n}  {title}\t")
            self._field(para, f"PAGEREF {prefix}{n} \\h", str(pages.get(str(n), "–")))
            cursor = para

    def save(self, out: Path) -> None:
        self.doc.save(str(out))
