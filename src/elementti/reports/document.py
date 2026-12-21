"""Construct an Office Open XML document."""

import os
import re
import tempfile
from datetime import datetime, timezone

from elementti.metadata import APP_NAME

_DX_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


_DX_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


_DX_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


_DX_PAGE_W, _DX_PAGE_H, _DX_MARGIN = 11906, 16838, 1020  # A4 portrait, 1.8 cm margins (twips)


_DX_TEXT_W = _DX_PAGE_W - 2 * _DX_MARGIN


_DX_HEAD_FILL = "20334B"


def _dx_esc(text) -> str:
    text = "" if text is None else str(text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


class _DxRaw(str):
    """Ready-made XML (a plain str is escaped and wrapped in a run)."""


def _dx_run(text, bold=False, italic=False, color=None, size=None, font=None) -> _DxRaw:
    props = []
    if font:
        props.append(f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>')
    if bold:
        props.append("<w:b/>")
    if italic:
        props.append("<w:i/>")
    if color:
        props.append(f'<w:color w:val="{color}"/>')
    if size:
        props.append(f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>')
    rpr = f"<w:rPr>{''.join(props)}</w:rPr>" if props else ""
    return _DxRaw(f'<w:r>{rpr}<w:t xml:space="preserve">{_dx_esc(text)}</w:t></w:r>')


def _dx_runs(content) -> str:
    if content is None:
        return ""
    if isinstance(content, _DxRaw):
        return str(content)
    if isinstance(content, (list, tuple)):
        return "".join(_dx_runs(c) for c in content)
    return str(_dx_run(content))


def _mr(text, plain=False) -> str:
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return f'<m:r>{sty}<m:t xml:space="preserve">{_dx_esc(text)}</m:t></m:r>'


def _mt(text) -> str:
    """Set numbers and operators as upright text in an equation."""
    if re.search(r"[A-Za-z]{2,}", text):
        return f'<m:r><m:rPr><m:nor/></m:rPr><m:t xml:space="preserve">{_dx_esc(text)}</m:t></m:r>'
    return _mr(text, plain=True)


def _mf(num, den) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _md(inner, beg="(", end=")") -> str:
    pr = (
        ""
        if (beg, end) == ("(", ")")
        else f'<m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr>'
    )
    return f"<m:d>{pr}<m:e>{inner}</m:e></m:d>"


class _DxDoc:
    def __init__(self):
        self.body = []
        self.media = []

    def para(self, content="", style=None, keep_next=False, indent=None, after=None, align=None):
        """Append a paragraph to the document."""
        ppr = []
        if style:
            ppr.append(f'<w:pStyle w:val="{style}"/>')
        if keep_next:
            ppr.append("<w:keepNext/>")
        if after is not None:
            ppr.append(f'<w:spacing w:after="{after}"/>')
        if indent:
            ppr.append(f'<w:ind w:left="{indent}"/>')
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        p = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
        self.body.append(f"<w:p>{p}{_dx_runs(content)}</w:p>")

    def heading(self, level, text):
        """Append a heading at the requested level."""
        self.para(text, style=f"Heading{level}", keep_next=True)

    def bullet(self, content):
        """Append a bulleted paragraph."""
        self.para(
            ["•  ", content]
            if isinstance(content, str)
            else [_DxRaw(str(_dx_run("•  ")))] + list(content),
            indent=340,
            after=40,
        )

    def lead(self, text):
        """Start a paragraph with a labelled introduction."""
        self.para(text, keep_next=True)

    def math(self, omml, note=None):
        """Append a mathematical expression."""
        parts = omml if isinstance(omml, (list, tuple)) else [omml]
        gap = '<w:r><w:t xml:space="preserve">        </w:t></w:r>'
        eqs = gap.join(f"<m:oMath>{o}</m:oMath>" for o in parts)
        extra = _dx_runs(["      ", _dx_run(note, italic=True, color="595959")]) if note else ""
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="Formula"/></w:pPr>{eqs}{extra}</w:p>')

    def table(self, rows, widths, header=1, size=17, align=None):
        """Append a table with the supplied rows."""
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        border = 'w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"'
        out = [
            f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/>'
            f"<w:tblBorders><w:top {border}/><w:left {border}/><w:bottom {border}/><w:right {border}/>"
            f'<w:insideH {border}/><w:insideV {border}/></w:tblBorders><w:tblLayout w:type="fixed"/>'
            '<w:tblCellMar><w:top w:w="15" w:type="dxa"/><w:left w:w="60" w:type="dxa"/>'
            '<w:bottom w:w="15" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar></w:tblPr>'
            f"<w:tblGrid>{grid}</w:tblGrid>"
        ]
        for ri, row in enumerate(rows):
            head = ri < header
            trpr = "<w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if head else "") + "</w:trPr>"
            cells = []
            for ci, (cell, w) in enumerate(zip(row, widths)):
                shd = (
                    f'<w:shd w:val="clear" w:color="auto" w:fill="{_DX_HEAD_FILL}"/>'
                    if head
                    else ""
                )
                jc = align[ci] if align and not head else "left"
                runs = (
                    _dx_run(cell, bold=True, color="FFFFFF", size=size)
                    if head
                    else _dx_run(cell, size=size)
                )
                cells.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}</w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:before="0" w:after="0"/><w:jc w:val="{jc}"/></w:pPr>{runs}</w:p></w:tc>'
                )
            out.append(f"<w:tr>{trpr}{''.join(cells)}</w:tr>")
        out.append("</w:tbl>")
        self.body.append("".join(out))
        self.para("", after=60)

    def picture(self, png, caption):
        """Embed an image in the document."""
        import struct

        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Report figures must be PNG images.")
        width, height = struct.unpack(">II", png[16:24])
        if width <= 0 or height <= 0:
            raise ValueError("Report image dimensions are invalid.")
        index = len(self.media) + 1
        self.media.append(png)
        scale = min(_DX_TEXT_W * 635 / width, 4.65 * 914400 / height)
        cx, cy = round(width * scale), round(height * scale)
        label = _dx_esc(caption)
        drawing = (
            '<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/><w:spacing w:before="100" w:after="40"/></w:pPr><w:r><w:drawing>'
            '<wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{index}" name="Figure {index}" descr="{label}"/>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="0" name="figure{index}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="rIdImage{index}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            "</wp:inline></w:drawing></w:r></w:p>"
        )
        self.body.append(drawing)
        self.para(f"Figure {index}. {caption}", style="Caption")

    def save(self, path, title):
        """Write the document package through a temporary file."""
        import zipfile

        sect = (
            f'<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/>'
            f'<w:pgSz w:w="{_DX_PAGE_W}" w:h="{_DX_PAGE_H}"/>'
            f'<w:pgMar w:top="{_DX_MARGIN}" w:right="{_DX_MARGIN}" w:bottom="{_DX_MARGIN}" w:left="{_DX_MARGIN}" '
            'w:header="400" w:footer="400" w:gutter="0"/></w:sectPr>'
        )
        document = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<w:document xmlns:w="{_DX_W}" xmlns:m="{_DX_M}" xmlns:r="{_DX_R}"><w:body>'
            + "".join(self.body)
            + sect
            + "</w:body></w:document>"
        )
        footer = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:ftr xmlns:w="{_DX_W}" xmlns:r="{_DX_R}">'
            f'<w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>{_dx_runs(title)}'
            '<w:r><w:t xml:space="preserve">   |   page </w:t></w:r>'
            '<w:fldSimple w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple>'
            "</w:p></w:ftr>"
        )
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        files = {
            "[Content_Types].xml": (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Default Extension="png" ContentType="image/png"/>'
                '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
                '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
                '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
                '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
                '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
                "</Types>"
            ),
            "_rels/.rels": (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
                '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
                '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
                "</Relationships>"
            ),
            "word/_rels/document.xml.rels": (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
                '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>'
                '<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
                "</Relationships>"
            ),
            "word/document.xml": document,
            "word/styles.xml": _DX_STYLES,
            "word/settings.xml": (
                f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:settings xmlns:w="{_DX_W}" xmlns:m="{_DX_M}">'
                '<w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/>'
                '<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
                '<m:mathPr><m:mathFont m:val="Cambria Math"/><m:dispDef/></m:mathPr>'
                "</w:settings>"
            ),
            "word/footer1.xml": footer,
            "docProps/core.xml": (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
                'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
                f"<dc:title>{_dx_esc(title)}</dc:title><dc:creator>{_dx_esc(APP_NAME)}</dc:creator>"
                f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
                f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>'
            ),
            "docProps/app.xml": (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
                f"<Application>{_dx_esc(APP_NAME)}</Application></Properties>"
            ),
        }
        relationships = "".join(
            f'<Relationship Id="rIdImage{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/figure{i}.png"/>'
            for i in range(1, len(self.media) + 1)
        )
        files["word/_rels/document.xml.rels"] = files["word/_rels/document.xml.rels"].replace(
            "</Relationships>", relationships + "</Relationships>"
        )
        for i, png in enumerate(self.media, 1):
            files[f"word/media/figure{i}.png"] = png
        temporary = None
        try:
            descriptor, temporary = tempfile.mkstemp(
                prefix=".elementti_word_",
                suffix=".docx",
                dir=os.path.dirname(os.path.abspath(path)),
            )
            os.close(descriptor)
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
                for name, data in files.items():
                    z.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)
            os.replace(temporary, path)
            temporary = None
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass


_DX_STYLES = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{_DX_W}">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri" w:eastAsia="Calibri"/>
<w:sz w:val="20"/><w:szCs w:val="20"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="100" w:line="259" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:before="0" w:after="60"/></w:pPr><w:rPr><w:b/><w:color w:val="20334B"/><w:sz w:val="44"/><w:szCs w:val="44"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:after="200"/></w:pPr><w:rPr><w:color w:val="595959"/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:pBdr><w:bottom w:val="single" w:sz="8" w:space="2" w:color="20334B"/></w:pBdr><w:spacing w:before="280" w:after="120"/><w:outlineLvl w:val="0"/></w:pPr>
<w:rPr><w:b/><w:color w:val="20334B"/><w:sz w:val="30"/><w:szCs w:val="30"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:outlineLvl w:val="1"/></w:pPr>
<w:rPr><w:b/><w:color w:val="20334B"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Formula"><w:name w:val="Formula"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:before="40" w:after="100"/><w:ind w:left="567"/></w:pPr><w:rPr><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Methods"><w:name w:val="Methods text"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:pBdr><w:left w:val="single" w:sz="18" w:space="8" w:color="9FB7D3"/></w:pBdr><w:ind w:left="300"/><w:spacing w:after="160"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="Caption"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:after="140"/><w:keepLines/></w:pPr><w:rPr><w:color w:val="000000"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Footer"><w:name w:val="footer"/><w:basedOn w:val="Normal"/>
<w:pPr><w:jc w:val="center"/></w:pPr><w:rPr><w:color w:val="7F7F7F"/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:style>
</w:styles>'''
