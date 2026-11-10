# -*- coding: utf-8 -*-
"""把技术报告Markdown转换为定制样式的docx。

步骤：定制reference.docx样式 -> pandoc转换 -> python-docx后处理
（表格边距/跨页/表头底纹、目录域、页脚页码）。
"""
import re
import subprocess
import zipfile
import shutil
from pathlib import Path

DOCS = Path(__file__).parent
SRC_MD = DOCS / "舰载机甲板布局调度与放飞一体化算法系统技术报告.md"
TITLE = "舰载机甲板布局、路径与调度一体化算法系统技术报告"
REF_BASE = DOCS / "_ref_base.docx"
REF_ZH = DOCS / "_ref_zh.docx"
TMP_MD = DOCS / "_report_for_docx.md"
STAGE = DOCS / "_stage1.docx"
FINAL = DOCS / "舰载机甲板布局调度与放飞一体化算法系统技术报告.docx"

# ---------- 1. 定制 reference.docx ----------

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

RPR_SONG = '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="SimSun"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>'
RPR_YAHEI = ('<w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" '
             'w:eastAsia="Microsoft YaHei"/><w:b/><w:sz w:val="32"/><w:szCs w:val="32"/>'
             '<w:color w:val="1F3864"/></w:rPr>')

STYLES = {}

STYLES["Title"] = (
    '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/>'
    '<w:basedOn w:val="Normal"/><w:qFormat/>'
    '<w:pPr><w:spacing w:before="3600" w:after="480"/><w:jc w:val="center"/></w:pPr>'
    '<w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" w:eastAsia="Microsoft YaHei"/>'
    '<w:b/><w:sz w:val="44"/><w:szCs w:val="44"/><w:color w:val="000000"/></w:rPr></w:style>')

STYLES["Subtitle"] = (
    '<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/>'
    '<w:basedOn w:val="Normal"/><w:qFormat/>'
    '<w:pPr><w:spacing w:before="0" w:after="240"/><w:jc w:val="center"/></w:pPr>'
    '<w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" w:eastAsia="Microsoft YaHei"/>'
    '<w:sz w:val="28"/><w:szCs w:val="28"/><w:color w:val="595959"/></w:rPr></w:style>')

for hid, sz, before in (("Heading1", 32, 240), ("Heading2", 28, 200), ("Heading3", 24, 160)):
    STYLES[hid] = (
        f'<w:style w:type="paragraph" w:styleId="{hid}"><w:name w:val="Heading {hid[-1]}"/>'
        '<w:basedOn w:val="Normal"/><w:next w:val="BodyText"/><w:qFormat/>'
        '<w:pPr><w:keepNext/>'
        + ('<w:pageBreakBefore/>' if hid == "Heading1" else '')
        + f'<w:spacing w:before="{before}" w:after="140" w:line="312" w:lineRule="auto"/>'
          f'<w:outlineLvl w:val="{int(hid[-1]) - 1}"/></w:pPr>'
        '<w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" w:eastAsia="Microsoft YaHei"/>'
        f'<w:b/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/><w:color w:val="1F3864"/></w:rPr></w:style>')

STYLES["BodyText"] = (
    '<w:style w:type="paragraph" w:styleId="BodyText"><w:name w:val="Body Text"/>'
    '<w:basedOn w:val="Normal"/><w:pPr>'
    '<w:spacing w:before="0" w:after="80" w:line="312" w:lineRule="auto"/>'
    '<w:ind w:firstLine="480"/><w:jc w:val="both"/></w:pPr>'
    '<w:rPr><w:rFonts w:eastAsia="SimSun"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style>')

STYLES["FirstParagraph"] = (
    '<w:style w:type="paragraph" w:styleId="FirstParagraph"><w:name w:val="First Paragraph"/>'
    '<w:basedOn w:val="Normal"/><w:pPr>'
    '<w:spacing w:before="0" w:after="80" w:line="312" w:lineRule="auto"/>'
    '<w:ind w:firstLine="480"/><w:jc w:val="both"/></w:pPr>'
    '<w:rPr><w:rFonts w:eastAsia="SimSun"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style>')

STYLES["Compact"] = (
    '<w:style w:type="paragraph" w:styleId="Compact"><w:name w:val="Compact"/>'
    '<w:basedOn w:val="Normal"/><w:pPr>'
    '<w:spacing w:before="20" w:after="20" w:line="264" w:lineRule="auto"/></w:pPr>'
    '<w:rPr><w:rFonts w:eastAsia="SimSun"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:style>')

STYLES["SourceCode"] = (
    '<w:style w:type="paragraph" w:styleId="SourceCode"><w:name w:val="Source Code"/>'
    '<w:basedOn w:val="Normal"/><w:pPr>'
    '<w:spacing w:before="40" w:after="40" w:line="264" w:lineRule="auto"/>'
    '<w:shd w:val="clear" w:color="auto" w:fill="F5F5F5"/></w:pPr>'
    '<w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="SimSun"/>'
    '<w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr></w:style>')

STYLES["VerbatimChar"] = (
    '<w:style w:type="character" w:styleId="VerbatimChar"><w:name w:val="Verbatim Char"/>'
    '<w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="SimSun"/>'
    '<w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr></w:style>')

for sid, name in (("TableCaption", "Table Caption"), ("ImageCaption", "Image Caption")):
    STYLES[sid] = (
        f'<w:style w:type="paragraph" w:styleId="{sid}"><w:name w:val="{name}"/>'
        '<w:basedOn w:val="Normal"/><w:pPr>'
        '<w:spacing w:before="60" w:after="120"/><w:jc w:val="center"/></w:pPr>'
        '<w:rPr><w:rFonts w:eastAsia="SimSun"/><w:sz w:val="21"/><w:szCs w:val="21"/>'
        '<w:color w:val="595959"/></w:rPr></w:style>')


def replace_style(styles_xml: str, style_id: str, new_block: str) -> str:
    pattern = re.compile(
        r'<w:style [^>]*w:styleId="' + style_id + r'".*?</w:style>', re.S)
    if pattern.search(styles_xml):
        return pattern.sub(new_block, styles_xml, count=1)
    return styles_xml.replace('</w:styles>', new_block + '</w:styles>')


def build_reference():
    shutil.copyfile(REF_BASE, REF_ZH)
    zin = zipfile.ZipFile(REF_BASE)
    styles = zin.read("word/styles.xml").decode("utf-8")
    docxml = zin.read("word/document.xml").decode("utf-8")
    names = zin.namelist()

    styles = re.sub(
        r'<w:rPrDefault>.*?</w:rPrDefault>',
        '<w:rPrDefault><w:rPr>'
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
        'w:eastAsia="SimSun" w:cs="Times New Roman"/>'
        '<w:sz w:val="24"/><w:szCs w:val="24"/>'
        '<w:lang w:val="en-US" w:eastAsia="zh-CN" w:bidi="ar-SA"/>'
        '</w:rPr></w:rPrDefault>', styles, flags=re.S)
    styles = re.sub(
        r'<w:pPrDefault>.*?</w:pPrDefault>',
        '<w:pPrDefault><w:pPr>'
        '<w:spacing w:before="0" w:after="80" w:line="312" w:lineRule="auto"/>'
        '</w:pPr></w:pPrDefault>', styles, flags=re.S)
    for sid, block in STYLES.items():
        styles = replace_style(styles, sid, block)

    docxml = re.sub(r'<w:pgSz [^/]*/>',
                    '<w:pgSz w:w="11906" w:h="16838"/>', docxml)
    docxml = re.sub(r'<w:pgMar [^/]*/>',
                    '<w:pgMar w:top="1440" w:right="1701" w:bottom="1440" '
                    'w:left="1701" w:header="720" w:footer="720" w:gutter="0"/>',
                    docxml)

    with zipfile.ZipFile(REF_ZH, "w", zipfile.ZIP_DEFLATED) as zout:
        for n in names:
            data = zin.read(n)
            if n == "word/styles.xml":
                data = styles.encode("utf-8")
            elif n == "word/document.xml":
                data = docxml.encode("utf-8")
            zout.writestr(n, data)
    zin.close()


# ---------- 2. 准备正文md（去掉文内目录与标题行） ----------

def build_tmp_md():
    text = SRC_MD.read_text(encoding="utf-8")
    text = text.replace("# " + TITLE + "\n", "", 1)
    m = re.search(r"## 目录.*?(?=# 第1章 项目概述)", text, re.S)
    if not m:
        raise SystemExit("manual TOC block not found")
    text = text[:m.start()] + text[m.end():]
    TMP_MD.write_text(text, encoding="utf-8")


# ---------- 3. pandoc 转换 ----------

def run_pandoc():
    subprocess.run(
        ["pandoc", str(TMP_MD), "-o", str(STAGE),
         "-f", "markdown-subscript-superscript",
         "--reference-doc", str(REF_ZH),
         "--metadata", "title=" + TITLE,
         "--metadata", "lang=zh-CN"],
        check=True, cwd=str(DOCS))


# ---------- 4. python-docx 后处理 ----------

def postprocess():
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import parse_xml
    from docx.oxml.ns import qn, nsdecls
    from docx.shared import Pt

    doc = Document(str(STAGE))

    # 4.1 表格：边框、单元格边距、跨页控制、表头底纹
    borders = (
        "<w:tblBorders " + nsdecls("w") + ">"
        + "".join(f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="7F7F7F"/>'
                  for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
        + "</w:tblBorders>")
    cellmar = (
        "<w:tblCellMar " + nsdecls("w") + ">"
        '<w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
        '<w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
        "</w:tblCellMar>")

    for tbl in doc.tables:
        tblPr = tbl._tbl.tblPr
        tblPr.append(parse_xml(borders))
        tblPr.append(parse_xml(cellmar))
        for ri, row in enumerate(tbl.rows):
            trPr = row._tr.get_or_add_trPr()
            if trPr.find(qn("w:cantSplit")) is None:
                trPr.append(parse_xml("<w:cantSplit " + nsdecls("w") + "/>"))
            if ri == 0:
                if trPr.find(qn("w:tblHeader")) is None:
                    trPr.append(parse_xml("<w:tblHeader " + nsdecls("w") + "/>"))
                for cell in row.cells:
                    tcPr = cell._tc.get_or_add_tcPr()
                    tcPr.append(parse_xml(
                        '<w:shd %s w:val="clear" w:color="auto" w:fill="EDF2F7"/>'
                        % nsdecls("w")))

    # 4.2 在第一个一级标题前插入目录页
    anchor = None
    for p in doc.paragraphs:
        if p.style.name == "Heading 1":
            anchor = p
            break
    if anchor is None:
        raise SystemExit("Heading1 anchor not found")

    toc_title = parse_xml(
        "<w:p %s><w:pPr><w:pageBreakBefore/><w:keepNext/>"
        '<w:spacing w:before="240" w:after="240"/><w:jc w:val="center"/>'
        '<w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" '
        'w:eastAsia="Microsoft YaHei"/><w:b/><w:sz w:val="32"/></w:rPr></w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" '
        'w:eastAsia="Microsoft YaHei"/><w:b/><w:sz w:val="32"/><w:color w:val="1F3864"/>'
        '</w:rPr><w:t>目录</w:t></w:r></w:p>' % nsdecls("w"))

    def fld(kind):
        return ('<w:r %s><w:fldChar w:fldCharType="%s"/></w:r>'
                % (nsdecls("w"), kind))

    ns = nsdecls("w")
    toc_field = parse_xml(
        f'<w:p {ns}><w:pPr><w:spacing w:before="0" w:after="120"/></w:pPr>'
        + fld("begin")
        + f'<w:r {ns}><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u '
          '</w:instrText></w:r>'
        + fld("separate")
        + f'<w:r {ns}><w:t>（目录生成中，请在Word中右键更新域）</w:t></w:r>'
        + fld("end")
        + f'</w:p>')

    refresh_hint = parse_xml(
        f'<w:p {ns}><w:pPr><w:spacing w:before="0" w:after="240"/><w:jc w:val="center"/>'
        '<w:rPr><w:i/><w:color w:val="808080"/><w:sz w:val="18"/></w:rPr></w:pPr>'
        '<w:r><w:rPr><w:i/><w:color w:val="808080"/><w:sz w:val="18"/></w:rPr>'
        '<w:t>打开文档后请右键目录选择更新域以刷新页码</w:t></w:r></w:p>')

    anchor._p.addprevious(toc_title)
    anchor._p.addprevious(toc_field)
    anchor._p.addprevious(refresh_hint)

    # 4.3 页脚页码
    footer = doc.sections[0].footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run()
    r1._r.append(parse_xml('<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w")))
    r2 = fp.add_run()
    r2._r.append(parse_xml(
        '<w:instrText %s xml:space="preserve"> PAGE \\* arabic \\* MERGEFORMAT '
        "</w:instrText>" % nsdecls("w")))
    r3 = fp.add_run()
    r3._r.append(parse_xml('<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w")))
    for r in (r1, r2, r3):
        r.font.size = Pt(9)
        r.font.name = "Times New Roman"
        r._r.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")

    doc.save(str(FINAL))


if __name__ == "__main__":
    build_reference()
    build_tmp_md()
    run_pandoc()
    postprocess()
    print("built:", FINAL)
