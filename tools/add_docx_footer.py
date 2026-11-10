"""Add a centred page-number footer to a DOCX produced by pandoc.

Pandoc's docx writer does not emit a footer, so a delivered report has no page
numbers. This script adds a minimal footer part with a PAGE field and wires it
into the single section of the document.

    py tools/add_docx_footer.py docs/report.docx
"""

from __future__ import annotations

import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

FOOTER_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p><w:pPr><w:jc w:val="center"/></w:pPr>
    <w:r><w:fldChar w:fldCharType="begin"/></w:r>
    <w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
    <w:r><w:fldChar w:fldCharType="separate"/></w:r>
    <w:r><w:t>1</w:t></w:r>
    <w:r><w:fldChar w:fldCharType="end"/></w:r>
  </w:p>
</w:ftr>
"""

FOOTER_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"
)


def add_footer(path: Path) -> None:
    with zipfile.ZipFile(path) as source:
        if "word/footer1.xml" in source.namelist():
            print(f"{path}: footer already present")
            return
        with tempfile.TemporaryDirectory() as raw:
            work = Path(raw)
            source.extractall(work)
            names = [item.filename for item in source.infolist()]

            (work / "word" / "footer1.xml").write_text(FOOTER_XML, encoding="utf-8")

            rels_path = work / "word" / "_rels" / "document.xml.rels"
            rels = rels_path.read_text(encoding="utf-8")
            ids = [int(value) for value in re.findall(r'Id="rId(\d+)"', rels)]
            rel_id = f"rId{max(ids) + 1}"
            rels = rels.replace(
                "</Relationships>",
                f'<Relationship Id="{rel_id}" Type="http://schemas.openxmlformats.org/'
                f'officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
                "</Relationships>",
            )
            rels_path.write_text(rels, encoding="utf-8")

            document_path = work / "word" / "document.xml"
            document = document_path.read_text(encoding="utf-8")
            document = re.sub(
                r"(<w:sectPr[^>]*>)",
                r'\1<w:footerReference w:type="default" r:id="%s"/>' % rel_id,
                document,
                count=1,
            )
            document_path.write_text(document, encoding="utf-8")

            types_path = work / "[Content_Types].xml"
            types = types_path.read_text(encoding="utf-8")
            if "footer+xml" not in types:
                types = types.replace(
                    "</Types>",
                    f'<Override PartName="/word/footer1.xml" ContentType="{FOOTER_TYPE}"/>'
                    "</Types>",
                )
                types_path.write_text(types, encoding="utf-8")

            rebuilt = path.with_suffix(".tmp.docx")
            with zipfile.ZipFile(rebuilt, "w", zipfile.ZIP_DEFLATED) as target:
                for name in names:
                    target.write(work / name, name)
                target.write(work / "word" / "footer1.xml", "word/footer1.xml")
    shutil.move(str(rebuilt), str(path))
    print(f"{path}: page-number footer added")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    for item in argv[1:]:
        add_footer(Path(item))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
