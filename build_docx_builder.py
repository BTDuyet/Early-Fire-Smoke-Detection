"""
Script generate Word document (.docx) chuẩn theo chuẩn OpenXML (ECMA-376).
Không phụ thuộc vào thư viện ngoài, chỉ dùng standard library (zipfile, xml).
"""

import zipfile
import io
import os
import xml.sax.saxutils as saxutils

def escape(text):
    return saxutils.escape(str(text))

class DocxBuilder:
    def __init__(self):
        self.paragraphs = []
        
    def add_title(self, text):
        self.paragraphs.append(('title', text))
        
    def add_subtitle(self, text):
        self.paragraphs.append(('subtitle', text))
        
    def add_heading1(self, text):
        self.paragraphs.append(('h1', text))
        
    def add_heading2(self, text):
        self.paragraphs.append(('h2', text))
        
    def add_heading3(self, text):
        self.paragraphs.append(('h3', text))
        
    def add_paragraph(self, text, bold_prefix=None):
        self.paragraphs.append(('p', text, bold_prefix))
        
    def add_bullet(self, text, bold_prefix=None):
        self.paragraphs.append(('bullet', text, bold_prefix))
        
    def add_code_block(self, code):
        self.paragraphs.append(('code', code))
        
    def add_table(self, headers, rows):
        self.paragraphs.append(('table', headers, rows))
        
    def add_page_break(self):
        self.paragraphs.append(('page_break', None))

    def build(self, output_path):
        doc_xml_parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
            '<w:body>'
        ]
        
        for item in self.paragraphs:
            itype = item[0]
            if itype == 'title':
                text = escape(item[1])
                doc_xml_parts.append(
                    f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="400" w:after="200"/></w:pPr>'
                    f'<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:b/><w:color w:val="C00000"/><w:sz w:val="48"/></w:rPr>'
                    f'<w:t>{text}</w:t></w:r></w:p>'
                )
            elif itype == 'subtitle':
                text = escape(item[1])
                doc_xml_parts.append(
                    f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="100" w:after="400"/></w:pPr>'
                    f'<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:i/><w:color w:val="595959"/><w:sz w:val="28"/></w:rPr>'
                    f'<w:t>{text}</w:t></w:r></w:p>'
                )
            elif itype == 'h1':
                text = escape(item[1])
                doc_xml_parts.append(
                    f'<w:p><w:pPr><w:spacing w:before="360" w:after="160"/></w:pPr>'
                    f'<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:b/><w:color w:val="1F497D"/><w:sz w:val="34"/></w:rPr>'
                    f'<w:t>{text}</w:t></w:r></w:p>'
                )
            elif itype == 'h2':
                text = escape(item[1])
                doc_xml_parts.append(
                    f'<w:p><w:pPr><w:spacing w:before="260" w:after="120"/></w:pPr>'
                    f'<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:b/><w:color w:val="2E74B5"/><w:sz w:val="28"/></w:rPr>'
                    f'<w:t>{text}</w:t></w:r></w:p>'
                )
            elif itype == 'h3':
                text = escape(item[1])
                doc_xml_parts.append(
                    f'<w:p><w:pPr><w:spacing w:before="180" w:after="80"/></w:pPr>'
                    f'<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:b/><w:color w:val="333333"/><w:sz w:val="24"/></w:rPr>'
                    f'<w:t>{text}</w:t></w:r></w:p>'
                )
            elif itype == 'p':
                text = escape(item[1])
                bold_prefix = item[2]
                runs = []
                if bold_prefix:
                    bp = escape(bold_prefix)
                    runs.append(f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:b/><w:sz w:val="22"/></w:rPr><w:t xml:space="preserve">{bp} </w:t></w:r>')
                runs.append(f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>')
                doc_xml_parts.append(f'<w:p><w:pPr><w:spacing w:after="120"/><w:jc w:val="both"/></w:pPr>{"".join(runs)}</w:p>')
            elif itype == 'bullet':
                text = escape(item[1])
                bold_prefix = item[2]
                runs = []
                runs.append('<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:b/><w:color w:val="1F497D"/><w:sz w:val="22"/></w:rPr><w:t xml:space="preserve">  • </w:t></w:r>')
                if bold_prefix:
                    bp = escape(bold_prefix)
                    runs.append(f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:b/><w:sz w:val="22"/></w:rPr><w:t xml:space="preserve">{bp} </w:t></w:r>')
                runs.append(f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>')
                doc_xml_parts.append(f'<w:p><w:pPr><w:ind w:left="400"/><w:spacing w:after="80"/><w:jc w:val="both"/></w:pPr>{"".join(runs)}</w:p>')
            elif itype == 'code':
                code = escape(item[1])
                lines = code.split('\n')
                for l in lines:
                    el = escape(l)
                    doc_xml_parts.append(
                        f'<w:p><w:pPr><w:pBdr><w:left w:val="single" w:sz="12" w:space="4" w:color="2E74B5"/></w:pBdr>'
                        f'<w:shd w:val="clear" w:color="auto" w:fill="F2F4F7"/>'
                        f'<w:ind w:left="400" w:right="200"/>'
                        f'<w:spacing w:after="40"/></w:pPr>'
                        f'<w:r><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="19"/><w:color w:val="1E1E1E"/></w:rPr>'
                        f'<w:t xml:space="preserve">{el}</w:t></w:r></w:p>'
                    )
            elif itype == 'table':
                headers, rows = item[1], item[2]
                doc_xml_parts.append('<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/><w:tblBorders>'
                                     '<w:top w:val="single" w:sz="8" w:space="0" w:color="2E74B5"/>'
                                     '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="2E74B5"/>'
                                     '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D3DFEE"/>'
                                     '<w:insideV w:val="none"/>'
                                     '</w:tblBorders></w:tblPr>')
                # Header row
                doc_xml_parts.append('<w:tr><w:trPr><w:tblHeader/></w:trPr>')
                for h in headers:
                    eh = escape(h)
                    doc_xml_parts.append(
                        f'<w:tc><w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="1F497D"/><w:tcMar><w:top w:w="120"/><w:bottom w:w="120"/><w:left w:w="140"/><w:right w:w="140"/></w:tcMar></w:tcPr>'
                        f'<w:p><w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:b/><w:color w:val="FFFFFF"/><w:sz w:val="20"/></w:rPr>'
                        f'<w:t>{eh}</w:t></w:r></w:p></w:tc>'
                    )
                doc_xml_parts.append('</w:tr>')
                # Data rows
                for r_idx, row in enumerate(rows):
                    fill = 'F9FAFC' if r_idx % 2 == 1 else 'FFFFFF'
                    doc_xml_parts.append('<w:tr>')
                    for cell in row:
                        ec = escape(cell)
                        doc_xml_parts.append(
                            f'<w:tc><w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="{fill}"/><w:tcMar><w:top w:w="100"/><w:bottom w:w="100"/><w:left w:w="140"/><w:right w:w="140"/></w:tcMar></w:tcPr>'
                            f'<w:p><w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="20"/><w:color w:val="222222"/></w:rPr>'
                            f'<w:t>{ec}</w:t></w:r></w:p></w:tc>'
                        )
                    doc_xml_parts.append('</w:tr>')
                doc_xml_parts.append('</w:tbl>')
                doc_xml_parts.append('<w:p><w:pPr><w:spacing w:after="160"/></w:pPr></w:p>')
            elif itype == 'page_break':
                doc_xml_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

        doc_xml_parts.append('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>')
        doc_xml_parts.append('</w:body></w:document>')

        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
            '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
            '  <Default Extension="xml" ContentType="application/xml"/>\n'
            '  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>\n'
            '</Types>'
        )

        rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>\n'
            '</Relationships>'
        )

        with zipfile.ZipFile(output_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr('[Content_Types].xml', content_types)
            zf.writestr('_rels/.rels', rels)
            zf.writestr('word/document.xml', "".join(doc_xml_parts))

print("DocxBuilder class defined successfully.")
