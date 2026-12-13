from __future__ import annotations

def _escape_pdf_text(value: str) -> str:
    return value.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

def build_simple_pdf(title: str, lines: list[str]) -> bytes:
    page_lines = [title, ''] + lines
    page_height = 792
    start_y = 752
    line_height = 16
    # ponytail: one page only; reject overflow until a complete multipage export is needed.
    if len(page_lines) > (start_y - 60) // line_height + 1:
        raise ValueError('One-page report supports at most 42 body lines; use a complete CSV export for longer reports.')
    text_commands = ['BT', '/F1 12 Tf']
    current_y = start_y
    for line in page_lines:
        if current_y < 60:
            break
        visible = line if len(line) <= 140 else line[:137] + '...'
        text_commands.append(f'1 0 0 1 72 {current_y} Tm ({_escape_pdf_text(visible)}) Tj')
        current_y -= line_height
    text_commands.append('ET')
    stream = '\n'.join(text_commands).encode('latin-1', errors='replace')
    objects = []
    objects.append(b'1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n')
    objects.append(b'2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n')
    objects.append(f'3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {page_height}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n'.encode('latin-1'))
    objects.append(b'4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n')
    objects.append(f'5 0 obj << /Length {len(stream)} >> stream\n'.encode('latin-1') + stream + b'\nendstream endobj\n')
    pdf = bytearray(b'%PDF-1.4\n')
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_offset = len(pdf)
    pdf.extend(f'xref\n0 {len(offsets)}\n'.encode('latin-1'))
    pdf.extend(b'0000000000 65535 f \n')
    for offset in offsets[1:]:
        pdf.extend(f'{offset:010d} 00000 n \n'.encode('latin-1'))
    pdf.extend(f'trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF'.encode('latin-1'))
    return bytes(pdf)
