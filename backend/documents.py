"""Extract page-anchored text and keep the original file for source previews."""

import io
import logging
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pymupdf as pdf
from docx import Document
from docx.table import Table

TESS = shutil.which("tesseract") or next(
    (
        str(p)
        for p in [
            Path(os.getenv("ProgramFiles", "C:/Program Files"))
            / "Tesseract-OCR/tesseract.exe",
            Path.home() / "AppData/Local/Programs/Tesseract-OCR/tesseract.exe",
        ]
        if p.exists()
    ),
    None,
)
EXTS = {".pdf", ".txt", ".docx", ".md", ".png", ".jpg", ".jpeg"}
MAX_BYTES = 15 * 1024 * 1024
MAX_PAGES = 120


def tidy(s):
    return " ".join(s.replace("\x00", " ").split())


def image(page, width=1300):
    factor = min(width / max(1, page.rect.width), 2000 / max(1, page.rect.height), 3.0)
    return page.get_pixmap(matrix=pdf.Matrix(factor, factor), alpha=False).tobytes(
        "png"
    )


def ocr(page):
    if not TESS:
        return ""
    best = ""
    for width, layout in ((1700, "3"), (2000, "11")):
        try:
            data = subprocess.run(
                [
                    TESS,
                    "stdin",
                    "stdout",
                    "-l",
                    os.getenv("OCR_LANGUAGE", "eng"),
                    "--psm",
                    layout,
                ],
                input=image(page, width),
                capture_output=True,
                timeout=30,
                check=True,
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            )
            candidate = data.stdout.decode("utf-8", errors="replace")
            if len(tidy(candidate)) > len(tidy(best)):
                best = candidate
            if sum(c.isalnum() for c in best) >= 20:
                break
        except (subprocess.SubprocessError, OSError):
            continue
    return best


def table_lines(grid):
    """Repeat explicit column names beside cell values for retrieval across chunks."""
    grid = [[tidy(c or "") for c in row] for row in grid]
    if not grid:
        return []
    lines = [" | ".join(grid[0])]
    for row in grid[1:]:
        lines.append(" | ".join(row))
        if len(row) == len(grid[0]) and len(row) >= 2:
            pairs = [
                f"{col} = {value}" for col, value in zip(grid[0], row) if col and value
            ]
            if len(pairs) >= 2:
                lines.append(" | ".join(pairs))
    return lines


def page_text(page):
    """Read two independent columns vertically if a clean gutter separates blocks."""
    blocks = [
        b for b in page.get_text("blocks", sort=True) if b[6] == 0 and b[4].strip()
    ]
    mid = page.rect.width / 2
    left = [b for b in blocks if b[2] < mid]
    right = [b for b in blocks if b[0] > mid]
    if len(left) >= 3 and len(right) >= 3 and len(left) + len(right) == len(blocks):
        return "\n\n".join(b[4].strip() for b in left + right)
    return page.get_text(sort=True)


def extract(name, raw):
    ext = Path(name).suffix.lower()
    if ext not in EXTS:
        raise ValueError("Choose a PDF, DOCX, TXT, Markdown, PNG or JPEG file.")
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Choose a non-empty file up to 15 MB.")
    rows = []
    if ext in (".txt", ".md"):
        text = raw.decode("utf-8-sig", errors="replace")
        if "\x00" in text:
            raise ValueError("Save the text as UTF-8 and try again.")
        parts = text.split("\f")
        for section in parts:
            rows.append((section, "Section", "text"))
    elif ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if (
                sum(i.file_size for i in z.infolist()) > 60_000_000
                or len(z.infolist()) > 1800
            ):
                raise ValueError("The expanded DOCX is too large.")
        doc = Document(io.BytesIO(raw))
        lines = []
        for el in doc.iter_inner_content():
            if isinstance(el, Table):
                lines.extend(
                    table_lines([[c.text for c in row.cells] for row in el.rows])
                )
            else:
                if lines and el.style and el.style.name.startswith("Heading"):
                    rows.append(("\n".join(lines), "Section", "text"))
                    lines = []
                lines.append(el.text)
        rows.append(("\n".join(lines), "Section", "text"))
    else:
        with pdf.open(stream=raw, filetype=ext[1:]) as book:
            if book.needs_pass:
                raise ValueError("Use a PDF without a password.")
            if len(book) > MAX_PAGES:
                raise ValueError("Split the file into parts of up to 120 pages.")
            if not book.is_pdf and book[0].rect.get_area() > 60_000_000:
                raise ValueError(
                    "This image is too large. Please use a smaller version."
                )
            for page in book:
                text = page_text(page) if ext == ".pdf" else ""
                method = "text"
                if not tidy(text):
                    text = ocr(page)
                    method = "OCR" if tidy(text) else "empty"
                elif ext == ".pdf" and ("|" not in text and len(text) < 35000):
                    # Add a second, row-oriented representation of ruled tables.
                    try:
                        tables = page.find_tables(strategy="lines_strict").tables
                        for table in tables:
                            grid = table.extract()
                            if len(grid) > 1:
                                text += "\n\n" + "\n".join(table_lines(grid))
                                method = "text + table"
                    except Exception:
                        logging.getLogger(__name__).debug(
                            "Table extraction unavailable on page %s", page.number + 1
                        )
                rows.append((text, "Page" if ext == ".pdf" else "Image", method))
    if not rows or not any(tidy(row[0]) for row in rows):
        raise ValueError(
            "No text detected. For scanned files, install Tesseract OCR with English data and restart Sift."
        )
    if len(rows) > 500 or sum(len(row[0]) for row in rows) > 600000:
        raise ValueError(
            "Split this document into smaller sections (up to 600,000 characters)."
        )
    return [
        {
            "page": i,
            "text": "\n".join(tidy(line) for line in t.splitlines()),
            "label": label,
            "method": method,
        }
        for i, (t, label, method) in enumerate(rows, 1)
    ]


def page_png(raw, ext, number, highlight=""):
    with pdf.open(stream=raw, filetype=ext.lstrip(".")) as book:
        p = book[number - 1]
        if highlight and book.is_pdf:
            hits = p.search_for(highlight, quads=True)
            if hits:
                p.add_highlight_annot(hits)
        return image(p, 1050)


def segments(text):
    parts = re.split(r"\n\s*\n|(?<=[.!?])\s+(?=[A-Z0-9])", text)
    result = []
    for part in parts:
        ws = tidy(part).split()
        for i in range(0, len(ws), 100):
            result.append(" ".join(ws[i : i + 100]))
    return result


def chunk_pages(pages, model):
    out = []
    for page in pages:
        pieces = segments(page["text"])
        if not pieces:
            continue
        if len(pieces) > 6000:
            raise ValueError("Too many paragraphs in a page.")
        # Compare adjacent sentence vectors only on longer pages.
        sims = (
            model.embed(pieces)
            if len(pieces) > 1 and len(page["text"].split()) > 115
            else None
        )
        current = []
        length = 0
        for i, s in enumerate(pieces):
            n = len(s.split())
            change = (
                i
                and length >= 64
                and sims is not None
                and float(sims[i] @ sims[i - 1]) < model.boundary
            )
            if current and (length + n > 155 or change):
                out.append({**page, "text": "\n".join(current)})
                tail = (
                    current[-1] if not change and len(current[-1].split()) <= 25 else ""
                )
                current = [tail] if tail else []
                length = len(tail.split())
            current.append(s)
            length += n
        if current:
            out.append({**page, "text": "\n".join(current)})
    if len(out) > 1500:
        raise ValueError("Too many passages. Please split this file.")
    return out
