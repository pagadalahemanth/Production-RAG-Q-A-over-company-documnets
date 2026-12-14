"""Small file-system helper to load PDF, DOCX, MD, and TXT documents with structure preserved."""

from pathlib import Path
import re
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


def _format_heading_path(doc_title: str, stack: list[tuple[int, str]]) -> str:
    """Build a readable heading path such as 'Travel Policy > Meals'."""
    parts = [doc_title] + [title for _, title in stack if title.lower() != doc_title.lower()]
    return " > ".join(parts)


def load_markdown_or_text(filepath: Path, doc_title: str) -> list[dict]:
    """Split Markdown/TXT by headings (#, ##, ###) while keeping sections and tables intact."""
    lines = filepath.read_text(encoding="utf-8").splitlines()
    sections: list[dict] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush():
        text = "\n".join(buffer).strip()
        if text:
            sections.append({
                "heading_path": _format_heading_path(doc_title, heading_stack),
                "text": text,
            })
        buffer.clear()

    for line in lines:
        match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
        else:
            buffer.append(line)

    flush()
    return sections or [{"heading_path": doc_title, "text": filepath.read_text(encoding="utf-8").strip()}]


def load_docx(filepath: Path, doc_title: str) -> list[dict]:
    """Load DOCX keeping Heading styles and Word tables intact inside their sections."""
    doc = DocxDocument(str(filepath))
    sections: list[dict] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush():
        text = "\n".join(buffer).strip()
        if text:
            sections.append({
                "heading_path": _format_heading_path(doc_title, heading_stack),
                "text": text,
            })
        buffer.clear()

    # Iterate through paragraphs and tables in exact document order
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower()
            if style_name.startswith("heading"):
                flush()
                digits = re.findall(r"\d+", style_name)
                level = int(digits[0]) if digits else 1
                heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                heading_stack.append((level, text))
            else:
                buffer.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            rows = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                rows.append("| " + " | ".join(cells) + " |")
            if rows:
                buffer.append("\n".join(rows))

    flush()
    return sections


def load_pdf(filepath: Path, doc_title: str) -> list[dict]:
    """Load PDF text and group by section headings (e.g., '## ...' or '1. Section')."""
    reader = PdfReader(str(filepath))
    all_lines: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        all_lines.extend(page_text.splitlines())

    sections: list[dict] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush():
        text = "\n".join(buffer).strip()
        if text:
            sections.append({
                "heading_path": _format_heading_path(doc_title, heading_stack),
                "text": text,
            })
        buffer.clear()

    for raw_line in all_lines:
        line = raw_line.strip()
        if not line:
            continue
        # Detect common PDF section heading patterns
        if re.match(r"^(\d+\.\s+[A-Z][\w\s&/-]{2,60}|SECTION\s+\d+[:.\s].+|#{1,3}\s+.+)$", line):
            flush()
            clean_heading = re.sub(r"^#{1,3}\s+", "", line).strip()
            heading_stack = [(1, clean_heading)]
        else:
            buffer.append(line)

    flush()
    return sections or [{"heading_path": doc_title, "text": "\n".join(all_lines).strip()}]


def load_document(filepath: Path, doc_title: str) -> list[dict]:
    """Route a document to the right structure-aware loader based on file extension."""
    ext = filepath.suffix.lower()
    if ext in {".md", ".txt"}:
        return load_markdown_or_text(filepath, doc_title)
    if ext == ".docx":
        return load_docx(filepath, doc_title)
    if ext == ".pdf":
        return load_pdf(filepath, doc_title)
    raise ValueError(f"Unsupported file format: {filepath.name}")
