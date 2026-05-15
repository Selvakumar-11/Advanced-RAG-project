# app/core/loader.py
from pathlib import Path
from docx import Document
from pypdf import PdfReader
from concurrent.futures import ProcessPoolExecutor, as_completed


# ParsedDocument = {
#     "text":      str,
#     "filename":  str,
#     "file_type": str,   # "pdf" | "docx" | "txt"
#     "page":      int | None,
# }


def load_document(file_path: str) -> list[dict]:
    """
    Parse a single uploaded file and return a list of ParsedDocument dicts.

    - PDF  : one ParsedDocument per page (via pypdf)
    - DOCX : one ParsedDocument for the whole file (via python-docx)
    - TXT  : one ParsedDocument for the whole file

    Raises:
        FileNotFoundError — file does not exist
        ValueError        — unsupported extension or no extractable text
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    filename  = path.name
    file_type = _get_file_type(file_path)

    parsers = {
        "pdf":  _load_pdf,
        "docx": _load_docx,
        "txt":  _load_txt,
    }

    results = parsers[file_type](file_path, filename)

    if not results:
        raise ValueError(
            f"No text could be extracted from '{filename}'. "
            f"If this is a scanned PDF, OCR is required."
        )

    return results


def load_multiple_documents(file_paths: list[str]) -> list[dict]:
    """
    Parse a batch of uploaded files in parallel using ProcessPoolExecutor.
    Each file is processed on a separate CPU core simultaneously.

    Files that fail to parse are skipped with a warning —
    one bad file does not abort the whole batch.

    Args:
        file_paths: list of file paths (mixed types allowed)

    Returns:
        flat list[ParsedDocument] from all successfully parsed files
        Order matches the input file_paths order.

    Raises:
        ValueError — if every single file in the batch failed to parse
    """
    all_docs = []
    failed   = []

    # Single file — no need to spawn a process pool
    if len(file_paths) == 1:
        try:
            return load_document(file_paths[0])
        except (FileNotFoundError, ValueError) as e:
            raise ValueError(f"Failed to parse file: {e}")

    # Multiple files — parse in parallel
    # executor.map preserves input order even if some files finish faster
    with ProcessPoolExecutor() as executor:
        future_to_path = {
            executor.submit(load_document, fp): fp
            for fp in file_paths
        }

        # as_completed fires as each future finishes (any order)
        # we track which path each future belongs to for error messages
        results_map = {}
        for future in as_completed(future_to_path):
            file_path = future_to_path[future]
            try:
                results_map[file_path] = future.result()
            except (FileNotFoundError, ValueError) as e:
                print(f"[loader] WARNING — skipping '{file_path}': {e}")
                failed.append(file_path)

    # Rebuild in original input order so downstream is predictable
    for fp in file_paths:
        if fp in results_map:
            all_docs.extend(results_map[fp])

    if not all_docs:
        raise ValueError(
            f"No text could be extracted from any uploaded files. "
            f"Failed: {failed}"
        )

    return all_docs


def _load_pdf(file_path: str, filename: str) -> list[dict]:
    """
    Extract text page by page from a PDF using pypdf.
    Pages with no extractable text are skipped silently.
    """
    reader  = PdfReader(file_path)
    results = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        results.append({
            "text":      text,
            "filename":  filename,
            "file_type": "pdf",
            "page":      page_num,
        })

    return results


def _load_docx(file_path: str, filename: str) -> list[dict]:
    """
    Extract text from a DOCX file using python-docx.
    Joins all non-empty paragraphs into a single text block.
    """
    doc        = Document(file_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    text       = "\n".join(paragraphs)

    return [
        {
            "text":      text,
            "filename":  filename,
            "file_type": "docx",
            "page":      None,
        }
    ]


def _load_txt(file_path: str, filename: str) -> list[dict]:
    """
    Read plain text from a TXT file.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()

    return [
        {
            "text":      text,
            "filename":  filename,
            "file_type": "txt",
            "page":      None,
        }
    ]


def _get_file_type(file_path: str) -> str:
    """
    Extract and validate file extension.
    Returns lowercase extension: "pdf" | "docx" | "txt"
    Raises ValueError if not supported.
    """
    allowed = {"pdf", "docx", "txt"}
    ext     = Path(file_path).suffix.lstrip(".").lower()
    if ext not in allowed:
        raise ValueError(
            f"Unsupported file type '.{ext}'. Allowed: {allowed}"
        )
    return ext