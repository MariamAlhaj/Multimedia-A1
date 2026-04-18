import base64
import time
from io import BytesIO
from pathlib import Path
from functools import wraps
from typing import Callable, Any

from PIL import Image
from loguru import logger


def pil_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """Convert a PIL Image to a base64-encoded string."""
    buf = BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def base64_to_pil(b64: str) -> Image.Image:
    """Convert a base64-encoded string back to a PIL Image."""
    data = base64.b64decode(b64)
    return Image.open(BytesIO(data)).convert("RGB")


def resize_image_for_display(
    image: Image.Image, max_width: int = 800, max_height: int = 1200
) -> Image.Image:
    """Resize image to fit within display bounds while preserving aspect ratio."""
    w, h = image.size
    scale = min(max_width / w, max_height / h, 1.0)
    if scale < 1.0:
        new_size = (int(w * scale), int(h * scale))
        return image.resize(new_size, Image.LANCZOS)
    return image


def timeit(label: str = "") -> Callable:
    """Decorator to log execution time of a function."""
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs) -> Any:
            t0 = time.time()
            result = fn(*args, **kwargs)
            elapsed = time.time() - t0
            logger.debug(f"⏱  {label or fn.__name__}: {elapsed:.3f}s")
            return result
        return wrapper
    return decorator


def get_pdf_page_count(pdf_path: str | Path) -> int:
    """Return the number of pages in a PDF file."""
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        count = len(doc)
        doc.close()
        return count
    except Exception:
        return -1


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def check_dependencies() -> dict[str, bool]:
    """Check that all required dependencies are available."""
    deps = {
        "byaldi": False,
        "torch": False,
        "google.generativeai": False,
        "fitz (PyMuPDF)": False,
        "pdf2image": False,
        "faiss": False,
        "PIL": False,
    }

    try:
        import byaldi; deps["byaldi"] = True
    except ImportError:
        pass
    try:
        import torch; deps["torch"] = True
    except ImportError:
        pass
    try:
        import google.generativeai; deps["google.generativeai"] = True
    except ImportError:
        pass
    try:
        import fitz; deps["fitz (PyMuPDF)"] = True
    except ImportError:
        pass
    try:
        import pdf2image; deps["pdf2image"] = True
    except ImportError:
        pass
    try:
        import faiss; deps["faiss"] = True
    except ImportError:
        pass
    try:
        from PIL import Image; deps["PIL"] = True
    except ImportError:
        pass

    return deps


def print_dependency_status() -> None:
    """Print a status table of all dependencies."""
    deps = check_dependencies()
    print("\n📦 Dependency Status:")
    print("─" * 30)
    for name, ok in deps.items():
        status = "Yes" if ok else "None"
        print(f"  {status} {name}")
    missing = [n for n, ok in deps.items() if not ok]
    if missing:
        print(f"\nMissing: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
    else:
        print("\nAll dependencies satisfied!")
    print()