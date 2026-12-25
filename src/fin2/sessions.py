# Upload-once document sessions: store the file, render pages on demand, cache parse results

from __future__ import annotations

import hashlib
import io
import os
import threading
from collections.abc import Callable
import time
from pathlib import Path

from PIL import Image, ImageOps

from .contracts import AuditResult, DocumentSession, PageInfo, PageParseResult
from .triage import classify_pdf_page, text_rotation

ROOT = Path(__file__).resolve().parents[2]
SESSION_DIR = Path(os.environ.get("FIN2_SESSION_DIR", ROOT / "demo/.sessions"))
MAX_BYTES = 100 * 1024 * 1024
MAX_PAGES = 500
RENDER_DPI = 200
THUMB_WIDTH = 220
TEXT_KINDS = ("digital", "broken_font")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


class SessionError(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


def is_pdf(data: bytes) -> bool:
    return b"%PDF-" in data[:1024]


def _move(source: Path, target: Path) -> None:
    for attempt in range(20):
        try:
            source.replace(target)
            return
        except PermissionError:  # Windows: a reader still has the file open
            if attempt == 19:
                raise
            time.sleep(0.05)


class DocumentStore:
    def __init__(self, root: Path = SESSION_DIR):
        self.root = root
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def lock(self, document_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(document_id, threading.Lock())

    def path(self, document_id: str) -> Path:
        if not document_id.startswith("doc_") or not document_id[4:].isalnum():
            raise SessionError("document_id không hợp lệ.", 404)
        folder = self.root / document_id
        if not (folder / "session.json").is_file():
            raise SessionError("Không tìm thấy phiên tài liệu. Tải tệp lên lại.", 404)
        return folder

    def create(self, data: bytes, name: str) -> DocumentSession:
        if not data:
            raise SessionError("Tệp tải lên rỗng.", 415)
        if len(data) > MAX_BYTES:
            raise SessionError(f"Tệp lớn hơn {MAX_BYTES // 2**20} MB.", 413)
        digest = hashlib.sha256(data).hexdigest()
        document_id = f"doc_{digest[:16]}"
        folder = self.root / document_id
        if (folder / "session.json").is_file():
            with self.lock(document_id):
                self._discard_edits(folder)
            self._turn_text_pages(document_id)
            session = self.session(document_id)
            return session.model_copy(update={"name": name or session.name})
        folder.mkdir(parents=True, exist_ok=True)
        pages: list[PageInfo] = []
        if is_pdf(data):
            import pymupdf

            try:
                doc = pymupdf.open(stream=data, filetype="pdf")
            except (RuntimeError, ValueError) as exc:
                raise SessionError("Không mở được PDF. Kiểm tra tệp còn nguyên vẹn.", 415) from exc
            with doc:
                if doc.needs_pass:
                    raise SessionError("PDF được bảo vệ bằng mật khẩu.")
                if not 1 <= doc.page_count <= MAX_PAGES:
                    raise SessionError(f"Tối đa {MAX_PAGES} trang mỗi PDF.", 413)
                for page in doc:
                    kind, section = classify_pdf_page(page)
                    rotation = text_rotation(page) if kind in TEXT_KINDS else None
                    page.set_rotation((page.rotation + (rotation or 0)) % 360)
                    scale = RENDER_DPI / 72
                    pages.append(self._page_info(document_id, page.number + 1, kind, section,
                                                 int(page.rect.width * scale), int(page.rect.height * scale),
                                                 rotation or 0, kind in TEXT_KINDS))
            kind, suffix = "pdf", ".pdf"
        else:
            try:
                with Image.open(io.BytesIO(data)) as image:
                    count = getattr(image, "n_frames", 1)
                    if count > MAX_PAGES:
                        raise SessionError(f"Tối đa {MAX_PAGES} trang mỗi tài liệu.", 413)
                    for index in range(count):
                        image.seek(index)
                        pages.append(self._page_info(document_id, index + 1, "image", "other",
                                                     image.width, image.height))
            except SessionError:
                raise
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                raise SessionError("Tệp không phải PDF hoặc ảnh đọc được.", 415) from exc
            kind, suffix = "image", Path(name).suffix.lower() if Path(name).suffix.lower() in IMAGE_SUFFIXES else ".img"
        (folder / f"source{suffix}").write_bytes(data)
        session = DocumentSession(document_id=document_id, name=name or "Tài liệu", kind=kind,
                                  page_count=len(pages), size_bytes=len(data), sha256=digest, pages=pages)
        self._write_session(folder, session)
        return session

    @staticmethod
    def _write_session(folder: Path, session: DocumentSession) -> None:
        # Page images are requested while a page is turned, so readers must never see half a file
        partial = folder / "session.json.tmp"
        partial.write_text(session.model_dump_json(indent=1), encoding="utf-8")
        _move(partial, folder / "session.json")

    @staticmethod
    def _page_info(document_id: str, page: int, kind: str, section: str, width: int, height: int,
                   rotation: int = 0, rotation_known: bool = False) -> PageInfo:
        base = f"/api/document/{document_id}/page/{page}"
        # The turn is part of the address, so a browser never shows a cached image of the old one
        turn = f"?rotation={rotation}" if rotation else ""
        return PageInfo(page=page, kind=kind, detected_section=section, thumbnail_url=f"{base}/thumb{turn}",
                        image_url=f"{base}/image{turn}", width=width, height=height, rotation=rotation,
                        rotation_known=rotation_known)

    def set_rotation(self, document_id: str, page: int, rotation: int) -> DocumentSession:
        # Turn a page; results read at the old turn are set aside and come back if the page is turned back
        if rotation not in (0, 90, 180, 270):
            raise SessionError("Góc xoay phải là 0, 90, 180 hoặc 270 độ.")
        info = self.page_info(document_id, page)
        folder = self.path(document_id)
        with self.lock(document_id):
            session = self.session(document_id)
            info = session.pages[page - 1]
            if rotation != info.rotation:
                swap = (rotation - info.rotation) % 180 != 0
                width, height = (info.height, info.width) if swap else (info.width, info.height)
                self._swap_parses(folder / "parse", page, info.rotation, rotation)
                (folder / "audit.json").unlink(missing_ok=True)
            else:
                width, height = info.width, info.height
            session.pages[page - 1] = self._page_info(document_id, page, info.kind, info.detected_section,
                                                      width, height, rotation, True)
            self._write_session(folder, session)
        return session

    @staticmethod
    def _swap_parses(folder: Path, page: int, old: int, new: int) -> None:
        aside, back = folder / f"r{old}", folder / f"r{new}"
        for path in list(folder.glob(f"{page}.*")):
            aside.mkdir(exist_ok=True)
            _move(path, aside / path.name)
        for path in list(back.glob(f"{page}.*")):
            _move(path, folder / path.name)

    def _turn_text_pages(self, document_id: str) -> None:
        # Sessions stored before page turning existed
        pending = [p for p in self.session(document_id).pages if p.kind in TEXT_KINDS and not p.rotation_known]
        if not pending:
            return
        import pymupdf

        with pymupdf.open(self.source(document_id)) as doc:
            turns = {p.page: text_rotation(doc[p.page - 1]) or 0 for p in pending}
        for page, rotation in turns.items():
            self.set_rotation(document_id, page, rotation)

    def session(self, document_id: str) -> DocumentSession:
        return DocumentSession.model_validate_json((self.path(document_id) / "session.json").read_text(encoding="utf-8"))

    def source(self, document_id: str) -> Path:
        return next(self.path(document_id).glob("source.*"))

    def page_info(self, document_id: str, page: int) -> PageInfo:
        session = self.session(document_id)
        if not 1 <= page <= session.page_count:
            raise SessionError("Trang không có trong tài liệu.", 404)
        return session.pages[page - 1]

    def render(self, document_id: str, page: int) -> Image.Image:
        info = self.page_info(document_id, page)
        return self._render(document_id, page, info.rotation)

    @staticmethod
    def _image_name(page: int, rotation: int, thumb: bool = False) -> str:
        # One file per turn: an image still being drawn at the old turn cannot replace the new one
        return f"{page}{f'.r{rotation}' if rotation else ''}{'.thumb' if thumb else ''}.png"

    def _render(self, document_id: str, page: int, rotation: int) -> Image.Image:
        cache = self.path(document_id) / "pages" / self._image_name(page, rotation)
        if cache.is_file():
            return Image.open(cache).convert("RGB")
        source = self.source(document_id)
        if source.suffix == ".pdf":
            import pymupdf

            doc, pdf_page = self.pdf_page(document_id, page, rotation)
            with doc:
                scale = RENDER_DPI / 72
                pix = pdf_page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        else:
            with Image.open(source) as raw:
                raw.seek(page - 1)
                image = ImageOps.exif_transpose(raw).convert("RGB").rotate(-rotation, expand=True)
        cache.parent.mkdir(exist_ok=True)
        image.save(cache)
        return image

    def png(self, document_id: str, page: int, thumb: bool = False) -> bytes:
        folder = self.path(document_id) / "pages"
        rotation = self.page_info(document_id, page).rotation
        path = folder / self._image_name(page, rotation, thumb)
        if not path.is_file():
            image = self._render(document_id, page, rotation)
            if thumb:
                image.thumbnail((THUMB_WIDTH, THUMB_WIDTH * 2))
                image.save(path)
        return path.read_bytes()

    def pdf_page(self, document_id: str, page: int, rotation: int | None = None):
        import pymupdf

        source = self.source(document_id)
        doc = pymupdf.open(source)
        pdf_page = doc[page - 1]
        if rotation is None:
            rotation = self.page_info(document_id, page).rotation
        pdf_page.set_rotation((pdf_page.rotation + rotation) % 360)
        return doc, pdf_page

    def cached_parse(self, document_id: str, page: int, engine: str) -> PageParseResult | None:
        path = self.path(document_id) / "parse" / f"{page}.{engine}.json"
        if not path.is_file():
            return None
        with self.lock(document_id):
            self._activate(path)
            return PageParseResult.model_validate_json(path.read_text(encoding="utf-8"))

    def save_parse(self, result: PageParseResult, engine: str) -> None:
        folder = self.path(result.document_id) / "parse"
        folder.mkdir(exist_ok=True)
        path = folder / f"{result.page}.{engine}.json"
        with self.lock(result.document_id):
            path.write_text(result.model_dump_json(), encoding="utf-8")
            self._activate(path)

    # Raw OCR output is kept apart: it is never edited by hand and never becomes the active parse
    def cached_ocr(self, document_id: str, page: int, engine: str) -> PageParseResult | None:
        path = self.path(document_id) / "parse" / f"{page}.{engine}.ocr"
        return PageParseResult.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None

    def save_ocr(self, result: PageParseResult, engine: str) -> None:
        folder = self.path(result.document_id) / "parse"
        folder.mkdir(exist_ok=True)
        (folder / f"{result.page}.{engine}.ocr").write_text(result.model_dump_json(), encoding="utf-8")

    @staticmethod
    def _activate(path: Path) -> None:
        # The parse last opened or saved for a page is the one the audit, edits and exports use
        marker = path.parent / f"{path.name.split('.', 1)[0]}.active"
        if not marker.is_file() or marker.read_text(encoding="utf-8") != path.name:
            marker.write_text(path.name, encoding="utf-8")
            (path.parent.parent / "audit.json").unlink(missing_ok=True)

    def edit_cells(self, document_id: str, apply: Callable[[PageParseResult], bool]) -> None:
        # Hand edits are dropped when the same file is uploaded again, so each upload starts from OCR
        with self.lock(document_id):
            for path in self._latest(document_id).values():
                parse = PageParseResult.model_validate_json(path.read_text(encoding="utf-8"))
                if apply(parse):
                    path.write_text(parse.model_dump_json(), encoding="utf-8")
                    path.with_suffix(".edited").touch()

    @staticmethod
    def _discard_edits(folder: Path) -> None:
        for marker in (folder / "parse").rglob("*.edited"):
            marker.with_suffix(".json").unlink(missing_ok=True)
            marker.unlink()
        (folder / "audit.json").unlink(missing_ok=True)

    def _latest(self, document_id: str) -> dict[int, Path]:
        folder = self.path(document_id) / "parse"
        latest: dict[int, Path] = {}
        for path in folder.glob("*.json"):
            page = int(path.name.split(".", 1)[0])
            if page not in latest or path.stat().st_mtime_ns > latest[page].stat().st_mtime_ns:
                latest[page] = path
        for marker in folder.glob("*.active"):
            chosen = folder / marker.read_text(encoding="utf-8")
            if chosen.is_file():
                latest[int(marker.stem)] = chosen
        return latest

    def all_parses(self, document_id: str) -> list[PageParseResult]:
        latest = self._latest(document_id)
        return [PageParseResult.model_validate_json(latest[p].read_text(encoding="utf-8")) for p in sorted(latest)]

    def save_audit(self, result: AuditResult) -> None:
        (self.path(result.document_id) / "audit.json").write_text(result.model_dump_json(), encoding="utf-8")

    def cached_audit(self, document_id: str) -> AuditResult | None:
        path = self.path(document_id) / "audit.json"
        return AuditResult.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None

    def touch(self, document_id: str) -> None:
        os.utime(self.path(document_id) / "session.json", (time.time(), time.time()))

    def prune(self, keep: int = 30) -> None:
        if not self.root.is_dir():
            return
        folders = sorted((p for p in self.root.iterdir() if (p / "session.json").is_file()),
                         key=lambda p: (p / "session.json").stat().st_mtime, reverse=True)
        for folder in folders[keep:]:
            for item in sorted(folder.rglob("*"), reverse=True):
                item.unlink() if item.is_file() else item.rmdir()
            folder.rmdir()
