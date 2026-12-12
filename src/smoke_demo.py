"""Exercise real inference and OCR via the demo API, outside the frozen benchmark."""

from __future__ import annotations

import argparse
import importlib.metadata
import time
from pathlib import Path

import httpx

import demo
from analyze_extended import write_json

ROOT = Path(__file__).resolve().parents[1]


def make_fixture(lang: str = "en") -> Path:
    from PIL import Image, ImageDraw, ImageFont

    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_path) if font_path.exists() else "DejaVuSans.ttf", 36)
    image = Image.new("RGB", (1100, 180), "white")
    draw = ImageDraw.Draw(image)
    lines = {
        "en": ("Revenue in 2024 was VND 100 billion.", "Profit after tax was VND 15 billion."),
        "vi": ("Doanh thu thuần năm 2024 đạt 100 tỷ đồng.", "Lợi nhuận sau thuế đạt 15 tỷ đồng."),
    }[lang]
    draw.text((30, 25), lines[0], fill="black", font=font)
    draw.text((30, 85), lines[1], fill="black", font=font)
    path = ROOT / f"demo/fixtures/report-{lang}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def make_pdf_fixture() -> Path:
    import pymupdf

    path = ROOT / "demo/fixtures/report-two-pages.pdf"
    with pymupdf.open() as document:
        first = document.new_page(width=600, height=800)
        first.insert_image(
            pymupdf.Rect(0, 0, 600, 100), filename=str(ROOT / "demo/fixtures/report-en.png")
        )
        second = document.new_page(width=600, height=800)
        second.insert_text((40, 70), "Cash flows in 2024", fontsize=20)
        second.insert_text((40, 110), "Operating cash flow was VND 80 billion.", fontsize=16)
        path.write_bytes(document.tobytes(no_new_id=True))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=Path("results/validation/live_models.json"))
    parser.add_argument("--fixtures_only", action="store_true")
    args = parser.parse_args()
    fixture = make_fixture()
    make_fixture("vi")
    make_pdf_fixture()
    if args.fixtures_only:
        return
    runs = []
    with httpx.Client(base_url=args.url, timeout=600) as client:
        health = client.get("/api/health").raise_for_status().json()
        for lang in ("vi", "en"):
            source = demo.EXAMPLES[lang][1][1].splitlines()[0]
            target = demo.EXAMPLES[lang][1][2].splitlines()[0]
            for model in demo.AVAILABLE_MODELS[lang]:
                if model == "baseline":
                    continue
                started = time.perf_counter()
                response = (
                    client.post(
                        "/api/correct",
                        json={
                            "lang": lang,
                            "text": source,
                            "target": target,
                            "models": [model],
                            "conservative": True,
                        },
                    )
                    .raise_for_status()
                    .json()
                )
                result = response["results"][0]
                passed = result["error"] is None and len(result["predictions"] or []) == 1
                runs.append(
                    {
                        "model": model,
                        "lang": lang,
                        "passed": passed,
                        "elapsed_sec": round(time.perf_counter() - started, 2),
                        "response": response,
                    }
                )
                print(model, lang, "PASS" if passed else result["error"], flush=True)
        with fixture.open("rb") as stream:
            ocr = client.post(
                "/api/ocr", files={"file": (fixture.name, stream, "image/png")}, data={"lang": "en"}
            )
        ocr_result = {"status": ocr.status_code, "body": ocr.json()}
    artifact = {
        "scope": "dev examples and synthetic fixture; not a benchmark rerun",
        "health": health,
        "runs": runs,
        "ocr": ocr_result,
        "environment": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "fastapi", "httpx", "pillow")
        },
    }
    write_json(args.out, artifact)
    if not all(run["passed"] for run in runs) or ocr.status_code != 200:
        raise SystemExit("Some live checks failed; see the validation artifact.")


if __name__ == "__main__":
    main()
