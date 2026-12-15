"""Dựng evidence cho select_v2 từ val và FinGram dev, không chấm gold test.

Ngưỡng grammar dùng nguyên logic --threshold của gec_eval (điểm theo chỉnh sửa).
RQ6 dùng review_edits ở chế độ OCR; thiếu độ tin cậy OCR thì không tự áp dụng.
Nhận words trong gold/dự đoán/score hoặc data/v2/val_ocr_features.jsonl;
không suy độ tin cậy OCR từ target. Thành công là khớp chỉnh sửa vàng trên nguồn.
--ocr_features chọn file đặc trưng; --prompt bổ sung dấu hiệu lộ prompt.
Chỉ thiếu file đầu vào dự kiến mới được cảnh báo và bỏ qua phần tương ứng.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
import unicodedata
from pathlib import Path

import analyze_v2 as av
import evaluate_v2 as ev
import gec_eval as ge
import review
import train_common as tc
from postprocess import PostprocessConfig, clean_output
from v2paths import assert_v2_path


DEFAULT_GRAM_THRESHOLDS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0)
DEFAULT_TAUS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0)
BASELINES = (("ZS-COEDIT-LARGE", "en"), ("ZS-BMD1905", "vi"),
             ("ZS-QWEN3.5-2B-GRAMMAR", "vi"), ("ZS-QWEN3.5-2B-GRAMMAR", "en"))
PREDICTION = re.compile(r"(.+)-(val|fingram-dev)_(vi|en)_(light|heavy|gram)\.jsonl$")
SCORES = re.compile(r"(.+)-(val|fingram-dev)_(vi|en)(?:_(light|heavy|gram))?\.scores\.jsonl$")


class MissingInputError(FileNotFoundError):
    """Chỉ dành cho file đầu vào dự kiến chưa có."""


def require_safe(path: Path) -> Path:
    if ev.is_test_gold(path):
        raise ValueError(f"Từ chối đọc gold test: {path}")
    return path


def read_text(path: Path) -> str:
    require_safe(path)
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise MissingInputError(f"Thiếu đầu vào: {path}") from exc


def read_rows(path: Path) -> dict[str, dict]:
    rows = {}
    require_safe(path)
    try:
        loaded = ge.read_jsonl(path)
    except FileNotFoundError as exc:
        raise MissingInputError(f"Thiếu đầu vào: {path}") from exc
    for row in loaded:
        rid = str(row["id"])
        if rid in rows:
            raise ValueError(f"{path}: trùng id {rid}")
        rows[rid] = row
    if not rows:
        raise ValueError(f"{path}: dữ liệu rỗng")
    return rows


def collected_files(directory: Path) -> list[Path]:
    def onerror(error):
        if not isinstance(error, FileNotFoundError):
            raise error

    paths = []
    for name in ("val", "fingram_dev", "artifacts"):
        root = directory / name
        if root.is_symlink():
            continue
        for base, dirs, files in os.walk(root, followlinks=False, onerror=onerror):
            dirs[:] = sorted(d for d in dirs if d.lower() not in
                             {"test", "sealed", "packages", "by_lang"}
                             and not Path(base, d).is_symlink())
            paths.extend(Path(base, f) for f in sorted(files)
                         if f.endswith(".jsonl") and not Path(base, f).is_symlink())
    return paths


def identity(path: Path, pattern: re.Pattern) -> tuple | None:
    match = pattern.fullmatch(path.name)
    if not match:
        return None
    name, split, lang, noise = match.groups()
    system, seed = av.system_identity(name, split)
    return system, seed, split, lang, noise


def unique_file(paths: list[Path], label: str) -> Path:
    if not paths:
        raise MissingInputError(f"Thiếu {label}")
    hashes = set()
    for path in paths:
        require_safe(path)
        try:
            hashes.add(ev.provenance.file_hash(path))
        except FileNotFoundError as exc:
            raise MissingInputError(f"Thiếu đầu vào: {path}") from exc
    if len(hashes) != 1:
        raise ValueError(f"Có nhiều bản khác nhau của {label}: {paths}")
    return sorted(paths)[0]


def find_prediction(paths: list[Path], system: str, seed: int, split: str,
                    lang: str, noise: str) -> Path:
    return unique_file([p for p in paths if identity(p, PREDICTION) ==
                        (system, seed, split, lang, noise)],
                       f"dự đoán {system}/s{seed}/{split}/{lang}/{noise}")


def find_scores(paths: list[Path], system: str, seed: int, split: str,
                lang: str, noise: str) -> Path:
    matched = [p for p in paths if identity(p, SCORES) ==
               (system, seed, split, lang, noise)]
    if not matched:
        matched = [p for p in paths if identity(p, SCORES) ==
                   (system, seed, split, lang, None)]
    return unique_file(matched, f"điểm token {system}/s{seed}/{split}/{lang}/{noise}")


def gold_path(split: str, lang: str) -> Path:
    if split not in ("val", "fingram_dev") or ev.GOLD_SPLITS[split].is_test:
        raise ValueError(f"Không đọc gold ngoài val/FinGram dev: {split}")
    return require_safe(ev.GOLD_SPLITS[split].gold_path(lang))


def aligned_rows(gold: dict[str, dict], path: Path) -> dict[str, dict]:
    predictions = read_rows(path)
    if predictions.keys() != gold.keys():
        raise ValueError(f"{path}: id dự đoán không khớp gold")
    for rid, row in predictions.items():
        ge.prediction_text(row)
        if "source" in row and ge.squash(row["source"]) != ge.squash(gold[rid]["source"]):
            raise ValueError(f"{path}: source của {rid} lệch gold")
    return predictions


def correction(items: list[ge.Item], lang: str, annotator=None) -> dict:
    if lang == "en":
        return ge.errant_score(items, annotator or ge.load_errant())["correction"]
    score = ge.m2_score(items)
    return {"tp": score["correct"], "fp": score["proposed"] - score["correct"],
            "fn": score["gold"] - score["correct"], "f0.5": score["f0.5"]}


def baseline_files() -> list[Path]:
    directory = ev.ROOT / "results/v2/grammar_baselines/dev/predictions"
    try:
        with os.scandir(directory) as entries:
            return sorted(Path(entry.path) for entry in entries
                          if entry.name.endswith(".jsonl") and not entry.is_symlink())
    except FileNotFoundError:
        return []


def baseline_evidence(collected: list[Path] | None = None) -> list[dict]:
    paths = sorted(set(collected or ()) | set(baseline_files()))
    discovered = {(key[0], key[3]) for path in paths if (key := identity(path, PREDICTION))
                  and key[0].startswith("ZS-") and key[1:3] == (1, "fingram-dev")
                  and key[4] == "gram"}
    if not discovered:
        raise MissingInputError("Thiếu dự đoán baseline zero-shot FinGram dev")
    result, annotator = [], None
    for system, lang in sorted(set(BASELINES) | discovered):
        try:
            pred = find_prediction(paths, system, 1, "fingram-dev", lang, "gram")
            gold = gold_path("fingram_dev", lang)
            aligned_rows(read_rows(gold), pred)
        except MissingInputError as exc:
            warn(f"baseline_dev: bỏ qua {system}/{lang} ({exc})")
            continue
        items = ge.load_items(gold, pred, lang)
        if lang == "en" and annotator is None:
            annotator = ge.load_errant()
        score = correction(items, lang, annotator)
        result.append({"split": "fingram_dev", "zero_shot": True,
                       "system": system, "lang": lang, "f05": score["f0.5"]})
    return result


def grammar_evidence(paths: list[Path], thresholds: tuple[float, ...]) -> list[dict]:
    result = []
    for lang in ("vi", "en"):
        pred = find_prediction(paths, "GR-S2S", 1, "fingram-dev", lang, "gram")
        scores = find_scores(paths, "GR-S2S", 1, "fingram-dev", lang, "gram")
        gold = gold_path("fingram_dev", lang)
        gold_rows = read_rows(gold)
        aligned_rows(gold_rows, pred)
        if read_rows(scores).keys() != gold_rows.keys():
            raise ValueError(f"{scores}: id điểm token không khớp FinGram dev")
        annotator = ge.load_errant() if lang == "en" else None
        for threshold in thresholds:
            items = ge.load_items(gold, pred, lang, threshold, scores)
            score, alarms = correction(items, lang, annotator), ge.false_alarm(items)
            result.append({"split": "fingram_dev", "system": "GR-S2S", "lang": lang,
                           "threshold": threshold, **{k: score[k] for k in ("tp", "fp", "fn")},
                           "false_alarms": alarms["alarms"],
                           "correct_sentences": alarms["correct_sentences"]})
    return result


def normalized_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    chunks = []
    for match in re.finditer(r"\s+|\S", text):
        char, start, end = match.group(), match.start(), match.end()
        if char.isspace():
            chunks.append((" ", start, end))
        elif chunks and not chunks[-1][0].isspace():
            previous, first, _ = chunks[-1]
            combined = unicodedata.normalize("NFC", previous + char)
            separate = unicodedata.normalize("NFC", previous) + unicodedata.normalize("NFC", char)
            if unicodedata.combining(char) or combined != separate:
                chunks[-1] = (previous + char, first, end)
            else:
                chunks.append((char, start, end))
        else:
            chunks.append((char, start, end))
    if chunks and chunks[0][0] == " ":
        chunks.pop(0)
    if chunks and chunks[-1][0] == " ":
        chunks.pop()
    pieces, spans = [], []
    for chunk, start, end in chunks:
        normalized = unicodedata.normalize("NFC", chunk)
        pieces.append(normalized)
        spans.extend([(start, end)] * len(normalized))
    return "".join(pieces), spans


def aligned_edit_scores(source: str, prediction: str, score: dict) -> list[float | None]:
    raw = score.get("text", "")
    ends, logprobs = score.get("char_end", []), score.get("logprobs", [])
    if len(ends) != len(logprobs):
        raise ValueError("Điểm token không khớp vị trí ký tự")
    tokens, buffered, previous = [], [], 0
    for end, value in zip(ends, logprobs):
        if isinstance(end, bool) or not isinstance(end, int) or not previous <= end <= len(raw):
            raise ValueError("Vị trí ký tự của điểm token không hợp lệ")
        value = float(value)
        if not math.isfinite(value) or value > 0:
            raise ValueError("Log-xác suất token không hợp lệ")
        buffered.append(value)
        if end > previous:
            tokens.append((previous, end, buffered))
            buffered = []
        previous = end
    text, spans = normalized_spans(raw)
    target, target_spans = normalized_spans(prediction)
    starts = [m.start() for m in re.finditer(f"(?={re.escape(target)})", text)] if target else []
    result, delta = [], 0
    for edit in review.split_edits(source, prediction):
        left = edit.src_start + delta
        right = left + len(edit.new_text)
        indices = [i for i, (a, b) in enumerate(target_spans) if left < b and a < right]
        probabilities = []
        for start in starts if indices else ():
            a, b = spans[start + indices[0]][0], spans[start + indices[-1]][1]
            values = [value for first, last, group in tokens if a < last and first < b
                      for value in group]
            if values:
                probabilities.append(math.exp(sum(values) / len(values)))
        # Lấy điểm thấp nhất nếu không phân biệt được các bản lặp.
        result.append(min(probabilities) if probabilities else None)
        delta += len(edit.new_text) - (edit.src_end - edit.src_start)
    return result


def edit_scores(source: str, prediction: str, score: dict) -> list[float | None]:
    if not tc.PLACEHOLDER_TOKEN_RE.search(score.get("text", "")):
        return aligned_edit_scores(source, prediction, score)
    mapping = tc.number_placeholders(source)
    masked_source = tc.apply_placeholders(source, mapping)
    masked_pred = tc.apply_placeholders(prediction, mapping)
    probabilities = aligned_edit_scores(masked_source, masked_pred, score)
    masked_edits = review.split_edits(masked_source, masked_pred)
    by_span = {(e.src_start, e.src_end, e.new_text): p
               for e, p in zip(masked_edits, probabilities)}
    return [by_span.get((len(tc.apply_placeholders(source[:e.src_start], mapping)),
                         len(tc.apply_placeholders(source[:e.src_end], mapping)),
                         tc.apply_placeholders(e.new_text, mapping)))
            for e in review.split_edits(source, prediction)]


def ocr_words(source: str, *rows: dict):
    for row in rows:
        if row.get("ocr_match") is False:
            return None
        if row.get("words") is not None:
            words = []
            for word in row["words"]:
                text = word["text"] if word.get("text") is not None else word.get("w")
                words.append({**word, "text": unicodedata.normalize("NFC", text)
                              if text is not None else None})
            # Vài dòng có từ OCR rỗng nên không khớp từng token; coi như thiếu độ tin cậy.
            if [w["text"] for w in words] != source.split():
                return None
            return words
    return None


def rq6_evidence(paths: list[Path], selections: Path, taus: tuple[float, ...],
                 ocr_features: Path | None = None, prompt_texts: tuple[str, ...] = ()) -> list[dict]:
    taus = review_taus(taus)
    selected = json.loads(read_text(selections))
    if not isinstance(selected, dict) or not isinstance(selected.get("application"), dict):
        raise ValueError("File selections thiếu application hợp lệ")
    application = selected.get("application", {})
    if application.get("status", "computed") != "computed":
        raise ValueError("Chưa chọn được hệ thống/seed ứng dụng")
    system = av.system_identity(application["system"].removesuffix("+G").removesuffix("+g"))[0]
    seed = application["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed not in (1, 2, 3):
        raise ValueError("Seed ứng dụng phải là 1, 2 hoặc 3")
    systems = selected.get("systems")
    choices = systems.get(system) if isinstance(systems, dict) else None
    if not isinstance(choices, dict):
        raise ValueError(f"Thiếu cấu hình đã chọn hợp lệ cho {system}")
    configs = {}
    for lang in ("vi", "en"):
        choice = choices.get(lang, {})
        guard_keys = ("theta_sim", "theta_len", "k_abs", "k_rel")
        if (not isinstance(choice, dict) or choice.get("status") != "computed"
                or not isinstance(choice.get("postprocess_config"), dict)
                or not isinstance(choice.get("guard_config"), dict)
                or not set(guard_keys) <= choice["guard_config"].keys()):
            raise ValueError(f"Thiếu cấu hình đã chọn hợp lệ cho {system}/{lang}")
        post_config = dict(choice["postprocess_config"])
        if "leak_markers" in post_config:
            post_config["leak_markers"] = tuple(post_config["leak_markers"])
        configs[lang] = (PostprocessConfig(**post_config), dataclasses.replace(
            review.DEFAULT_CONFIG, **{key: choice["guard_config"][key] for key in guard_keys}))
    feature_path = ocr_features if ocr_features is not None else ev.ROOT / "data/v2/val_ocr_features.jsonl"
    try:
        features = read_rows(feature_path)
    except MissingInputError:
        features = None
    documents = {tau: {} for tau in taus}
    missing_ocr, usable_ocr = 0, 0
    for lang in ("vi", "en"):
        gold = read_rows(gold_path("val", lang))
        post, config = configs[lang]
        for noise in ("light", "heavy"):
            cell = {rid: row for rid, row in gold.items() if row.get("noise") == noise}
            if not cell:
                raise ValueError(f"Val {lang}/{noise} rỗng")
            pred = find_prediction(paths, system, seed, "val", lang, noise)
            predictions = aligned_rows(cell, pred)
            score_path = find_scores(paths, system, seed, "val", lang, noise)
            scores = read_rows(score_path)
            if cell.keys() - scores.keys():
                raise ValueError(f"{score_path}: thiếu id điểm token của val {lang}/{noise}")
            for rid, row in cell.items():
                source = unicodedata.normalize("NFC", row["source"]).strip()
                target = unicodedata.normalize("NFC", row["target"]).strip()
                prediction = clean_output(source, ge.prediction_text(predictions[rid]), lang,
                                          prompt_texts=prompt_texts, config=post).text
                probabilities = edit_scores(source, prediction, scores[rid])
                inline = (row, predictions[rid], scores[rid])
                if features is None and not any(r.get("words") is not None for r in inline):
                    raise MissingInputError(f"Thiếu đặc trưng OCR cho {rid}: {feature_path}")
                words = ocr_words(source, (features or {}).get(rid, {}), *inline)
                usable = words is not None and any(
                    w.get("conf") is not None and math.isfinite(float(w["conf"]))
                    and 0 <= float(w["conf"]) <= 100 for w in words)
                missing_ocr += not usable
                usable_ocr += usable
                gold_edits = {(e.src_start, e.src_end, e.new_text)
                              for e in review.split_edits(source, target)}
                for tau in taus:
                    edits = review.review_edits(source, prediction, lang=lang, words=words,
                                               edit_scores=probabilities,
                                               config=dataclasses.replace(config, model_accept=tau))
                    for edit in edits:
                        if edit["decision"] == "auto_apply":
                            counts = documents[tau].setdefault(
                                row["doc_id"], {"successes": 0, "trials": 0})
                            counts["trials"] += 1
                            key = edit["span"]["start"], edit["span"]["end"], edit["replacement"]
                            counts["successes"] += key in gold_edits
    if not usable_ocr:
        raise ValueError("RQ6: không có dòng val nào có độ tin cậy OCR dùng được")
    if missing_ocr:
        warn(f"RQ6: {missing_ocr} dòng thiếu độ tin cậy OCR; không tự áp dụng trên các dòng này")
    return [{"split": "val", "system": system, "seed": seed, "tau": tau,
             "documents": documents[tau]} for tau in taus]


def warn(message: str) -> None:
    print(f"Cảnh báo: {message}.", file=sys.stderr)


def grid(values) -> tuple[float, ...]:
    result = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError("Ngưỡng phải là số trong [0, 1]")
        number = float(value)
        if not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError("Ngưỡng phải là số hữu hạn trong [0, 1]")
        result.append(number)
    if not result:
        raise ValueError("Lưới ngưỡng không được rỗng")
    return tuple(sorted(set(result)))


def review_taus(values) -> tuple[float, ...]:
    taus = grid(values)
    if any(tau <= review.DEFAULT_CONFIG.model_reject for tau in taus):
        raise ValueError(f"Tau phải lớn hơn ngưỡng từ chối {review.DEFAULT_CONFIG.model_reject}")
    return taus


def build_evidence(collected: Path, selections: Path,
                   gram_thresholds=DEFAULT_GRAM_THRESHOLDS, taus=DEFAULT_TAUS,
                   ocr_features: Path | None = None, prompt_texts: tuple[str, ...] = ()) -> dict:
    thresholds, taus = grid(gram_thresholds), review_taus(taus)
    paths = collected_files(collected)
    result = {}
    for name, build in (
        ("baseline_dev", lambda: baseline_evidence(paths)),
        ("grammar", lambda: grammar_evidence(paths, thresholds)),
        ("rq6", lambda: rq6_evidence(paths, selections, taus, ocr_features, prompt_texts)),
    ):
        try:
            result[name] = build()
        except MissingInputError as exc:
            result[name] = []
            warn(f"{name}: không đủ dữ liệu để dựng evidence ({exc})")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collected", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ocr_features", type=Path,
                        default=ev.ROOT / "data/v2/val_ocr_features.jsonl",
                        help="Đặc trưng từ OCR của val khi đầu vào thiếu words nội tuyến.")
    parser.add_argument("--prompt", type=Path, nargs="*", default=[],
                        help="Các file prompt dùng để nhận diện lặp prompt.")
    parser.add_argument("--gram_thresholds", type=float, nargs="+", default=DEFAULT_GRAM_THRESHOLDS,
                        help="Lưới ngưỡng ngữ pháp, mỗi giá trị trong [0, 1].")
    parser.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS,
                        help="Lưới ngưỡng tự áp dụng, lớn hơn ngưỡng từ chối và không quá 1.")
    args = parser.parse_args(argv)
    try:
        assert_v2_path(args.out)
        require_safe(args.out)
        inputs = [args.selections, *collected_files(args.collected),
                  args.ocr_features, *args.prompt,
                  *(spec.gold_path(lang) for split, spec in ev.GOLD_SPLITS.items()
                    if split in ("val", "fingram_dev") for lang in ("vi", "en")),
                  *baseline_files()]
        if args.out.resolve() in {p.resolve() for p in inputs}:
            raise ValueError("File evidence không được ghi đè đầu vào")
        prompt_texts = tuple(read_text(path) for path in args.prompt)
        result = build_evidence(args.collected, args.selections, args.gram_thresholds, args.taus,
                                args.ocr_features, prompt_texts)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8", newline="\n")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, ev.EvaluationError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    print(f"Đã ghi evidence: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
