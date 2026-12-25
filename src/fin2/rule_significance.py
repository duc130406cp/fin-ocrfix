"""Kiểm định ghép cặp ByT5-base có bảo vệ so với hậu xử lý bằng luật trên hai tập kiểm tra."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import analyze_v2 as av  # noqa: E402
import stats_v2 as st  # noqa: E402

MAIN_DIR = ROOT / "results" / "v2" / "metrics" / "selected"
RULE_DIR = ROOT / "results" / "v3" / "rule_baseline" / "metrics"
OUT = ROOT / "results" / "v3" / "rule_significance.json"

SPECS = (
    ("R1", "cer", "vi", "heavy", "less"),
    ("R2", "cer", "en", "heavy", "less"),
    ("R3", "cer", "vi", "light", "less"),
    ("R4", "cer", "en", "light", "less"),
    ("R5", "der_fixed", "vi", "heavy", "less"),
)


def load(main_dir: Path, rule_dir: Path) -> av.Study:
    main, _, _, _ = av.read_inputs(main_dir)
    rule, _, _, _ = av.read_inputs(rule_dir)
    scores = [s for s in main if s.system == "S2S-B"] + [s for s in rule if s.system == "RULE"]
    return av.Study(scores)


def run(study: av.Study) -> list[dict]:
    tests = []
    for tid, metric, lang, noise, alternative in SPECS:
        cells = [(lang, noise)]
        diff = study.pair("S2S-B", "guard", "RULE", "guard", metric, cells, control_seed=1)
        flip = st.unweighted_sign_flip_test(diff.differences, seed=av.SEED)
        per_seed = [study.pair("S2S-B", "guard", "RULE", "guard", metric, cells,
                               seed=seed, control_seed=1).differences
                    for seed in study.seeds("S2S-B", "guard")]
        consistency = st.unweighted_seed_consistency(per_seed, favourable=alternative)
        splits = {split: st.unweighted_effect(study.pair(
            "S2S-B", "guard", "RULE", "guard", metric, cells, splits=(split,),
            control_seed=1).differences) for split in av.TEST_SPLITS}
        tests.append({
            "id": tid, "metric": metric, "cell": f"{lang}/{noise}",
            "systems": ["S2S-B:guard (3 seed)", "RULE:guard"], "alternative": alternative,
            "cluster": "document", "n_clusters": flip.n_clusters,
            "effect_pp": round(100 * flip.statistic, 3),
            "p": flip.p_less, "seed_effects_pp": [round(100 * v, 3) for v in consistency.per_seed],
            "robust_across_seeds": consistency.consistent,
            "split_effects_pp": {k: round(100 * v, 3) for k, v in splits.items()},
        })
    for test, p in zip(tests, st.holm_adjust([t["p"] for t in tests]), strict=True):
        test["p_holm"] = p
        test["decision"] = "reject H0" if p <= st.H_ALPHA else "not rejected"
    return tests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main_dir", type=Path, default=MAIN_DIR)
    parser.add_argument("--rule_dir", type=Path, default=RULE_DIR)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if not any(args.rule_dir.rglob("rule-*.json")):
        raise SystemExit(f"Thiếu điểm của luật trong {args.rule_dir}: chạy python tools/download_data.py --audit")
    tests = run(load(args.main_dir, args.rule_dir))
    result = {"alpha": st.H_ALPHA, "correction": "Holm trên 5 kiểm định",
              "method": "kiểm định hoán vị dấu ghép cặp theo tài liệu, hiệu số không trọng số; "
                        "âm nghĩa là ByT5 thấp hơn luật",
              "splits": list(av.TEST_SPLITS), "tests": tests}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for t in tests:
        print(t["id"], t["metric"], t["cell"], t["n_clusters"], t["effect_pp"], t["p"], t["p_holm"],
              t["robust_across_seeds"], t["split_effects_pp"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
