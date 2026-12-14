| analysis | status | reason |
| --- | --- | --- |
| Template sensitivity | not available | Per-line overlap scores and outcomes are not saved by evaluate_v2 |
| Four-level normalization sensitivity | not available | Only normalized metrics are saved; raw text edit counts are absent |
| Risk-coverage and AURC with/without OCR confidence | not available | Saved token confidences lack aligned edit correctness and frozen review decisions |
| Guard component ablations on val | not available | Evaluator variants compare whole guards; component ablation scores need separate runs |
| GR-S2S application replacement | not available | Stratified line bootstrap requires per-line counts discarded by evaluate_v2 |
