# Independent final run, replay and paired-matrix artifact audit

Publication reviewed:2bfed5b, including actual all-eight runs, CUDA replay, paired controls and portable metadata. **Run/replay/matrix artifact checks passed. No numerical, selected-checkpoint, identity or coverage blocker found.** Four ancillary README files have a documented Git line-ending transport difference described below.

This was an independent Mac CPU saved-artifact audit. No model training, inference, CUDA execution, original-source decoding or full image-cache byte scan was performed. Actual Windows CUDA and corpus checks are verified through their exact hash-bound artifacts/receipts, not presented as fresh Mac execution.

Reproducible checker: `work/fullframe-final-artifact-audit.py`; detailed results: `work/fullframe-final-artifact-audit.json`. The available-run checker `work/fullframe-available-run-audit.py` also completed all8 and retains per-run timing, telemetry, CSV/NPZ equality and epoch-count details in its JSON.

## All eight saved runs and actual CUDA replay

All8 expected model/size pairs are present. Rechecked complete ordered epoch history, exact full-epoch coverage/class counts/update/presentation budgets, ten predeclared validation looks, earliest-tie checkpoint choice, selected checkpoint byte SHA/config/architecture/state, final finite AdamW moments and every-parameter counters, CNN BatchNorm counters, serialized CUDA state evidence, exact132-file frozen executable receipt/Git blobs, approved protocol and raw-score/argmax mapping. CNN/ViT epoch identity orders agree at every size. Exact50,000-row CSV→NPZ agreement and copied telemetry summary recomputation passed in the reusable available-run audit.

Every independently reconstructed per-run saved-artifact record, with replay required, equals the published strict final eight-run certificate. Official and frozen500-view confusion/precision/recall/F1 and direct pairwise tie-aware AUC are recomputed independently from CSVs by the verification formulas, separate from training metrics.

The completed actual Windows replay envelope has exactly8 identities. Each entry binds the actual selected checkpoint,50kCSV, approved protocol, canonical input-image and label NPY digests. All8 have50,000 ordered rows,256 batch size, **196 successful finite FP32 raw-logit batches checked before loss/softmax/argmax**, zero raw-argmax disagreements, and maximum saved/live score error **0.0**. Source receipt matches the frozen source tree. All48 original run-artifact digests in the replay envelope match current local actual files.

| Model | Unique training photos | Epochs | Updates | Selected epoch | Official50k balanced accuracy | Official AUC | Fixed500 balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
|CNN|1,000|125|500|13|61.5306533%|0.6616456281|59.6%|
|ViT|1,000|125|500|25|51.1587940%|0.5451204422|51.6%|
|CNN|10,000|13|520|12|63.9045226%|0.7008639598|63.8%|
|ViT|10,000|13|520|13|59.0391960%|0.6174048241|58.8%|
|CNN|100,000|10|3,910|7|72.7507538%|0.8024631558|69.8%|
|ViT|100,000|10|3,910|9|61.1527638%|0.6612723216|59.0%|
|CNN|1,000,000|10|39,070|7|78.8864322%|0.8635163819|78.0%|
|ViT|1,000,000|10|39,070|9|69.8110553%|0.7592258894|69.6%|

The fixed500 is a subset of the same official test, not another independent test. Million-photo training pools contain5,000 cats and995,000 primary-class negatives; ten epochs are10million presentations of1million unique photos. No result-guided settings changes were identified; all configs retain the exact approved protocol.

## Paired million-photo controls

Checked all8 CSVs of the2models ×2training inputs ×2test inputs matrix,50,000 rows each. Every row index, ASCII source filename, primary label and binary target equals the actual portable source-ID/label arrays. Both domain manifests bind to those exact same ID and label NPY bytes; all50,000 filenames are unique/nonempty. Portable source dimensions are valid int32[50000,2], positive and SHA-bound to the full-frame cache audit. Each domain's source-ID derivation receipt binds the correct dataset/revision,50000 rows, label/ID/cache-audit digests and expected raw shard inventory.

All classification metrics and direct pairwise AUC below were independently recomputed. Each cell's CSV, metric JSON and replay receipt matches its manifest SHA. Cross-preprocessing overrides are explicit only off-diagonal. Both the generation and separate fresh CUDA replay guards certify196 finite FP32 batches, zero decision disagreements and maximum score error0.0. Same-input diagonal CSVs reproduce the actual selected-run original CSV decisions/scores.

| Model | Trained on | Tested on | Official balanced accuracy | Official AUC |
|---|---|---|---:|---:|
|CNN|crop|crop|79.6663317%|0.8721460905|
|CNN|crop|full frame|75.2964824%|0.8412290653|
|CNN|full frame|crop|77.9185930%|0.8555025126|
|CNN|full frame|full frame|78.8864322%|0.8635163819|
|ViT|crop|crop|73.4643216%|0.8080492864|
|ViT|crop|full frame|70.6643216%|0.7901262714|
|ViT|full frame|crop|71.0783920%|0.7844269347|
|ViT|full frame|full frame|69.8110553%|0.7592258894|

Each of the4 actual selected million-photo checkpoint files matches its manifest and both same-trained-domain cells. Their checkpoint/protocol SHAs and selected epochs join the complete crop/full strict certificates and the ready receipt. The full-frame matrix certificate equals the standalone final eight-run certificate exactly. `ready-for-review.json` and `matrix-verification.json` bind the exact matrix bytes and all8 cells; final quality/slide review is still correctly marked external/pending.

These results support honest reporting: preserving the whole photo fixes the requested input contract, but the matched full-frame pipeline did not outperform the cropped baseline on this test. At1m, full-frame versus cropped own-domain balanced accuracy changes are CNN−0.7798995percentage points and ViT−3.6532663points. Controls also vary image scale/padding/interpolation and historical versus canonical execution semantics; this is not a pure cropping-only causal estimate. More-data improvement within the corrected pipeline is observed; automatic improvement from removing the crop is not.

## References, outer executor and transport scope

All available local matrix/ready references and byte-identical portable metadata aliases match their recorded SHAs. The two actual full50k image NPY arrays are absent on this Mac, so their bytes were **not rehashed here**. Their canonical hashes are consistently bound by source/cache audits, strict final data verification, actual Windows replay and matrix receipts. The missing arrays are explicitly enumerated in the JSON report.

The current outer executor snapshot, independent executor review, final-binding probes and completed seven-stage producer receipt all bind exactSHA `fdc9a79eca745c62eb9f648a81cdcfe5a1e94311dbcbc68d4c87ee56853fb6ba`. The earlier804/b9f prototype/probe mismatch is closed for the actual executed version. All48 outer original-run fingerprints match;115 of119 generated artifacts match byte-for-byte on the Mac, including every numeric NPZ, PNG, CSV and JSON result/map artifact.

The remaining4 are explanation `README.md` files. Git normalized their Windows CRLF text to LF on the Mac: observedSHA9448f752... versus recordedWindowsSHA79b44a05.... Reconstructing CRLF from each local LF text yields the exact recorded Windows SHA. This is an identified documentary transport transformation, not a numeric/result/figure difference. It was reported promptly; do not describe all119 files as raw-byte identical across hosts until that difference is preserved or separately documented in the final handoff. The reproducible checker accepts only this exact named README/CRLF reconstruction case and records every exception; it does not relax hashes for any scientific artifact.

**Clearance:** saved training, selection, metric, CUDA-replay and paired-control artifact scope passes. Parent coordinator and the two final Windows result/map reviewers own final slide readiness. Heatmap visual/numeric interpretation and Slides/export verification were assigned separately and are not certified by this run/matrix audit.
