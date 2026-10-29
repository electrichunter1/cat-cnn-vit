# Independent raw-logit closure audit: 967bf44

Canonical repo read only; no production edits, image training, optimizer updates, corpus download or actual CUDA replay. Reviewed new producer hook, its tests, and the unchanged shared receipt consumer.

## Producer closure: passed

The top-level model forward hook in `evaluation/replay_imagenet_scale_results.py:33` checks that outputs are FP32 tensors of exactly `(input batch size, 2)` and all finite before the evaluator can compute cross entropy, softmax or argmax. It counts successfully checked batches, rejects no-forward success, preserves valid outputs unchanged, and removes itself in `finally` after success or failure.

The original tiny shared-evaluator probe returning `[[-inf,0],[0,-inf],[-inf,0]]` now raises `Replay raw logits must be finite before scoring`. Cross entropy was called **zero** times, and no hook remained after the exception.

`python -m unittest evaluation.test_fullframe_replay evaluation.test_fullframe_result_verification -v`: **33/33 passed**, including all four new raw-logit guard tests. These are CPU fixtures, not real Windows replay evidence.

A counting-only DataLoader over 50,000 integers with batch256 and no shuffle produced exactly **196** top-level calls, with **80** rows in the final batch. The hook recorded `{batches_checked:196, all_finite:true, dtype:"float32", shape:"[batch,2]", validation_point:"before loss, softmax and argmax"}`. No image corpus was used. The actual shared evaluation loader is also the ordinary nonshuffled batch loader, so `ceil(rows/batch_size)` is the expected call count here.

## Remaining consumer blocker: raw-logit proof is ignored (P2)

`evaluation/verify_imagenet_scale_results.py:347-355` does not read `raw_logit_validation`. Its implementation is unchanged by 967bf44. Direct tiny receipt probes with correct existing bindings/decision/error fields were accepted with every one of:

- no `raw_logit_validation` key;
- `raw_logit_validation:false`;
- a string value;
- `batches_checked:0`;
- `all_finite:false`;
- `batches_checked:NaN`;
- `batches_checked:1` for 50,000 rows at batch256;
- `dtype:"float16"`.

Consequently an older completed `prediction_replay_v1` envelope without raw-logit checks can still certify the final run or matrix. The new producer prevents new bad forwards; the independent consumer does not yet require evidence that the new producer ran.

Require a proof dict with strict `all_finite is True`, the declared FP32/binary-shape/pre-scoring semantics, and `type(batches_checked) is int` equal to `ceil(rows/batch_size)` (positive). Require a positive integer replay batch size and bind it to the planned replay batch where known. For the strict run producer that uses protocol batch256, the expected count is196. Matrix receipts need their actual replay batch size declared and verified as well because the same shared consumer handles them. Add missing/false/malformed/zero/NaN/wrong-count/wrong-dtype consumer rejection tests. Requiring only current source-receipt presence is insufficient because the consumer does not establish the producer logic from it.

This consumer gap was reported to parent immediately. Full corpus/runtime gates and matching corrected1m matrix/strict-run checkpoint SHAs remain parent-controlled prerequisites, as before.
