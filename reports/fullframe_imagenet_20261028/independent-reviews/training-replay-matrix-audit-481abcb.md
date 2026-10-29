# Independent replay-consumer closure and matrix-publication audit: 481abcb

Reviewed executable code introduced by `481abcb`. While reviewing, HEAD moved to `e55167379ebe849357edf6061314e75114ff564b`, which changes only saved reports; the reviewed executable code is unchanged. Canonical repository remained read only. No real image training, optimizer update, full source download, real CUDA execution or production edits occurred.

## Verdict

The 967bf44 receipt-consumer finding is **closed**. No new concrete blocker was found in the requested builder selection/certificate/provenance/snapshot/postflight/publication scope. This is a code and small-fixture clearance, not full-data readiness or permission for quality training/results claims.

## Replay consumer closure

The shared `verify_replay_receipt` now requires positive strict-integer `rows` and `batch_size`; a proof dict; `all_finite is True`; FP32, `[batch,2]`, before-loss/softmax/argmax semantics; and a strict integer batch count equal to ceiling(rows/batch_size). Strict eight-run verification binds batch size to the protocol. Matrix replay can declare its actual positive integer batch, while its count must still cover all supplied rows.

Independently reran prior invalid-proof probes. Missing proof, false, string, zero count, false all_finite, NaN count, count1 for50k/B256, float16 dtype, boolean count, and floating196.0 count were all **rejected**. Valid196 accepted. The actual no-drop evaluation loader at50k/B256 has196 batches with80 rows last, as established in the previous closure audit. Older completed v1 receipts without this proof can no longer certify via the shared consumer.

`python -m unittest evaluation.test_fullframe_replay evaluation.test_fullframe_result_verification -v`: **34/34 passed** on small CPU fixtures, including consumer semantic/count/batch-substitution cases. No actual Windows replay was performed here.

## Builder selection and certificate joining

- `build` freshly derives both strict final eight-run certificates from the supplied actual run roots/data/protocols. Full-frame certification additionally consumes the completed CUDA replay envelope. Each certificate must pass, be complete and carry the correct source pin.
- Exactly16 distinct run folders' six immutable artifacts are snapshotted: config, history, result, best, last, CSV =96 distinct paths. Passing the same crop/full root cannot silently reduce this inventory.
- `selected_checkpoint_join` requires all eight unique expected identities in each final certificate and exactly four checkpoint entries. Each model/domain's million-image selected checkpoint SHA must equal the matrix checkpoint ref and every cell trained on that domain, independent of which input is tested. Protocol hashes must match the record, its certificate, checkpoint ref and cells. This now explicitly implements the cross-certificate checkpoint-SHA join requested in earlier audits.
- New matrix outputs persist the two complete selection certificates and all four explicit identical-checkpoint joins. No new checkpoint selection, threshold fitting or training is performed by this builder.

## Provenance, snapshots and final publication

- `input_snapshot` hashes both protocols, full live replay envelope, each source-tree/completed download receipt, cache/identity audits, frozen indices, actual validation image/label bytes, full-frame IDs, and every raw validation shard. It validates source inventories through the data agent's reviewed helper. Train cache payloads are independently rehashed by full strict verification in preflight and postflight.
- `executable_snapshot` inventories all tracked and nonignored untracked Python/shell/requirements files plus `.gitattributes`; their actual byte hashes are captured and compared at postflight. Current executable inventory has132 files. Independently compared all132 actual files with their Git blobs at e551673: **zero mismatches**, and that commit has no executable delta after481.
- The `unchanged` closure rehashes96 run artifacts, all bound input/source/protocol/replay paths and executable sources. Postflight joins selected checkpoints again, reruns both strict final experiment verifiers and requires their certificates equal the initial certificates; unchanged is checked again afterward.
- Output directory must be new. Progress uses a distinct schema with false final flags. Final publication requires all eight distinct cells and selected-checkpoint joins, completes postflight, verifies the candidate through the strict matrix verifier, completes postflight a second time, checks saved certificates against those joined, and rehashes every manifest reference. It then renames the candidate to `matrix.json` and writes verification/ready receipts. Readiness explicitly says external quality/slide review remains pending.
- Failed initial postflight publishes no final matrix or ready certificate. Failed candidate verification/second postflight quarantines the attempted candidate under progress schema with false flags. JSON writes are atomic/fsynced and forbid NaN values. Existing outputs are preserved.

## Exact small builder fixture execution

This Mac Python has **no PyArrow**, verified with `find_spec`. To avoid installing dependencies or pretending Parquet tests ran, `work/paired-matrix-publication-audit-fixture.py` AST-extracts the exact unmodified non-Arrow builder functions and corresponding existing checkpoint/publication test class. It executes their actual function bodies and existing test methods; source derivation and the two GPU-policy tests are deliberately excluded. Existing publication fixtures mock the full matrix verifier, as they also do in the repository tests; the verifier's separate34-test suite ran normally above.

**9/9 existing checkpoint/publication fixture tests passed**: selected SHA substitution, same checkpoint under either tested input, incomplete certificate, first postflight failure, second postflight quarantine, missing cell, successful joined publication,96-artifact snapshot, and strict JSON rejection.

Additional exact helper checks:

- missing/duplicate certificate identity, wrong checkpoint protocol and wrong cell protocol rejected;
- tiny20-path input snapshot covered both domains, both protocols and replay; changing a raw validation-shard fixture changed the snapshot (source_inventory mocked only for this narrow snapshot test; core identity/source audit belongs to data agent);
- actual executable snapshot matched the current132-file tracked executable set;
- nested generated CSV reference mutation rejected.

The full builder, real Parquet identity derivation and real Windows matrix forwards were not run on this Mac. Source inventory/identity and finite evaluation arms were assigned to the other audit agent. Full source/cache/membership and full-cache runtime evidence remain incomplete according to parent, so quality GO remains pending.
