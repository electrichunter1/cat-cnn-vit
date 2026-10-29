# Independent coordinator reviews

These are preserved read-only reviews by the Mac coordinator's separate data, training and GPU agents. They certify reviewed code and explicitly described small fixtures at the commits named in each report. **They are not completion of the actual full-source cache, million-photo runtime, eight corrected quality runs or final CUDA prediction/matrix verification.** All real experiment training is assigned to BuzzPC Windows RTX5070Ti CUDA.

## Review map

- `training-logic-independent-audit-28142a0.md`: architecture, sampler/loss/update ordering, exact IEEE/GELU settings, preprocessing and source provenance.
- `STREAMING-REVIEW-4c46011.md` and `training-preparation-script-audit-4c46011.md`: verified-shard overlap, interruption recovery, complete-corpus publication and frozen-index fingerprints. Seventeen tiny data fixtures passed with disclosed Mac test-path canonicalization; no corpus was downloaded or trained on Mac.
- `gpu-final-confirmation-review.md` and `gpu-confirmation-independent-recomputation.json`: all18 bounded pilot trials recomputed. These are warmed hardware timings, not quality or full-working-set performance. Models/updates were discarded.
- `gpu-runtime-measurement-closure-c4ca96e.md`: source/fixture closure for separate worker startup and per-trial timestamp-bound telemetry. Actual million-photo CUDA measurements remain a separate gate.
- `training-result-verifier-audit-54fba69.md`: complete run inventories, selection, checkpoint/optimizer/source evidence and metric recomputation.
- `EXPLANATION-CLOSURE-c4ca96e.md`: reproduced nonfinite-output failure was fixed; legacy and full-frame cache bytes, metadata, geometry and fixed-order fixtures passed.
- `training-replay-closure-audit-967bf44.md`: raw-logit producer fix passed; its then-open consumer finding was subsequently closed by481abcb.
- `training-replay-matrix-audit-481abcb.md`: mandatory finite raw-proof consumer closure, checkpoint joins, immutable inputs and final publication.
- `PAIRED-SOURCE-EXECUTION-REVIEW-481abcb.md`: pinned raw-shard/cache binding, projected source identities and label joins, historical/canonical execution and rejection fixtures. Actual50krow correspondence and CUDA controls still must run.

## Scope corrections and remaining gates

The hardware pilot came from the official training split but included76photos also in the separately reserved internal validation set. No official validation/test split, quality scoring, checkpoint selection or pilot-weight reuse was involved. See `../pilot-internal-reserve-disclosure.json`. Do not repeat the older blanket statement that there was no validation access. The actual million-photo profile uses only the final frozen training IDs and must exclude internal reserve and official held-out identities.

An earlier Windows source receipt differed from Git only for CRLF `.gitattributes`. The481abcb self-LF policy corrected this; the actual132-file Windows strict parity receipt is `../windows-executable-git-parity.json`. Historical raw receipts remain unchanged and their exception is disclosed.

Full source/cache/membership checks, actual-corpus runtime parity/coverage/telemetry and two independent Windows actual-artifact reviews precede conditional compute GO. Then the unchanged controlled recipe launches eight fresh CUDA jobs. Final results require strict eight-run certification plus actual full-row CUDA replay and a paired matrix using the same selected checkpoint SHAs. The coordinator owns final Slides and both-computer artifact verification. The separate six-slide progress snapshot remains historical.
