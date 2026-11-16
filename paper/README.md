# Materials for the seminar paper

The working paper is *CNNs and Vision Transformers for Domestic Cat Classification
with Limited Training Data*. This folder gathers the manuscript snapshot,
experimental methods, evidence, and writing notes in the code repository.

The matched nine-model study is still running. The complete results table and
figures become available after the 54-run analysis finishes. Current status is
recorded in [the study reports](../reports/equalized_300_20261115).

## Start with the manuscript

The [editable rough-draft copy](https://www.overleaf.com/project/6afabe0e5478fd602ad47e8d)
has a complete Abstract, Introduction, Discussion, Limitations, and Conclusion.
It compiled to 32 pages on Overleaf. The
[send-now source snapshot](send-now-draft/main.tex) records that version, and the
[verification receipt](../reports/equalized_300_20261115/overleaf-send-now-copy.json)
records the exported source hashes and compilation check. The largest-subset
results and final gallery are marked as pending in this rough draft.

The [current-draft snapshot](current-draft/main.tex) comes from the November 16
Overleaf source export. It includes the [references](current-draft/references.tex)
and inline figures. Check the [provenance record](current-draft/provenance.json)
for the capture time, file hashes, and outstanding sections before copying
changes back to the live manuscript.

Read [the paper requirements](REQUIREMENTS.md), [methods and model settings](METHODS.md),
and [the evidence guide](EVIDENCE.md) alongside the draft. The
[code walkthrough](../docs/CODE_WALKTHROUGH.md) follows the original pipeline.
The matched study runs through
[worker.py](../experiments/equalized_300/worker.py) and
[models.py](../experiments/equalized_300/models.py).

## Use the results with their experimental setting

The complete analysis will supply a nine-model table at all three training
sizes, all five epoch windows, both seeds, checkpoint scores, parameter and
update counts, and plots in PNG and vector PDF. Its CPU entry point is
[analyze.py](../experiments/equalized_300/analyze.py).

The common explanation comparison contains 108 checkpoint sets on 16 shared
photos. Each set includes signed occlusion, a model-specific map, numerical
arrays, labels, scores, photo boundaries, and checkpoint hashes. The published
gallery links and final completion receipt will identify its actual coverage.

## Continue revising

The earlier `current-draft` snapshot has placeholders. The editable rough-draft
copy and `send-now-draft` include the completed sections. Use the final largest
subset results to replace the provisional column and claims in Analysis when
the complete matched-study analysis is available.

Explain the empirical research question in the Introduction. In Results, report
the fixed-window comparisons with their data and selection rules. In Discussion,
connect observations to the architectural mechanisms explained in the literature
review and identify which explanations require another controlled experiment.
Describe the actual agent work and your own evaluation of its output using the
records in [the evidence guide](EVIDENCE.md).

The [Windows paper-context handoff](../reports/equalized_300_20261115/windows-paper-context.md)
links the existing draft and the scientific evidence already recovered from the
other chats.
