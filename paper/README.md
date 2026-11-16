# Materials for the seminar paper

The working paper is *CNNs and Vision Transformers for Domestic Cat Classification
with Limited Training Data*. This folder gathers the manuscript snapshot,
experimental methods, evidence, and writing notes in the code repository.

The matched nine-model study is still running. The complete results table and
figures become available after the 54-run analysis finishes. Current status is
recorded in [the study reports](../reports/equalized_300_20261115).

## Start with the manuscript

The Windows writing task is exporting a fresh snapshot of the current Overleaf
source and its required assets into `current-draft`. Its provenance record will
identify the source and retrieval time. The live manuscript may receive later
edits, so consult that record before copying changes back.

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

## Write the remaining sections

The November 16 draft has substantial literature review, Data, and Analysis
sections. Its Abstract, Introduction, Discussion, and Limitations have
placeholders, and a Conclusion still needs to be written. Use the final largest
subset results to replace the provisional column and claims in Analysis.

Explain the empirical research question in the Introduction. In Results, report
the fixed-window comparisons with their data and selection rules. In Discussion,
connect observations to the architectural mechanisms explained in the literature
review and identify which explanations require another controlled experiment.
Describe the actual agent work and your own evaluation of its output using the
records in [the evidence guide](EVIDENCE.md).

The [Windows paper-context handoff](../reports/equalized_300_20261115/windows-paper-context.md)
links the existing draft and the scientific evidence already recovered from the
other chats.
