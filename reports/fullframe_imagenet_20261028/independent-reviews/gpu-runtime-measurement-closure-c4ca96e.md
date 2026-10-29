# Runtime measurement closure: c4ca96e

Read-only review at `c4ca96e41009ebe7492adf9f2e131c9f92a538a6`. Both measurement gaps reported against278c95b are closed in source.

- Each worker candidate now records initial iterator/first CPU batch latency before timed trials, performs no optimizer update in that probe, and discloses the unchanged OS-cache state. Every timed epoch resets to its declared sampler epoch. Full coverage and paired visit-order checks remain intact, so the startup probe neither substitutes for a timed full epoch nor changes frozen membership/update counts.
- Full-trial UTC boundaries now sit immediately around the synchronized timed training interval, after model/optimizer construction. Per-trial NVIDIA CSV summaries filter to these actual boundaries. Complete/readiness status requires both whole-monitoring and every per-trial telemetry coverage check to pass. Startup, global telemetry and per-trial telemetry scopes are distinguished; model-exclusive versus device-wide VRAM limitations are explicit.

`.venv/bin/python -m unittest evaluation.test_fullframe_runtime -v` passes all five tiny fixtures (0.007seconds), including the new test proving outside-window idle/low-use samples do not contaminate trial utilization/memory summaries. No training, GPU profile or download ran on Mac, and no production code was edited.

The frozen one-million-photo train IDs, batch256 cap, real preprocessing/augmentation, optimizer recipe, numeric/source/protocol guards and once-per-ID epoch/update checks are preserved. No remaining concrete source gap was found for this requested measurement closure. Actual complete-corpus CUDA receipts and sustained performance remain pending; this is **code closure only, not runtime or quality-training GO**.
