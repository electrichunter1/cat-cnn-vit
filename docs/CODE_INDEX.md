# Complete Python code index

[Start here](../START_HERE.md) · [Walkthrough](CODE_WALKTHROUGH.md) · [Experiment guide](EXPERIMENTS.md)

This index covers **148 `.py` files** and **41 `.py.txt` source snapshots**. Report folders include frozen historical copies as well as study-specific drivers.

The active pipeline lives in `data/`, `models/`, `training/`, `evaluation/`, and `inference/`; `scripts/` contains preparation and maintenance tools. `docs/` builders produce presentation materials. Saved files under `reports/` belong to the named experiment and may depend on its original environment.

Generated from the Git file inventory and source docstrings with `python scripts/build_code_index.py`. It does not import the indexed code.

## Jump to a group

- [data](#data) (13 files)
- [models](#models) (4 files)
- [training](#training) (3 files)
- [evaluation](#evaluation) (27 files)
- [inference](#inference) (2 files)
- [scripts](#scripts) (8 files)
- [docs](#docs) (4 files)
- [experiments](#experiments) (19 files)
- [reports/advanced_vit_comparison_20261029](#reportsadvanced_vit_comparison_20261029) (8 files)
- [reports/cnn_vs_vit_100000_20261013](#reportscnn_vs_vit_100000_20261013) (24 files)
- [reports/cnn_vs_vit_all_images_20261014](#reportscnn_vs_vit_all_images_20261014) (21 files)
- [reports/cnn_vs_vit_scaling_20261013](#reportscnn_vs_vit_scaling_20261013) (20 files)
- [reports/data_scaling_assessment_20261029](#reportsdata_scaling_assessment_20261029) (1 file)
- [reports/efficientnet_data_scaling_20261029](#reportsefficientnet_data_scaling_20261029) (5 files)
- [reports/fullframe_imagenet_20261028](#reportsfullframe_imagenet_20261028) (8 files)
- [reports/interpretability_20261028](#reportsinterpretability_20261028) (1 file)
- [reports/long_horizon_vit_20261029](#reportslong_horizon_vit_20261029) (11 files)
- [reports/model_diagnosis_20261029](#reportsmodel_diagnosis_20261029) (1 file)
- [reports/subset_architecture_hpo_20261029](#reportssubset_architecture_hpo_20261029) (9 files)

## data

| File | Purpose |
| --- | --- |
| [__init__.py](../data/__init__.py) | DATA: acquire images and labels, then prepare tensors for the models. |
| [build_cat_sources.py](../data/build_cat_sources.py) | Stream official Open Images metadata, retaining only manifest-listed cats |
| [cat_data.py](../data/cat_data.py) | Shared, manifest-checked cat/not-cat data for the CNN and ViT |
| [dataset_picker.py](../data/dataset_picker.py) | Create downloader-ready cat and not-cat lists for each dataset split. |
| [full_frame.py](../data/full_frame.py) | Fit the entire RGB photograph inside a fixed canvas without cropping. |
| [imagenet128.py](../data/imagenet128.py) | Audited uint8 cache and frozen primary-class ImageNet binary subsets |
| [imagenet128_source.py](../data/imagenet128_source.py) | Pinned public ImageNet mirror download; no account, terms action, or code execution. |
| [imagenet_fullframe.py](../data/imagenet_fullframe.py) | Audit original ImageNet photographs and cache full-scene letterboxed inputs. |
| [imagenet_fullframe_source.py](../data/imagenet_fullframe_source.py) | Pinned full-resolution public mirror |
| [legacy/__init__.py](../data/legacy/__init__.py) | Historical download tools; the current workflow uses data.prepare_cats. |
| [legacy/downloader.py](../data/legacy/downloader.py) | Open Images image downloader |
| [prepare_cats.py](../data/prepare_cats.py) | Download and fully decode every human-verified Open Images cat image |
| [recover_cat_public_urls.py](../data/recover_cat_public_urls.py) | Recover public full-aspect Flickr image URLs through its public oEmbed API |

## models

| File | Purpose |
| --- | --- |
| [__init__.py](../models/__init__.py) | MODELS: the CNN and Vision Transformer layer definitions. |
| [cat_CNN.py](../models/cat_CNN.py) | A small convolutional classifier trained from scratch on RGB cat images. |
| [cat_ViT.py](../models/cat_ViT.py) | A basic Vision Transformer classifier, with no pretrained weights. |
| [execution.py](../models/execution.py) | Process-scoped execution policy for reproducible checkpoint forward passes. |

## training

| File | Purpose |
| --- | --- |
| [__init__.py](../training/__init__.py) | TRAIN: learn weights, validate each epoch, and save checkpoints. |
| [imagenet_scale.py](../training/imagenet_scale.py) | Separate, protocol-gated eight-run ImageNet scaling experiment |
| [train.py](../training/train.py) | Train either cat classifier on the same Open Images split and preprocessing. |

## evaluation

| File | Purpose |
| --- | --- |
| [__init__.py](../evaluation/__init__.py) | EVALUATE: measure a saved model on labeled validation or test images. |
| [audit_saved_runs.py](../evaluation/audit_saved_runs.py) | Recheck the frozen all-image experiment without changing its historical files |
| [benchmark_fullframe_gpu.py](../evaluation/benchmark_fullframe_gpu.py) | Bounded original-photo CUDA pipeline measurements; no quality experiment. |
| [build_paired_preprocessing_matrix.py](../evaluation/build_paired_preprocessing_matrix.py) | Produce paired crop/full-frame controls after all sixteen saved runs finish |
| [compare.py](../evaluation/compare.py) | Compare two completed, equally configured runs using their saved test scores |
| [evaluate.py](../evaluation/evaluate.py) | Evaluate a trained checkpoint; use test only after choosing a final model. |
| [imagenet_explain.py](../evaluation/imagenet_explain.py) | Explain matched CNN/ViT checkpoints on a frozen 128-pixel ImageNet cache |
| [interpret.py](../evaluation/interpret.py) | Explain frozen CNN/ViT checkpoints with Grad-CAM, rollout and patch occlusion |
| [metrics.py](../evaluation/metrics.py) | Probability-based metrics shared by training and final evaluation. |
| [profile_fullframe_runtime.py](../evaluation/profile_fullframe_runtime.py) | Profile frozen million-photo TRAIN IDs on Windows CUDA; discard every model |
| [replay_imagenet_scale_results.py](../evaluation/replay_imagenet_scale_results.py) | Replay all eight completed full-frame checkpoints on all official rows |
| [show_fullframe_preprocessing.py](../evaluation/show_fullframe_preprocessing.py) | Render actual paired source/cropped/full-frame inputs without model scoring. |
| [test_architecture_audit.py](../evaluation/test_architecture_audit.py) | Executable structural checks for the saved CNN and ViT baselines |
| [test_dataset_restore.py](../evaluation/test_dataset_restore.py) | Small serialized-archive fixtures for cross-computer dataset restoration. |
| [test_full_frame.py](../evaluation/test_full_frame.py) | Preserve scene boundaries and replay saved preprocessing consistently. |
| [test_fullframe_replay.py](../evaluation/test_fullframe_replay.py) | Synthetic live/saved decision comparison; no trained model or GPU work. |
| [test_fullframe_result_verification.py](../evaluation/test_fullframe_result_verification.py) | Small CPU fixtures for fail-closed reporting; no ImageNet corpus or GPU work. |
| [test_fullframe_runtime.py](../evaluation/test_fullframe_runtime.py) | Small external-telemetry contract checks; no GPU work or training. |
| [test_fullframe_streaming.py](../evaluation/test_fullframe_streaming.py) | Tiny CPU fixtures for download overlap, receipt gates and cache restarts. |
| [test_imagenet_explain.py](../evaluation/test_imagenet_explain.py) | Small, synthetic cache/CSV/interpretation checks; never a trained benchmark. |
| [test_imagenet_scale.py](../evaluation/test_imagenet_scale.py) | Data identity, weighting and coverage checks without ImageNet pixels. |
| [test_interpret.py](../evaluation/test_interpret.py) | Meaningful checks for interpretation math, independent of downloaded photos. |
| [test_manifest_selection.py](../evaluation/test_manifest_selection.py) | Prevent frozen training lists from changing labels or leaking test images |
| [test_metrics.py](../evaluation/test_metrics.py) | Small checks of the metric math, including the imbalanced-test-set baseline |
| [test_paired_matrix_generation.py](../evaluation/test_paired_matrix_generation.py) | Tiny CPU fixtures for paired-matrix provenance and publication controls. |
| [verify_cross_domain_results.py](../evaluation/verify_cross_domain_results.py) | Historical cross-domain audit, or strict paired crop/full-frame 2x2 controls |
| [verify_imagenet_scale_results.py](../evaluation/verify_imagenet_scale_results.py) | Strict CPU-only audit of all eight ImageNet scaling runs |

## inference

| File | Purpose |
| --- | --- |
| [__init__.py](../inference/__init__.py) | INFERENCE: use saved weights to classify a new photograph. |
| [predict.py](../inference/predict.py) | Predict cat vs not-cat for one image using a saved CNN or ViT checkpoint. |

## scripts

| File | Purpose |
| --- | --- |
| [audit_dataset_archive.py](../scripts/audit_dataset_archive.py) | Verify frozen photograph bytes inside split GitHub-release archives. |
| [audit_fullframe_pilot_reserve.py](../scripts/audit_fullframe_pilot_reserve.py) | Disclose overlap between the discarded hardware pilot and internal reserve. |
| [await_fullframe_preparation.py](../scripts/await_fullframe_preparation.py) | Continue reviewed data preparation, optionally alongside verified downloads |
| [build_code_index.py](../scripts/build_code_index.py) | Build a linked catalog of versioned Python modules and frozen source snapshots. |
| [prepare_fullframe_benchmark.py](../scripts/prepare_fullframe_benchmark.py) | Prepare a bounded real-training-image cache for hardware benchmarks only. |
| [prepare_fullframe_imagenet.py](../scripts/prepare_fullframe_imagenet.py) | Prepare full-scene data and freeze a recipe before any new test inference. |
| [prepare_imagenet128.py](../scripts/prepare_imagenet128.py) | Audit all pinned images, deduplicate exact RGB identities and propose indices |
| [restore_dataset.py](../scripts/restore_dataset.py) | Download, verify and restore the frozen dataset from this private GitHub release |

## docs

| File | Purpose |
| --- | --- |
| [diagrams/build_architecture_poster.py](../docs/diagrams/build_architecture_poster.py) | Draw the conceptual project poster; never imports or runs model code |
| [evaluation_update_20261014/build_update.py](../docs/evaluation_update_20261014/build_update.py) | Refresh the existing training/evaluation slides from saved experiment results |
| [weekly_progress_20261007/build_drafts.py](../docs/weekly_progress_20261007/build_drafts.py) | Prepare native Slides requests for three drafts in the copied class deck |
| [weekly_progress_20261014/build_week.py](../docs/weekly_progress_20261014/build_week.py) | Prepare a new weekly section while restoring the previous week's slides |

## experiments

| File | Purpose |
| --- | --- |
| [__init__.py](../experiments/__init__.py) | Versioned, reproducible comparison studies. |
| [equalized_300/__init__.py](../experiments/equalized_300/__init__.py) | Shared data and workers for the matched nine-architecture 300-epoch grid. |
| [equalized_300/analyze.py](../experiments/equalized_300/analyze.py) | Verify all 54 runs and saved predictions, summarize epoch windows, and export paired photo-bootstrap results. |
| [equalized_300/data.py](../experiments/equalized_300/data.py) | Hash-verified shared train/tune pixels; no confirmation/test loading. |
| [equalized_300/explain.py](../experiments/equalized_300/explain.py) | Replay one completed run and produce matched, numeric checkpoint explanations. |
| [equalized_300/export_analysis_inputs.py](../experiments/equalized_300/export_analysis_inputs.py) | Publish compact, hash-bound Mac prediction evidence for combined CPU analysis. |
| [equalized_300/inventory.py](../experiments/equalized_300/inventory.py) | Freeze the matched grid and validation-only historical learning-rate choices. |
| [equalized_300/mac_finish.py](../experiments/equalized_300/mac_finish.py) | Finish the Mac queue with independent metrics, native MPS maps and publication |
| [equalized_300/models.py](../experiments/equalized_300/models.py) | Portable definitions matching the historical nine scratch architectures. |
| [equalized_300/paper_figures.py](../experiments/equalized_300/paper_figures.py) | Verify all 108 checkpoint sets and assemble the common figure, diagnostics, and contact sheets. |
| [equalized_300/serve_results.py](../experiments/equalized_300/serve_results.py) | Read-only, direct-link export of completed Mac run artifacts to BuzzPC. |
| [equalized_300/test_explain.py](../experiments/equalized_300/test_explain.py) | Check signed occlusion, finite map guards and native-logit equivalence. |
| [equalized_300/test_worker.py](../experiments/equalized_300/test_worker.py) | Check model equivalence, fixed inventory, historical batching and saved state. |
| [equalized_300/windows_audit_fresh.py](../experiments/equalized_300/windows_audit_fresh.py) | Independently verify completed fresh runs against exact data and fixed schedules. |
| [equalized_300/windows_benchmark.py](../experiments/equalized_300/windows_benchmark.py) | Measure full 5,000-photo training-only epochs on BuzzPC with discarded weights. |
| [equalized_300/windows_build_gallery.py](../experiments/equalized_300/windows_build_gallery.py) | Bind each pair of model maps and render a readable, fixed-order gallery. |
| [equalized_300/windows_export_cache.py](../experiments/equalized_300/windows_export_cache.py) | Export the exact train/tune cache used by the published long-horizon study. |
| [equalized_300/windows_freeze_explanation_sample.py](../experiments/equalized_300/windows_freeze_explanation_sample.py) | Freeze a shared, model-blind sample of tuning photos and verify their content bounds. |
| [equalized_300/windows_import_mac.py](../experiments/equalized_300/windows_import_mac.py) | Copy acknowledged Mac run outputs over the existing private Ethernet link. |
| [equalized_300/windows_serve_cache.py](../experiments/equalized_300/windows_serve_cache.py) | Temporary read-only direct-link transfer of the five verified cache files. |
| [equalized_300/windows_verify_reuse.py](../experiments/equalized_300/windows_verify_reuse.py) | Rebind the twelve completed 300-epoch runs to their published evidence and local weights. |
| [equalized_300/worker.py](../experiments/equalized_300/worker.py) | Run disjoint equalized-grid cells on MPS or CUDA with auditable full coverage |

## reports/advanced_vit_comparison_20261029

| File | Purpose |
| --- | --- |
| [analyze_comparison.initial.py.txt](../reports/advanced_vit_comparison_20261029/analyze_comparison.initial.py.txt) | CPU-only analysis under the published prospective plan |
| [analyze_comparison.py.txt](../reports/advanced_vit_comparison_20261029/analyze_comparison.py.txt) | CPU-only analysis under the published prospective plan |
| [common.py.txt](../reports/advanced_vit_comparison_20261029/common.py.txt) | Saved experiment or utility source; see the enclosing study guide |
| [model_factory.py.txt](../reports/advanced_vit_comparison_20261029/model_factory.py.txt) | Pinned official non-distilled DeiT-Tiny; no pretrained or teacher weights. |
| [prepare_experiment.py.txt](../reports/advanced_vit_comparison_20261029/prepare_experiment.py.txt) | Freeze the existing memberships and baseline, without training or scoring. |
| [publish_final.py.txt](../reports/advanced_vit_comparison_20261029/publish_final.py.txt) | Publish frozen actual results, predictions and review receipts after all GO. |
| [render_comparison.py.txt](../reports/advanced_vit_comparison_20261029/render_comparison.py.txt) | Plot approved result fields without changing metrics or selections. |
| [run_experiment.py.txt](../reports/advanced_vit_comparison_20261029/run_experiment.py.txt) | Official DeiT-Tiny adapter over the unchanged audited training core. |

## reports/cnn_vs_vit_100000_20261013

| File | Purpose |
| --- | --- |
| [build_negative_sources.py](../reports/cnn_vs_vit_100000_20261013/build_negative_sources.py) | Find official download URLs for explicitly human-labeled non-cat images |
| [download_training_images.py](../reports/cnn_vs_vit_100000_20261013/download_training_images.py) | Download additional verified training examples without touching evaluation |
| [finish_pipeline.py](../reports/cnn_vs_vit_100000_20261013/finish_pipeline.py) | Continue directly from the active image download into training and reporting. |
| [run_experiment.py](../reports/cnn_vs_vit_100000_20261013/run_experiment.py) | Freeze 100,000 real images, train CNN and ViT, then evaluate both |
| [source/data/__init__.py](../reports/cnn_vs_vit_100000_20261013/source/data/__init__.py) | DATA: acquire images and labels, then prepare tensors for the models. |
| [source/data/build_cat_sources.py](../reports/cnn_vs_vit_100000_20261013/source/data/build_cat_sources.py) | Stream official Open Images metadata, retaining only manifest-listed cats |
| [source/data/cat_data.py](../reports/cnn_vs_vit_100000_20261013/source/data/cat_data.py) | Shared, manifest-checked cat/not-cat data for the CNN and ViT |
| [source/data/dataset_picker.py](../reports/cnn_vs_vit_100000_20261013/source/data/dataset_picker.py) | Create downloader-ready cat and not-cat lists for each dataset split. |
| [source/data/prepare_cats.py](../reports/cnn_vs_vit_100000_20261013/source/data/prepare_cats.py) | Download and fully decode every human-verified Open Images cat image |
| [source/data/recover_cat_public_urls.py](../reports/cnn_vs_vit_100000_20261013/source/data/recover_cat_public_urls.py) | Recover public full-aspect Flickr image URLs through its public oEmbed API |
| [source/evaluation/__init__.py](../reports/cnn_vs_vit_100000_20261013/source/evaluation/__init__.py) | EVALUATE: measure a saved model on labeled validation or test images. |
| [source/evaluation/compare.py](../reports/cnn_vs_vit_100000_20261013/source/evaluation/compare.py) | Compare two completed, equally configured runs using their saved test scores |
| [source/evaluation/evaluate.py](../reports/cnn_vs_vit_100000_20261013/source/evaluation/evaluate.py) | Evaluate a trained checkpoint; use test only after choosing a final model. |
| [source/evaluation/metrics.py](../reports/cnn_vs_vit_100000_20261013/source/evaluation/metrics.py) | Probability-based metrics shared by training and final evaluation. |
| [source/evaluation/test_manifest_selection.py](../reports/cnn_vs_vit_100000_20261013/source/evaluation/test_manifest_selection.py) | Prevent frozen training lists from changing labels or leaking test images |
| [source/evaluation/test_metrics.py](../reports/cnn_vs_vit_100000_20261013/source/evaluation/test_metrics.py) | Small checks of the metric math, including the imbalanced-test-set baseline |
| [source/inference/__init__.py](../reports/cnn_vs_vit_100000_20261013/source/inference/__init__.py) | INFERENCE: use saved weights to classify a new photograph. |
| [source/inference/predict.py](../reports/cnn_vs_vit_100000_20261013/source/inference/predict.py) | Predict cat vs not-cat for one image using a saved CNN or ViT checkpoint. |
| [source/models/__init__.py](../reports/cnn_vs_vit_100000_20261013/source/models/__init__.py) | MODELS: the CNN and Vision Transformer layer definitions. |
| [source/models/cat_CNN.py](../reports/cnn_vs_vit_100000_20261013/source/models/cat_CNN.py) | A small convolutional classifier trained from scratch on RGB cat images. |
| [source/models/cat_ViT.py](../reports/cnn_vs_vit_100000_20261013/source/models/cat_ViT.py) | A basic Vision Transformer classifier, with no pretrained weights. |
| [source/training/__init__.py](../reports/cnn_vs_vit_100000_20261013/source/training/__init__.py) | TRAIN: learn weights, validate each epoch, and save checkpoints. |
| [source/training/train.py](../reports/cnn_vs_vit_100000_20261013/source/training/train.py) | Train either cat classifier on the same Open Images split and preprocessing. |
| [summarize_experiment.py](../reports/cnn_vs_vit_100000_20261013/summarize_experiment.py) | Verify saved predictions and compare all four actual training-set sizes. |

## reports/cnn_vs_vit_all_images_20261014

| File | Purpose |
| --- | --- |
| [run_experiment.py](../reports/cnn_vs_vit_all_images_20261014/run_experiment.py) | Train fresh CNN and ViT models on every usable downloaded training image |
| [source/data/__init__.py](../reports/cnn_vs_vit_all_images_20261014/source/data/__init__.py) | DATA: acquire images and labels, then prepare tensors for the models. |
| [source/data/build_cat_sources.py](../reports/cnn_vs_vit_all_images_20261014/source/data/build_cat_sources.py) | Stream official Open Images metadata, retaining only manifest-listed cats |
| [source/data/cat_data.py](../reports/cnn_vs_vit_all_images_20261014/source/data/cat_data.py) | Shared, manifest-checked cat/not-cat data for the CNN and ViT |
| [source/data/dataset_picker.py](../reports/cnn_vs_vit_all_images_20261014/source/data/dataset_picker.py) | Create downloader-ready cat and not-cat lists for each dataset split. |
| [source/data/prepare_cats.py](../reports/cnn_vs_vit_all_images_20261014/source/data/prepare_cats.py) | Download and fully decode every human-verified Open Images cat image |
| [source/data/recover_cat_public_urls.py](../reports/cnn_vs_vit_all_images_20261014/source/data/recover_cat_public_urls.py) | Recover public full-aspect Flickr image URLs through its public oEmbed API |
| [source/evaluation/__init__.py](../reports/cnn_vs_vit_all_images_20261014/source/evaluation/__init__.py) | EVALUATE: measure a saved model on labeled validation or test images. |
| [source/evaluation/compare.py](../reports/cnn_vs_vit_all_images_20261014/source/evaluation/compare.py) | Compare two completed, equally configured runs using their saved test scores |
| [source/evaluation/evaluate.py](../reports/cnn_vs_vit_all_images_20261014/source/evaluation/evaluate.py) | Evaluate a trained checkpoint; use test only after choosing a final model. |
| [source/evaluation/metrics.py](../reports/cnn_vs_vit_all_images_20261014/source/evaluation/metrics.py) | Probability-based metrics shared by training and final evaluation. |
| [source/evaluation/test_manifest_selection.py](../reports/cnn_vs_vit_all_images_20261014/source/evaluation/test_manifest_selection.py) | Prevent frozen training lists from changing labels or leaking test images |
| [source/evaluation/test_metrics.py](../reports/cnn_vs_vit_all_images_20261014/source/evaluation/test_metrics.py) | Small checks of the metric math, including the imbalanced-test-set baseline |
| [source/inference/__init__.py](../reports/cnn_vs_vit_all_images_20261014/source/inference/__init__.py) | INFERENCE: use saved weights to classify a new photograph. |
| [source/inference/predict.py](../reports/cnn_vs_vit_all_images_20261014/source/inference/predict.py) | Predict cat vs not-cat for one image using a saved CNN or ViT checkpoint. |
| [source/models/__init__.py](../reports/cnn_vs_vit_all_images_20261014/source/models/__init__.py) | MODELS: the CNN and Vision Transformer layer definitions. |
| [source/models/cat_CNN.py](../reports/cnn_vs_vit_all_images_20261014/source/models/cat_CNN.py) | A small convolutional classifier trained from scratch on RGB cat images. |
| [source/models/cat_ViT.py](../reports/cnn_vs_vit_all_images_20261014/source/models/cat_ViT.py) | A basic Vision Transformer classifier, with no pretrained weights. |
| [source/training/__init__.py](../reports/cnn_vs_vit_all_images_20261014/source/training/__init__.py) | TRAIN: learn weights, validate each epoch, and save checkpoints. |
| [source/training/train.py](../reports/cnn_vs_vit_all_images_20261014/source/training/train.py) | Train either cat classifier on the same Open Images split and preprocessing. |
| [summarize_experiment.py](../reports/cnn_vs_vit_all_images_20261014/summarize_experiment.py) | Verify the finished full-collection runs and compare them with earlier runs |

## reports/cnn_vs_vit_scaling_20261013

| File | Purpose |
| --- | --- |
| [run_experiment.py](../reports/cnn_vs_vit_scaling_20261013/run_experiment.py) | Run the fixed 1,000- then 10,000-image comparison without changing the models |
| [source/data/__init__.py](../reports/cnn_vs_vit_scaling_20261013/source/data/__init__.py) | DATA: acquire images and labels, then prepare tensors for the models. |
| [source/data/build_cat_sources.py](../reports/cnn_vs_vit_scaling_20261013/source/data/build_cat_sources.py) | Stream official Open Images metadata, retaining only manifest-listed cats |
| [source/data/cat_data.py](../reports/cnn_vs_vit_scaling_20261013/source/data/cat_data.py) | Shared, manifest-checked cat/not-cat data for the CNN and ViT |
| [source/data/dataset_picker.py](../reports/cnn_vs_vit_scaling_20261013/source/data/dataset_picker.py) | Create downloader-ready cat and not-cat lists for each dataset split. |
| [source/data/prepare_cats.py](../reports/cnn_vs_vit_scaling_20261013/source/data/prepare_cats.py) | Download and fully decode every human-verified Open Images cat image |
| [source/data/recover_cat_public_urls.py](../reports/cnn_vs_vit_scaling_20261013/source/data/recover_cat_public_urls.py) | Recover public full-aspect Flickr image URLs through its public oEmbed API |
| [source/evaluation/__init__.py](../reports/cnn_vs_vit_scaling_20261013/source/evaluation/__init__.py) | EVALUATE: measure a saved model on labeled validation or test images. |
| [source/evaluation/compare.py](../reports/cnn_vs_vit_scaling_20261013/source/evaluation/compare.py) | Compare two completed, equally configured runs using their saved test scores |
| [source/evaluation/evaluate.py](../reports/cnn_vs_vit_scaling_20261013/source/evaluation/evaluate.py) | Evaluate a trained checkpoint; use test only after choosing a final model. |
| [source/evaluation/metrics.py](../reports/cnn_vs_vit_scaling_20261013/source/evaluation/metrics.py) | Probability-based metrics shared by training and final evaluation. |
| [source/evaluation/test_metrics.py](../reports/cnn_vs_vit_scaling_20261013/source/evaluation/test_metrics.py) | Small checks of the metric math, including the imbalanced-test-set baseline |
| [source/inference/__init__.py](../reports/cnn_vs_vit_scaling_20261013/source/inference/__init__.py) | INFERENCE: use saved weights to classify a new photograph. |
| [source/inference/predict.py](../reports/cnn_vs_vit_scaling_20261013/source/inference/predict.py) | Predict cat vs not-cat for one image using a saved CNN or ViT checkpoint. |
| [source/models/__init__.py](../reports/cnn_vs_vit_scaling_20261013/source/models/__init__.py) | MODELS: the CNN and Vision Transformer layer definitions. |
| [source/models/cat_CNN.py](../reports/cnn_vs_vit_scaling_20261013/source/models/cat_CNN.py) | A small convolutional classifier trained from scratch on RGB cat images. |
| [source/models/cat_ViT.py](../reports/cnn_vs_vit_scaling_20261013/source/models/cat_ViT.py) | A basic Vision Transformer classifier, with no pretrained weights. |
| [source/training/__init__.py](../reports/cnn_vs_vit_scaling_20261013/source/training/__init__.py) | TRAIN: learn weights, validate each epoch, and save checkpoints. |
| [source/training/train.py](../reports/cnn_vs_vit_scaling_20261013/source/training/train.py) | Train either cat classifier on the same Open Images split and preprocessing. |
| [summarize_experiment.py](../reports/cnn_vs_vit_scaling_20261013/summarize_experiment.py) | Verify all completed runs and summarize data-size effects and learning curves. |

## reports/data_scaling_assessment_20261029

| File | Purpose |
| --- | --- |
| [analysis-source.py.txt](../reports/data_scaling_assessment_20261029/analysis-source.py.txt) | Read existing measurements only |

## reports/efficientnet_data_scaling_20261029

| File | Purpose |
| --- | --- |
| [analyze_scaling.final.py.txt](../reports/efficientnet_data_scaling_20261029/analyze_scaling.final.py.txt) | CPU-only prospective analysis of the frozen EfficientNet data-size study. |
| [analyze_scaling.py.txt](../reports/efficientnet_data_scaling_20261029/analyze_scaling.py.txt) | CPU-only prospective analysis of the frozen EfficientNet data-size study. |
| [prepare_scaling.py.txt](../reports/efficientnet_data_scaling_20261029/prepare_scaling.py.txt) | Freeze nested training-only subsets without any model or CUDA work. |
| [render_readable_figure.py.txt](../reports/efficientnet_data_scaling_20261029/render_readable_figure.py.txt) | Render existing primary results only; no new metrics or model calls. |
| [run_scaling.py.txt](../reports/efficientnet_data_scaling_20261029/run_scaling.py.txt) | Thin data-membership adapter over the frozen, previously audited trainer. |

## reports/fullframe_imagenet_20261028

| File | Purpose |
| --- | --- |
| [figures/external-legend-controls/renderer-driver.py.txt](../reports/fullframe_imagenet_20261028/figures/external-legend-controls/renderer-driver.py.txt) | Saved experiment or utility source; see the enclosing study guide |
| [figures/external-legend-controls/renderer-function.py.txt](../reports/fullframe_imagenet_20261028/figures/external-legend-controls/renderer-function.py.txt) | Saved experiment or utility source; see the enclosing study guide |
| [final_slides/build_evidence.py.txt](../reports/fullframe_imagenet_20261028/final_slides/build_evidence.py.txt) | Bind the independent clearances and actual results to the slide content. |
| [final_slides/build_figures.py.txt](../reports/fullframe_imagenet_20261028/final_slides/build_figures.py.txt) | Render real paired-control metrics and stored map arrays; never train or infer. |
| [final_slides/build_requests.py.txt](../reports/fullframe_imagenet_20261028/final_slides/build_requests.py.txt) | Build native edits only after the final evidence bundle is independently clear |
| [final_slides/package_deliverables.py.txt](../reports/fullframe_imagenet_20261028/final_slides/package_deliverables.py.txt) | Package the inspected native export, actual maps and independent evidence. |
| [final_windows_slides/build_final_repairs.py.txt](../reports/fullframe_imagenet_20261028/final_windows_slides/build_final_repairs.py.txt) | Saved experiment or utility source; see the enclosing study guide |
| [postrun-outer-executor.py.txt](../reports/fullframe_imagenet_20261028/postrun-outer-executor.py.txt) | Outer fail-closed orchestration; runs frozen CLIs only after all eight jobs finish. |

## reports/interpretability_20261028

| File | Purpose |
| --- | --- |
| [build_seminar_figures.py](../reports/interpretability_20261028/build_seminar_figures.py) | Render compact scientific figures for the October 28 seminar slides. |

## reports/long_horizon_vit_20261029

| File | Purpose |
| --- | --- |
| [analyze_long.py.txt](../reports/long_horizon_vit_20261029/analyze_long.py.txt) | Pure CPU analysis |
| [common.py.txt](../reports/long_horizon_vit_20261029/common.py.txt) | Prospectively frozen helpers for the twelve-trajectory long-horizon study. |
| [complete_publication.py.txt](../reports/long_horizon_vit_20261029/complete_publication.py.txt) | Finalize reviewed report metadata; no model, training or scientific recomputation. |
| [long_train.py.txt](../reports/long_horizon_vit_20261029/long_train.py.txt) | Raw-model, fixed-300-horizon training; GPU/session ownership belongs to caller |
| [postprocessing-v1/analyze_long.py](../reports/long_horizon_vit_20261029/postprocessing-v1/analyze_long.py) | Pure CPU analysis |
| [postprocessing-v1/replay_selected.py](../reports/long_horizon_vit_20261029/postprocessing-v1/replay_selected.py) | Gated selected-checkpoint validation replay, never training or new selection |
| [prepare_study.py.txt](../reports/long_horizon_vit_20261029/prepare_study.py.txt) | Freeze memberships, complete recipe, source bytes and prior-result provenance. |
| [publish_final.py.txt](../reports/long_horizon_vit_20261029/publish_final.py.txt) | Byte-preserving publication of completed artifacts; never changes experiment inputs. |
| [replay_selected.py.txt](../reports/long_horizon_vit_20261029/replay_selected.py.txt) | Gated selected-checkpoint validation replay, never training or new selection |
| [run_study.py.txt](../reports/long_horizon_vit_20261029/run_study.py.txt) | Single Windows CUDA writer: train-only profile, then reviewed fixed inventory. |
| [test_common.py.txt](../reports/long_horizon_vit_20261029/test_common.py.txt) | Independent CPU contracts for the long-horizon study; no image/model forwards |

## reports/model_diagnosis_20261029

| File | Purpose |
| --- | --- |
| [explore_saved_outputs.py.txt](../reports/model_diagnosis_20261029/explore_saved_outputs.py.txt) | Read-only diagnosis of frozen outputs; no threshold fitting or model forwards. |

## reports/subset_architecture_hpo_20261029

| File | Purpose |
| --- | --- |
| [analyze.py.txt](../reports/subset_architecture_hpo_20261029/analyze.py.txt) | CPU-only, prospective paired analysis |
| [confirm.py.txt](../reports/subset_architecture_hpo_20261029/confirm.py.txt) | One independently released, hash-bound confirmation pass for frozen models. |
| [driver.py.txt](../reports/subset_architecture_hpo_20261029/driver.py.txt) | Serial, explicitly bounded successive-halving-style architecture/input HPO. |
| [exclude_pilot.py.txt](../reports/subset_architecture_hpo_20261029/exclude_pilot.py.txt) | Pre-outcome amendment: remove discarded hardware-pilot IDs from confirmation. |
| [experiment.py.txt](../reports/subset_architecture_hpo_20261029/experiment.py.txt) | Bounded scratch-model study; no access to the old official test set. |
| [predict.py.txt](../reports/subset_architecture_hpo_20261029/predict.py.txt) | Use the tuning-selected scratch pipeline on a local whole photograph. |
| [prepare.py.txt](../reports/subset_architecture_hpo_20261029/prepare.py.txt) | Separate subset experiment |
| [report.py.txt](../reports/subset_architecture_hpo_20261029/report.py.txt) | Readable report derived solely from the frozen completed statistical result. |
| [validate_predictor.py.txt](../reports/subset_architecture_hpo_20261029/validate_predictor.py.txt) | Bounded TRAIN-photo-only end-to-end loader/cache parity check. |
