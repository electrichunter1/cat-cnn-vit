# Cat recognition project — seminar update

**October 7 update:** both models have now completed a small training experiment:
the same **100 images (50 cats, 50 non-cats)**, 10 epochs, and 416 validation images.
The comparison uses all 1,232 held-out test images and reports accuracy, balanced
accuracy, F1, ROC AUC, mistakes, and time. See the
[actual results](../reports/cnn_vs_vit_100_images_20261007/comparison/comparison.md).
Full-dataset training remains unstarted.

You can explain the project this way:

> I used Codex as a programming collaborator to set up a cat-versus-not-cat image
> classification experiment. I built two randomly initialized baselines using
> PyTorch: a convolutional neural network and a small Vision Transformer. The CNN
> learns local visual patterns through convolutional filters. The transformer
> divides the image into patches and uses attention to model relationships among
> them. Neither model uses pretrained weights.
>
> A substantial part of the work was preparing the dataset. I started with Open
> Images labels and a partially downloaded collection. The available dataset now
> contains 51,196 cat images and 6,426 explicitly labeled non-cat images. We
> recovered 35,678 additional cats and checked that every available file could
> be fully decoded. There are still 6,939 listed cats that we could not retrieve;
> those are documented rather than counted as downloaded.
>
> The experiment preserves the official training, validation, and test splits.
> Both models use the same preprocessing, and the training code accounts for the
> unequal class sizes. Each run records its exact image list, settings, and saved
> weights. After checking the code, I trained both models from scratch on the
> same 100 images for 10 epochs. Validation chose a checkpoint for each model;
> then I compared them on the same 1,232 separate test images. I included an
> always-cat baseline because the test set contains many more cats than non-cats.
> This is a small-data pilot, not a general verdict on either architecture.

The technical details behind that explanation:

| | CNN | Vision Transformer |
| --- | --- | --- |
| Input | 128×128 RGB | 128×128 RGB |
| Structure | Three convolution blocks with 32, 64, and 128 channels; pooling; classifier | 64 patches of 16×16 pixels; class token; position embeddings; four transformer blocks |
| Transformer width / heads | — | 128 embedding dimensions / four attention heads |
| Trainable parameters | 93,730 | 900,482 |
| Output | Two class logits | Two class logits |
| Initialization | Random weights | Random weights |

The networks have different parameter counts. An observed accuracy difference could
reflect both architecture and model capacity; this initial setup is a practical
baseline comparison, not an experiment isolating architecture alone.

The available split sizes are:

| Split | Cats | Not-cat | Total |
| --- | ---: | ---: | ---: |
| Training | 49,808 | 6,166 | 55,974 |
| Validation | 350 | 66 | 416 |
| Test | 1,038 | 194 | 1,232 |
| Total | 51,196 | 6,426 | 57,622 |

Labels come from explicit human-verified cat-positive and cat-negative
annotations. An absent cat annotation is not treated as a negative label.
The full list of 426,035 training negatives was not downloaded; the project uses
the 6,166 training negatives already present.

Training uses full-image resizing and normalization, with horizontal flips and
mild color changes only on training images. Inverse-frequency loss weights give
the smaller negative class more influence. Validation reports balanced accuracy
(the average of the two class recalls), plus precision, recall, F1, and a
confusion matrix. The new experiment also records ROC AUC and macro F1. Test
scores are calculated after validation selects checkpoints, without test-based tuning.
The 100-image subset has equal class sizes, so its two loss weights are both 1.

The two main checks each used 256 training and 64 validation images for one
epoch on Apple's MPS GPU. An additional 32-image check verified macOS parallel
data loading. Both architectures also passed finite-gradient checks on CPU and
MPS, and saved checkpoints successfully reloaded. These were brief software
checks, not substantial training runs or reliable accuracy benchmarks.

Dataset recovery reconciled the local cat lists with their annotation CSVs,
streamed the official metadata to locate original sources, and tried public
image renditions with retries and server backoff. The standard CVDF mirror covers
only a subset of the image-label dataset. The remaining public thumbnail URLs
failed; three isolated original-image probes returned HTTP 429. We cannot infer
that every missing original was deleted. The exact missing IDs and recovery
provenance are preserved.

The 100-image pilot uses a fixed budget and identical saved file lists for both
models. Ten epochs mean 1,000 image presentations per model, not 1,000 unique
images. The selected checkpoints may come from an earlier epoch. Larger training
subsets and repeated seeds would be needed for stronger conclusions; full-dataset
training and cloud compute remain unstarted.

Project evidence: `README.md`, `reports/verification.json`,
`data/assets/dataset_status.json`, and `data/assets/cat_download_provenance.jsonl`.

Dataset sources: [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html),
[CVDF mirror scope](https://github.com/cvdfoundation/open-images-dataset), and
[Flickr image URL documentation](https://www.flickr.com/services/api/misc.urls.html).
