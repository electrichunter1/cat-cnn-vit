# Restore the frozen dataset

The private GitHub Release `dataset-20261028` stores the exact downloaded photographs used by the saved experiments. Git history stores code, checkpoints, image-ID/label lists, histories, predictions, and experiment records. It excludes raw photos, machine virtual environments, temporary files, large upstream CSVs and expendable download caches.

## On a new computer

1. Clone `electrichunter1/cat-cnn-vit` using GitHub Desktop and Fetch/Pull the latest main branch.
2. Install Python 3.12 and GitHub CLI from their official sources. Sign the CLI into the same GitHub account with `gh auth login`.
3. From the repository root, run `python scripts/restore_dataset.py --download`. This downloads the archive parts, checks every SHA-256, and restores missing files beneath `data/assets`. It preserves existing files that agree and refuses to overwrite a file that differs.
4. Create a local `.venv` and install `requirements-analysis.txt`.
5. Run `python -m evaluation.audit_saved_runs --device auto` to reproduce saved test predictions. Use `python -m unittest discover -s evaluation -p "test_*.py"` for code checks.

The archive contains **102,456 JPG images**: 100,808 training, 416 validation and 1,232 test. It is about **12.67 GiB compressed**, split into nine parts smaller than 2 GiB. Allow additional space for downloaded parts, staging extraction and the final images (roughly 40 GiB free is comfortable). Archive parts can be retained in ignored `work/dataset-release` to resume without downloading them again. A partial part must be removed before retrying `--download`; a failed SHA identifies it.

`data/dataset-archive.json` records byte lengths, part order and hashes. The release includes the same manifest. `--verify-only` checks the compressed archive parts without extraction. Photos and label metadata retain their Open Images source/provenance; this repository does not transfer ownership of original photographs.

Historical run CSVs keep their original Mac paths and exact bytes. The dataset selector remaps their split/class/image-ID suffix to this checkout. To score a particular frozen list, use, for example:

```sh
python -m evaluation.evaluate runs/cnn_all_100808_images_seed42_20261014/best.pt --split test --manifest runs/cnn_all_100808_images_seed42_20261014/test/manifest.csv --device auto
```

Saved checkpoints contain model weights/configuration, without optimizer or RNG state. They work for inference on either computer; they do not provide exact interrupted-training continuation.
