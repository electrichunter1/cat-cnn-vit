# Data: code versus assets

The Python files here prepare images and labels. `cat_data.py` is the part used
by training, evaluation, and inference. It turns a JPG into a normalized tensor.

`assets/` contains the actual photographs, official CSV annotations, six label
manifests, source URL mappings, and acquisition reports. It is the original
`ImageLabels/` folder, moved intact after its scripts were separated out.

From the project root, use `.venv/bin/python -m data.prepare_cats --help` to see
download/audit options. This script defaults to `data/assets/` automatically.
`dataset_picker.py` regenerates manifests from the large CSVs when run; it is
not necessary to run it just to read or train on the prepared data.

`legacy/downloader.py` is the older S3 downloader. It uses optional
`boto3`/`botocore` dependencies; the current preparation workflow uses system curl.
Use the project-root `.venv/`, not the historical environment retained in assets.
