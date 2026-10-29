"""Disclose overlap between the discarded hardware pilot and internal reserve."""
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from data.imagenet128_source import sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    legacy = ROOT / "data/external/imagenet128"
    pilot = ROOT / "data/external/imagenet_fullframe/benchmark-51200"
    protocol_path = ROOT / "reports/imagenet128_scale_20261028/approved-protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    indices_path = legacy / "cache/frozen-indices.npz"
    if sha256(indices_path) != protocol["indices_sha256"]:
        raise ValueError("Historical internal reserve fingerprint changed")
    with np.load(indices_path, allow_pickle=False) as saved:
        reserve = saved["validation"].copy()
    if reserve.shape != (2000,) or len(np.unique(reserve)) != 2000:
        raise ValueError("Unexpected internal reserve")
    with (pilot / "source-manifest.csv").open(newline="", encoding="utf-8") as handle:
        pilot_rows = list(csv.DictReader(handle))
    by_name = {row["source_identity"]: row for row in pilot_rows}
    if len(by_name) != len(pilot_rows) or len(by_name) != 51200:
        raise ValueError("Unexpected pilot identities")
    overlaps, offset = [], 0
    for shard in sorted((legacy / "data").glob("train-*.parquet")):
        parquet = pq.ParquetFile(shard)
        stop = offset + parquet.metadata.num_rows
        needed = set(map(int, reserve[(reserve >= offset) & (reserve < stop)] - offset))
        if needed:
            local = 0
            for batch in parquet.iter_batches(batch_size=1024, columns=["image.path", "label"]):
                for row in batch.to_pylist():
                    if local in needed:
                        identity = row["image"]["path"]
                        if identity in by_name:
                            sample = by_name[identity]
                            if int(row["label"]) != int(sample["source_label"]):
                                raise ValueError("Pilot/reserve source-label mismatch")
                            overlaps.append({"source_identity": identity, "reserve_global_index": offset + local,
                                             "source_label": int(row["label"]),
                                             "pilot_row": int(sample["benchmark_row"])})
                    local += 1
        offset = stop
    if offset != 1281167:
        raise ValueError("Historical source coverage differs")
    result = {"pilot_images": len(pilot_rows), "internal_reserve_images": len(reserve),
              "overlapping_photo_identities": len(overlaps),
              "official_validation_or_test_shards_used": False,
              "scope_correction": "The pilot excluded the official validation/test splits, but did not exclude the separate training-derived internal validation reserve. Prior blanket wording 'no validation/test access' was too broad.",
              "use": "Hardware throughput and numerical parity only; no quality scoring or checkpoint selection. All pilot models/optimizer updates are discarded and quality runs start fresh.",
              "inference_limit": "This receipt documents overlap, not an independent generalization estimate. Final quality membership and holdout disjointness must still pass the full-cache audit.",
              "method": "Exact source filename plus source-label join between the pilot manifest and the SHA-verified historical 2000-row internal reserve, reading only filenames/labels from historical training Parquets.",
              "inputs": {"pilot_manifest_sha256": sha256(pilot / "source-manifest.csv"),
                         "pilot_original_provenance_sha256": sha256(pilot / "provenance.json"),
                         "historical_protocol_sha256": sha256(protocol_path),
                         "historical_indices_sha256": sha256(indices_path)},
              "overlaps": sorted(overlaps, key=lambda row: row["reserve_global_index"])}
    output = ROOT / "reports/fullframe_imagenet_20261028/pilot-internal-reserve-disclosure.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"receipt": str(output), "overlapping_photo_identities": len(overlaps)}), flush=True)


if __name__ == "__main__":
    main()
