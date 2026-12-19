"""Export the scalar history of a local W&B run file (run-<id>.wandb) to CSV.

W&B keeps a full local record of every logged row in <wandb dir>/run-<date>-<id>/run-<id>.wandb.
This reads it offline (no login, no network) and writes one CSV row per history row, with every
scalar key as a column (images and other media are skipped).

Usage (login node is fine; ~1 min for a 160 MB run file):
    python paper_plots/ldm_training/export_wandb_history.py <run-<id>.wandb> <out.csv>

Proton LDM, first 78 epochs (2025-11-24 run, W&B id mdpf6j02; the run folder itself is gone):
    ~/latent-diffusion/wandb/run-20251124_011614-mdpf6j02/run-mdpf6j02.wandb
"""
import csv
import json
import math
import sys

from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore


def read_history(path):
    ds = datastore.DataStore()
    ds.open_for_scan(path)
    rows = []
    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = pb.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof('record_type') != 'history':
            continue
        row = {}
        for item in rec.history.item:
            key = item.key or '/'.join(item.nested_key)
            try:
                val = json.loads(item.value_json)
            except ValueError:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue  # media, dicts, strings
            if isinstance(val, float) and not math.isfinite(val):
                continue
            row[key] = val
        if row:
            rows.append(row)
    return rows


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1], sys.argv[2]
    rows = read_history(src)
    keys = sorted({k for r in rows for k in r})
    first = [k for k in ('_step', 'trainer/global_step', 'epoch') if k in keys]
    keys = first + [k for k in keys if k not in first]
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows, {len(keys)} columns -> {out}')
    for k in keys:
        n = sum(k in r for r in rows)
        print(f'  {k}: {n} values')


if __name__ == '__main__':
    main()
