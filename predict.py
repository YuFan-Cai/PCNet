"""Run inference on one preprocessed SAR window."""

import argparse
from pathlib import Path

import numpy as np
import torch

from pcnet import load_model, prepare, distribution_features


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", required=True, choices=("urban", "siwo"))
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lookup", action="store_true",
                        help="Build the CSEF interpolation table for posterior input")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as sample:
        names = set(sample.files)
        if len(names) != len(sample.files):
            parser.error("Duplicate array names in input NPZ")
        missing = {"pre_db", "post_db", "gsw"} - names
        if missing:
            parser.error("Missing input arrays: " + ", ".join(sorted(missing)))
        if ("csef" in names) == ("params" in names):
            parser.error("Provide exactly one of csef or params")
        if "csef" in names:
            if "kl" not in names:
                parser.error("The csef input requires kl")
            if args.lookup:
                parser.error("--lookup requires params")
            kl, csef = sample["kl"], sample["csef"]
        else:
            from pcnet.csef import CSEFTable
            kl, csef = distribution_features(
                args.dataset, sample["params"], kl=sample.get("kl"),
                table=CSEFTable() if args.lookup else None, device=args.device)
        inputs = prepare(args.dataset, sample["pre_db"], sample["post_db"],
                         kl, csef, sample["gsw"], args.device)
    model = load_model(args.dataset, args.seed, args.device)
    with torch.inference_mode():
        result = model(*inputs)
    arrays = {k: v[0, 0].cpu().numpy() for k, v in result._asdict().items()}
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    main()
