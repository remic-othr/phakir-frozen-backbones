"""CLI entry point of the training loop.

    python -m frozen_backbones.train.train --overlay <yaml> [--overlay ...] [--set key=value ...]

GPU selection goes exclusively through `CUDA_VISIBLE_DEVICES`; this script then always uses `cuda:0`
(deliberately no `--device` switch).
"""

from __future__ import annotations

import argparse
import logging
import sys

import torch

from frozen_backbones.config import load_config
from frozen_backbones.train.loop import Trainer


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overlay",
        action="append",
        default=[],
        help="Overlay name or path (repeatable, merged in order).",
    )
    parser.add_argument(
        "--set",
        dest="dotlist",
        action="append",
        default=[],
        help="CLI override key=value (repeatable), e.g. optim.lr=3.16e-4.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    try:
        cfg, run_id, run_dir = load_config(
            overlays=args.overlay, dotlist=args.dotlist, persist=True
        )
    except Exception:
        logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        logging.getLogger(__name__).exception("Loading the config failed.")
        return 1

    logging.basicConfig(
        level=cfg.logging.level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # The scorer's `write_metrics` logs per HD95 pair directly on the root logger (hundreds of lines per eval point).
    # Give the "frozen_backbones" logger the configured level explicitly, then raise the root to WARNING; otherwise our own
    # loggers would inherit WARNING from the root.
    logging.getLogger("frozen_backbones").setLevel(cfg.logging.level)
    logging.getLogger().setLevel(logging.WARNING)
    logger = logging.getLogger(__name__)
    logger.info("run_id=%s", run_id)
    logger.info("Output Dir: %s", run_dir)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("device=%s", device)

    try:
        trainer = Trainer(cfg, run_dir=run_dir, device=device)
        trainer.run()
    except Exception:
        logger.exception("Training aborted (exception).")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
