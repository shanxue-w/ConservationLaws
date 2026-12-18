"""Evaluate the learned-padding FNO checkpoint via eval_pri_neural.

    python eval_pri_learned_padding.py --allow_tf32 --eval_mode test
    python eval_pri_learned_padding.py --allow_tf32 --n_samples 1 --sample_seed 4 --rollout_steps 40
"""

import sys
from pathlib import Path

import torch

from eval_pri_neural import main


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    checkpoint = root / "checkpoints/euler2d_fno_pri_dt_24_hf_fix_learned_padding.pt"
    saved = torch.load(checkpoint, map_location="cpu", mmap=True)
    if "fno" not in saved["kind"] or saved["args"].get("padding_mode") != "learned":
        raise ValueError("Expected a learned-padding FNO checkpoint.")
    del saved
    sys.argv[1:1] = [
        "--ckpt", str(checkpoint),
        "--ckpt_fno", "", "--share_ref_colorbar",
        "--outdir", str(root / "eval_euler2d_pri_learned_padding_out"),
    ]
    main()
