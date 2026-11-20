"""Masks for a static query table: drop the generic slots of rare-token rows and the punctuation slots of special rows.

A credited table gives every token seen in fewer than ``--min-count`` queries a row from the teacher run on
``<s> t </s>`` alone (``tokens_isolated`` in the table's meta). On such a degenerate input the teacher answers with the
same few dims for every token (in the released table ``<s>``, a number piece, ``.``, ``,``, ``</s>``), with weights above
those of the useful slots. The rows are not listed anywhere, so they are found from the table itself:

* anchor rows = token rows with an active slot on the ``<s>`` dim (the teacher never emits it for a real query);
* generic dims = dims active in at least ``--generic-share`` of the anchor rows;
* rare-token rows = token rows with at least ``--min-generic`` active generic dims (an anchor row whose ``<s>`` slot
  was pruned still counts).

Modes: ``iso`` drops the generic slots of the rare-token rows (their other slots stay), ``eos`` drops the slots of the
special-token rows that point at a punctuation or special dim (``</s>`` is in every query, so such a slot is a
constant of every query vector), ``both`` does both, ``count`` only reports. Indices are kept; a dropped slot gets the
value 0 and ``slot_mask`` False, so the folder stays in the format ``static-sparse-query/1``.

    python -m distill.static_mask --model TABLE --mode count
    python -m distill.static_mask --model TABLE --out TABLE-mask-iso --mode iso
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from distill.static_query import StaticSparseQueryEncoder, punct_token_mask, special_token_ids

MODES = ("count", "iso", "eos", "both")


@torch.no_grad()
def find_generic(model: StaticSparseQueryEncoder, anchor_dim: int, generic_share: float = 0.5, min_generic: int = 3) -> tuple[torch.Tensor, torch.Tensor, int]:
    """``(rare_rows bool [rows], generic_dims long [g], anchor_rows)`` read from the active slots of the token rows."""
    active = model.active_slot_mask().clone()
    active[model.base_rows :] = False  # phrase rows are credited from real queries only
    anchor = (active & (model.indices == anchor_dim)).any(dim=1)
    n_anchor = int(anchor.sum())
    rare = torch.zeros(model.rows, dtype=torch.bool, device=model.indices.device)
    if n_anchor == 0:
        return rare, torch.zeros(0, dtype=torch.long, device=model.indices.device), 0
    counts = torch.bincount(model.indices[anchor][active[anchor]], minlength=model.output_dim)
    generic = torch.nonzero(counts >= max(generic_share * n_anchor, 1.0)).flatten()
    is_generic = torch.zeros(model.output_dim, dtype=torch.bool, device=model.indices.device)
    is_generic[generic] = True
    hits = (active & is_generic[model.indices]).sum(dim=1)
    rare = hits >= min(min_generic, max(len(generic), 1))
    return rare, generic, n_anchor


@torch.no_grad()
def mask_table(
    model: StaticSparseQueryEncoder,
    mode: str,
    anchor_dim: int,
    special_rows: list[int],
    junk_dims: torch.Tensor,
    generic_share: float = 0.5,
    min_generic: int = 3,
) -> tuple[StaticSparseQueryEncoder, dict[str, Any]]:
    """The table with the slots of ``mode`` dropped and what was found / dropped.

    ``junk_dims`` is a bool [output_dim] mask of the punctuation and special dims (for the ``eos`` mode)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
    active = model.active_slot_mask()
    rare, generic, n_anchor = find_generic(model, anchor_dim, generic_share, min_generic)
    is_generic = torch.zeros(model.output_dim, dtype=torch.bool, device=model.indices.device)
    is_generic[generic] = True
    drop_iso = active & rare.unsqueeze(1) & is_generic[model.indices]
    special = torch.zeros(model.rows, dtype=torch.bool, device=model.indices.device)
    special[torch.tensor([r for r in special_rows if 0 <= r < model.base_rows], dtype=torch.long, device=model.indices.device)] = True
    drop_eos = active & special.unsqueeze(1) & junk_dims.to(model.indices.device)[model.indices]
    drop = torch.zeros_like(active)
    if mode in ("iso", "both"):
        drop |= drop_iso
    if mode in ("eos", "both"):
        drop |= drop_eos
    info: dict[str, Any] = {
        "mode": mode,
        "rows": model.rows,
        "token_rows": model.base_rows,
        "active_slots": int(active.sum()),
        "tokens_isolated_meta": model.meta.get("tokens_isolated"),
        "anchor_rows": n_anchor,
        "rare_token_rows": int(rare.sum()),
        "generic_dims": [int(d) for d in generic.tolist()],
        "generic_slots_in_rare_rows": int(drop_iso.sum()),
        "junk_slots_in_special_rows": int(drop_eos.sum()),
        "slots_dropped": int(drop.sum()),
        "rows_emptied": int((active.any(dim=1) & ~(active & ~drop).any(dim=1)).sum()),
    }
    values = torch.where(drop, torch.zeros_like(model.values), model.values.detach())
    meta = dict(model.meta, masked={k: info[k] for k in ("mode", "rare_token_rows", "generic_dims", "slots_dropped")})
    return model.with_table(model.indices, values, model.slot_mask & ~drop, meta), info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="static query table folder (format 1)")
    parser.add_argument("--out", type=Path, default=None, help="folder of the masked table (not needed for --mode count)")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--generic-share", type=float, default=0.5)
    parser.add_argument("--min-generic", type=int, default=3)
    args = parser.parse_args(argv)
    if args.mode != "count" and args.out is None:
        parser.error("--out is required unless --mode count")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = StaticSparseQueryEncoder.load(args.model)
    if tokenizer.bos_token_id is None:
        parser.error("the tokenizer has no <s> token: the rare-token rows cannot be found")
    specials = special_token_ids(tokenizer)
    junk = torch.zeros(model.output_dim, dtype=torch.bool)
    punct = torch.from_numpy(punct_token_mask(tokenizer))
    junk[: min(len(punct), model.output_dim)] = punct[: model.output_dim]
    junk[torch.tensor([s for s in specials if s < model.output_dim], dtype=torch.long)] = True
    masked, info = mask_table(model, args.mode, int(tokenizer.bos_token_id), specials, junk, args.generic_share, args.min_generic)
    text_of = {i: t for t, i in tokenizer.get_vocab().items()}
    active = model.active_slot_mask()
    info["generic_dims_text"] = [
        {"dim": d, "token": text_of.get(d, "?"), "rows": int((active[: model.base_rows] & (model.indices[: model.base_rows] == d)).any(dim=1).sum())} for d in info["generic_dims"]
    ]
    info["model"] = str(args.model)
    if args.mode != "count":
        masked.save(args.out, tokenizer)
        info["out"] = str(args.out)
        info["active_slots_after"] = int(masked.active_slot_mask().sum())
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
