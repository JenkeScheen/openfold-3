# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Direct template features from a pre-resolved coordinate manifest.

What this is for. The ordinary template path discovers templates by sequence search, caches
alignments as residue index maps, and featurises them. That machinery is residue-keyed and
protein-only, which makes it the wrong tool for the question "can this model follow a template
that contains a **ligand**?" -- answering that needs only the ability to *put* ligand
coordinates into the template tensors, not a pipeline for finding them.

So this module takes the coordinates already resolved, as an explicit manifest, and does
nothing but place them. Every decision that needs chemistry -- which reference structure, how
the query protein aligns to it, which query ligand atom corresponds to which reference ligand
atom (an MCS problem, not a sequence-alignment problem) -- is made upstream and arrives here
as plain numbers keyed by identifiers the atom array already carries. That keeps this file
mechanical, and therefore trustworthy: it cannot silently mis-align anything, because it does
no alignment.

Manifest shape, per query::

    {
      "protein": {"<chain_id>": {"<res_id>": {"restype": "LEU",
                                              "pb": [x, y, z],
                                              "n":  [x, y, z],
                                              "ca": [x, y, z],
                                              "c":  [x, y, z]}}},
      "ligand":  {"<chain_id>": {"<atom_name>": [x, y, z]}}
    }

``pb`` is the pseudo-beta position (CB, or CA for glycine) and ``n``/``ca``/``c`` are the
backbone frame. Residues or atoms the manifest omits stay untemplated -- which is how an MCS
expresses itself: only the conserved core is listed, and the varying substituent is absent, so
the model is told the scaffold's pose and left free on the rest.

All templated tokens share one group id, because they all come from one reference structure in
one frame. That is what lets protein-ligand pair geometry survive the template pair mask --
under the old chain-based mask every protein-ligand pair was zeroed, which is precisely why a
ligand template could not have worked no matter how it was featurised.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch

from openfold3.core.data.primitives.structure.tokenization import get_token_starts
from openfold3.core.data.resources.residues import (
    TEMPLATE_RESTYPE_LIGAND_INDEX,
    get_with_unknown_3_to_idx,
)

logger = logging.getLogger(__name__)

# Ligand atoms have no backbone, so their frame mask is zero and the unit-vector channel is
# switched off for them. They still contribute through the distogram channel, which is the
# channel that carries "this atom sits here relative to that pocket residue" -- the signal
# that pins an MCS into a site.
_FRAME_KEYS = ("n", "ca", "c")


class TemplateManifestError(ValueError):
    """Raised when a manifest cannot be applied to the structure it names."""


def load_template_manifest(path: str | Path) -> dict:
    """Read a manifest file. Top-level keys are query names."""
    with open(path) as handle:
        return json.load(handle)


def featurize_direct_template(
    atom_array,
    manifest_entry: dict,
    n_templates: int,
    n_tokens: int,
    *,
    slot: int = 0,
    strict: bool = True,
) -> dict[str, torch.Tensor]:
    """Build the six ``template_*`` tensors by placing manifest coordinates on tokens.

    Args:
        atom_array: the tokenised query structure. Supplies ``token_position``, so the
            manifest never has to guess the token layout.
        manifest_entry: one query's entry, shaped as in the module docstring.
        n_templates: template slot count, to match the configured feature shape.
        n_tokens: padded token count.
        slot: which template slot to fill. Everything else stays empty.
        strict: raise if the manifest names a chain, residue or atom the structure does not
            have. On by default: a manifest that does not fit its structure means the upstream
            mapping was computed against something else, and quietly templating a subset would
            turn that into a weak result rather than an error.

    Returns:
        ``template_restype``, ``template_pseudo_beta_mask``, ``template_backbone_frame_mask``,
        ``template_pseudo_beta_coords``, ``template_frame_atom_coords``, ``template_group_id``.
    """
    if not 0 <= slot < n_templates:
        raise TemplateManifestError(f"slot {slot} outside 0..{n_templates - 1}")

    res_names = np.full((n_templates, n_tokens), "GAP", dtype=np.dtype("U3"))
    pseudo_beta = np.full((n_templates, n_tokens, 3), np.nan, dtype=float)
    frames = np.full((n_templates, n_tokens, 3, 3), np.nan, dtype=float)
    group_ids = np.full((n_templates, n_tokens), -1, dtype=np.int32)
    is_ligand_token = np.zeros((n_templates, n_tokens), dtype=bool)

    token_starts = get_token_starts(atom_array)
    chain_ids = np.asarray(atom_array.chain_id)
    res_ids = np.asarray(atom_array.res_id)
    atom_names = np.asarray(atom_array.atom_name)
    token_positions = np.asarray(atom_array.token_position)

    n_protein, n_ligand = 0, 0
    missing: list[str] = []

    # --- protein: one token per residue, addressed by (chain_id, res_id) ----------------
    protein_spec = manifest_entry.get("protein", {})
    if protein_spec:
        # Token-start atoms only: a residue-level token is represented once.
        start_chain = chain_ids[token_starts]
        start_res = res_ids[token_starts]
        start_tokpos = token_positions[token_starts]
        for chain_id, residues in protein_spec.items():
            in_chain = start_chain == chain_id
            if not in_chain.any():
                missing.append(f"protein chain {chain_id!r}")
                continue
            by_res = {int(r): int(t) for r, t in zip(start_res[in_chain], start_tokpos[in_chain])}
            for res_id_str, spec in residues.items():
                token = by_res.get(int(res_id_str))
                if token is None:
                    missing.append(f"protein {chain_id}/{res_id_str}")
                    continue
                res_names[slot, token] = str(spec.get("restype", "UNK"))[:3]
                if "pb" in spec:
                    pseudo_beta[slot, token] = spec["pb"]
                if all(key in spec for key in _FRAME_KEYS):
                    for axis, key in enumerate(_FRAME_KEYS):
                        frames[slot, token, axis] = spec[key]
                group_ids[slot, token] = 0
                n_protein += 1

    # --- ligand: one token per atom, addressed by (chain_id, atom_name) -----------------
    ligand_spec = manifest_entry.get("ligand", {})
    for chain_id, atoms in ligand_spec.items():
        in_chain = chain_ids == chain_id
        if not in_chain.any():
            missing.append(f"ligand chain {chain_id!r}")
            continue
        names_here = atom_names[in_chain]
        tokpos_here = token_positions[in_chain]
        duplicates = len(names_here) - len(set(map(str, names_here)))
        if duplicates:
            raise TemplateManifestError(
                f"ligand chain {chain_id!r} has {duplicates} repeated atom names, so an "
                "atom-name keyed manifest cannot address it unambiguously"
            )
        by_name = {str(n): int(t) for n, t in zip(names_here, tokpos_here)}
        for atom_name, coord in atoms.items():
            token = by_name.get(str(atom_name))
            if token is None:
                missing.append(f"ligand {chain_id}/{atom_name}")
                continue
            pseudo_beta[slot, token] = coord
            # No frame: leave `frames` NaN so the backbone mask comes out zero.
            group_ids[slot, token] = 0
            is_ligand_token[slot, token] = True
            n_ligand += 1

    if missing:
        message = (
            f"manifest does not fit this structure: {len(missing)} entries unmatched, "
            f"e.g. {missing[:5]}"
        )
        if strict:
            raise TemplateManifestError(message)
        logger.warning(message)

    if n_protein == 0 and n_ligand == 0:
        raise TemplateManifestError(
            "manifest templated no tokens at all; refusing to return an empty template that "
            "would be indistinguishable from running without templates"
        )

    restype = torch.tensor(get_with_unknown_3_to_idx(res_names), dtype=torch.int32)
    # Ligand atoms get the template-only ligand class rather than collapsing to protein UNK,
    # which is the index a CCD code would otherwise map to.
    restype[torch.from_numpy(is_ligand_token)] = TEMPLATE_RESTYPE_LIGAND_INDEX

    logger.info(
        "direct template slot %d: %d protein residues, %d ligand atoms",
        slot,
        n_protein,
        n_ligand,
    )

    return {
        "template_restype": restype,
        "template_pseudo_beta_mask": torch.tensor(
            ~np.isnan(pseudo_beta).any(axis=-1), dtype=torch.float
        ),
        "template_backbone_frame_mask": torch.tensor(
            ~np.isnan(frames).any(axis=(-2, -1)), dtype=torch.float
        ),
        "template_pseudo_beta_coords": torch.nan_to_num(
            torch.tensor(pseudo_beta, dtype=torch.float32), nan=0.0
        ),
        "template_frame_atom_coords": torch.nan_to_num(
            torch.tensor(frames, dtype=torch.float32), nan=0.0
        ),
        "template_group_id": torch.tensor(group_ids, dtype=torch.int32),
    }
