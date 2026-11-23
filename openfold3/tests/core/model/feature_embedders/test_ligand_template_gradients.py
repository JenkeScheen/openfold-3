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

"""Can a loss gradient reach the ligand-template parameters at all?

This file exists because of a gap in how the Phase-1 gate was run. That gate measured
whether the *pretrained* model's output changes when a ligand template is supplied, and the
answer was no, four times over (TYK2 0.014 A p=0.17, CSF1R +0.006 p=0.32, CHKA +0.013
p=0.083). That result has two completely different explanations and the gate cannot tell them
apart:

  (a) the channel is connected and the pretrained weights have simply never learned to use
      it -- in which case fine-tuning is the right next step and should work;
  (b) the channel is *disconnected* -- masked to zero, detached, or multiplied by something
      that is identically zero on every path -- in which case no amount of fine-tuning would
      ever move it, and a null training result would be indistinguishable from the null we
      already have.

Those demand opposite decisions, and separating them costs one backward pass. It should have
been written before any GPU time was spent, not after. The forward-direction tests in
tests/core/data/pipelines/featurization/test_template_direct.py show that ligand geometry
changes the pair representation; that is necessary but not sufficient, because a change in
the forward activations can still fail to produce a usable gradient at the parameters that
would have to learn.

The parameters that must receive gradient are exactly the ones the ligand-templating change
added or widened:

  aatype_linear_1.weight[:, 32]  the LIG restype column
  aatype_linear_2.weight[:, 32]  ditto
  dgram_short_linear.weight      the short-range distogram channel

Note the asymmetry deliberately asserted below: column 32 must be *exactly* zero when no
ligand token is templated. That is a stronger statement than "the gradient is small" and it
is what proves the column is driven by ligand tokens and nothing else -- so a fine-tune can
move it without disturbing protein templating.
"""

from __future__ import annotations

import warnings

import torch

from openfold3.core.data.pipelines.featurization.template_direct import (
    featurize_direct_template,
)
from openfold3.core.data.resources.residues import TEMPLATE_RESTYPE_LIGAND_INDEX
from openfold3.tests.core.data.pipelines.featurization.test_template_direct import (
    N_TEMPLATES,
    N_TOKENS,
    _atom_array,
    _manifest,
)


def _embedder():
    warnings.filterwarnings("ignore")
    from openfold3.core.model.feature_embedders.template_embedders import (
        TemplatePairEmbedderAllAtom,
    )
    from openfold3.projects.of3_all_atom.project_entry import OF3ProjectEntry

    config = OF3ProjectEntry().get_model_config_with_presets()
    torch.manual_seed(0)
    return TemplatePairEmbedderAllAtom(
        **config.architecture.template.template_pair_embedder
    )


def _batch(manifest_entry: dict) -> dict[str, torch.Tensor]:
    feats = featurize_direct_template(
        atom_array=_atom_array(),
        manifest_entry=manifest_entry,
        n_templates=N_TEMPLATES,
        n_tokens=N_TOKENS,
    )
    batch = {k: v.unsqueeze(0) for k, v in feats.items()}
    asym = torch.ones((1, N_TOKENS), dtype=torch.int32)
    asym[:, 3:] = 2
    batch["asym_id"] = asym
    return batch


def _grads(embedder, batch) -> dict[str, torch.Tensor]:
    """One backward pass from a scalar reduction of the embedded pair features.

    The loss is deliberately just ``.sum()``: any real training loss sits behind the whole
    trunk and diffusion head, and using one here would test those instead of the question
    asked. A sum touches every element of the output, so if a parameter influences the output
    at all it must receive gradient.
    """
    embedder.zero_grad(set_to_none=True)
    out = embedder._embed_feats(batch)
    out.sum().backward()
    return {name: p.grad for name, p in embedder.named_parameters()}


def test_ligand_template_delivers_gradient_to_the_new_parameters():
    """The decisive test: a templated ligand must produce gradient at LIG and dgram_short."""
    embedder = _embedder()
    grads = _grads(embedder, _batch(_manifest()))

    for name in (
        "aatype_linear_1.weight",
        "aatype_linear_2.weight",
        "dgram_short_linear.weight",
    ):
        assert grads[name] is not None, f"{name} received no gradient object at all"
        assert torch.isfinite(grads[name]).all(), f"{name} gradient is not finite"

    lig = TEMPLATE_RESTYPE_LIGAND_INDEX
    for name in ("aatype_linear_1.weight", "aatype_linear_2.weight"):
        col = grads[name][:, lig]
        assert float(col.abs().max()) > 0.0, (
            f"{name} column {lig} (LIG) received exactly zero gradient. The ligand restype "
            "is one-hot encoded but its column is not on any differentiable path, so no "
            "fine-tune could ever teach the model to use it."
        )

    short = grads["dgram_short_linear.weight"]
    assert float(short.abs().max()) > 0.0, (
        "dgram_short_linear received exactly zero gradient. The short-range distogram is "
        "zero-initialised by design, but a zero *weight* must still have a non-zero "
        "gradient -- the input is non-zero. Exactly zero here means the channel is "
        "detached and training cannot move it."
    )


def test_ligand_restype_column_is_untouched_when_no_ligand_is_templated():
    """Column 32 must be driven by ligand tokens and by nothing else.

    Exact zero, not a tolerance. This is what makes the fine-tune safe: moving the LIG column
    cannot perturb protein-only templating, so the no-template and protein-template controls
    stay valid comparators after training.
    """
    embedder = _embedder()
    protein_only = _manifest()
    protein_only["ligand"] = {"Z": {}}
    grads = _grads(embedder, _batch(protein_only))

    lig = TEMPLATE_RESTYPE_LIGAND_INDEX
    for name in ("aatype_linear_1.weight", "aatype_linear_2.weight"):
        col = grads[name][:, lig]
        assert float(col.abs().max()) == 0.0, (
            f"{name} column {lig} received gradient {float(col.abs().max())} with no ligand "
            "templated. The LIG class is leaking into protein-only templating."
        )


def test_short_distogram_gradient_survives_with_only_ligand_tokens_templated():
    """Isolate the ligand's own contribution to the short-range distogram.

    In the full manifest the short channel also sees protein-protein distances, so a non-zero
    gradient there does not prove the *ligand* reached it. Dropping the protein from the
    manifest removes that path: whatever gradient remains is attributable to ligand geometry
    alone. This is the specific signal that has to carry MCS placement, so it is the one
    worth isolating.
    """
    embedder = _embedder()
    ligand_only = _manifest()
    ligand_only["protein"] = {"A": {}}
    grads = _grads(embedder, _batch(ligand_only))

    short = grads["dgram_short_linear.weight"]
    assert float(short.abs().max()) > 0.0, (
        "with only ligand atoms templated the short-range distogram received no gradient, so "
        "intramolecular ligand geometry is not reaching it"
    )
