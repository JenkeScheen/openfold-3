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
"""Direct template featurisation: do ligand atoms actually receive template coordinates?

The claim under test is narrow and checkable: a ligand atom named in the manifest ends up
with its coordinate in ``template_pseudo_beta_coords`` at its own token, a zero backbone
frame mask, the ligand restype class, and a group id that lets it pair with the protein.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray

from openfold3.core.data.pipelines.featurization.template_direct import (
    TemplateManifestError,
    featurize_direct_template,
)
from openfold3.core.data.resources.residues import (
    TEMPLATE_RESTYPE_LIGAND_INDEX,
    MoleculeType,
    RESTYPE_INDEX_3,
)

N_TEMPLATES = 2
N_TOKENS = 8

# Three protein residues (4 backbone-ish atoms each) then three ligand atoms. The protein
# residues are residue-level tokens; the ligand atoms are one token each, as OF3 tokenises
# non-polymers.
_PROTEIN_RESIDUES = [("ALA", 1), ("LEU", 2), ("GLY", 3)]
_PROTEIN_ATOMS = ["N", "CA", "C", "CB"]
_LIGAND_ATOMS = ["C1", "N2", "O3"]


def _atom_array() -> AtomArray:
    records = []
    token_id = 0
    for res_name, res_id in _PROTEIN_RESIDUES:
        for atom_name in _PROTEIN_ATOMS:
            records.append(("A", res_id, res_name, atom_name, MoleculeType.PROTEIN, token_id))
        token_id += 1
    for index, atom_name in enumerate(_LIGAND_ATOMS):
        records.append(("Z", 1, "LIG", atom_name, MoleculeType.LIGAND, token_id))
        token_id += 1

    array = AtomArray(len(records))
    array.coord = np.zeros((len(records), 3), dtype=np.float32)
    array.chain_id = np.array([r[0] for r in records])
    array.res_id = np.array([r[1] for r in records])
    array.res_name = np.array([r[2] for r in records])
    array.atom_name = np.array([r[3] for r in records])
    array.set_annotation(
        "molecule_type_id", np.array([int(r[4]) for r in records], dtype=np.int32)
    )
    array.set_annotation("token_id", np.array([r[5] for r in records], dtype=np.int32))
    array.set_annotation("token_position", np.array([r[5] for r in records], dtype=np.int32))
    array.set_annotation(
        "is_atomized",
        np.array([r[4] == MoleculeType.LIGAND for r in records], dtype=bool),
    )
    array.set_annotation(
        "token_center_atom",
        np.array([r[3] == "CA" or r[4] == MoleculeType.LIGAND for r in records], dtype=bool),
    )
    return array


_LIGAND_COORDS = {"C1": [1.0, 2.0, 3.0], "N2": [4.0, 5.0, 6.0]}  # O3 deliberately absent


def _manifest() -> dict:
    return {
        "protein": {
            "A": {
                "1": {"restype": "ALA", "pb": [0.0, 0.0, 1.0], "n": [0, 0, 0],
                      "ca": [1, 0, 0], "c": [2, 0, 0]},
                "2": {"restype": "LEU", "pb": [0.0, 0.0, 2.0], "n": [0, 1, 0],
                      "ca": [1, 1, 0], "c": [2, 1, 0]},
            }
        },
        "ligand": {"Z": dict(_LIGAND_COORDS)},
    }


@pytest.fixture
def features():
    return featurize_direct_template(
        atom_array=_atom_array(),
        manifest_entry=_manifest(),
        n_templates=N_TEMPLATES,
        n_tokens=N_TOKENS,
    )


def test_shapes_match_the_declared_feature_spec(features):
    assert features["template_restype"].shape == (N_TEMPLATES, N_TOKENS)
    assert features["template_group_id"].shape == (N_TEMPLATES, N_TOKENS)
    assert features["template_pseudo_beta_coords"].shape == (N_TEMPLATES, N_TOKENS, 3)
    assert features["template_frame_atom_coords"].shape == (N_TEMPLATES, N_TOKENS, 3, 3)


def test_ligand_atoms_receive_their_own_coordinates(features):
    """The core claim. Token 3 is ligand atom C1, token 4 is N2."""
    coords = features["template_pseudo_beta_coords"]
    torch.testing.assert_close(
        coords[0, 3], torch.tensor(_LIGAND_COORDS["C1"], dtype=torch.float32)
    )
    torch.testing.assert_close(
        coords[0, 4], torch.tensor(_LIGAND_COORDS["N2"], dtype=torch.float32)
    )
    assert features["template_pseudo_beta_mask"][0, 3] == 1.0
    assert features["template_pseudo_beta_mask"][0, 4] == 1.0


def test_ligand_atoms_have_no_backbone_frame(features):
    """A ligand atom has no N/CA/C, so its frame mask must be zero.

    If it were 1, the unit-vector channel would be computed from zero-filled coordinates and
    feed the model a frame that does not exist.
    """
    assert features["template_backbone_frame_mask"][0, 3] == 0.0
    assert features["template_backbone_frame_mask"][0, 4] == 0.0
    # The protein residues that were templated DO have one.
    assert features["template_backbone_frame_mask"][0, 0] == 1.0
    assert features["template_backbone_frame_mask"][0, 1] == 1.0


def test_ligand_restype_is_the_ligand_class_not_protein_unk(features):
    """Ligand atoms must not collapse to UNK, which is also an unknown amino acid."""
    restype = features["template_restype"]
    assert int(restype[0, 3]) == TEMPLATE_RESTYPE_LIGAND_INDEX
    assert int(restype[0, 4]) == TEMPLATE_RESTYPE_LIGAND_INDEX
    assert TEMPLATE_RESTYPE_LIGAND_INDEX != RESTYPE_INDEX_3["UNK"]
    assert int(restype[0, 0]) == RESTYPE_INDEX_3["ALA"]
    assert int(restype[0, 1]) == RESTYPE_INDEX_3["LEU"]


def test_protein_and_ligand_share_a_group_so_their_pairs_survive(features):
    """Both must carry the same group id, or the pair mask zeroes every protein-ligand pair.

    This is the whole reason a ligand template can work at all now: under the previous
    chain-based mask these pairs were unconditionally zero.
    """
    group = features["template_group_id"][0]
    assert int(group[0]) == int(group[3]) >= 0
    assert int(group[1]) == int(group[4]) >= 0


def test_untemplated_tokens_are_marked_absent(features):
    """Residue 3, ligand atom O3 and the padding token are all untemplated."""
    group = features["template_group_id"][0]
    assert int(group[2]) == -1, "protein residue absent from the manifest"
    assert int(group[5]) == -1, "ligand atom O3 absent from the manifest (the MCS case)"
    assert int(group[6]) == -1 and int(group[7]) == -1, "padding"
    masks = features["template_pseudo_beta_mask"][0]
    assert masks[2] == 0.0 and masks[5] == 0.0


def test_unused_slots_are_entirely_empty(features):
    """Slot 1 was not written, so nothing in it may be templated."""
    assert (features["template_group_id"][1] == -1).all()
    assert (features["template_pseudo_beta_mask"][1] == 0.0).all()


def test_manifest_that_does_not_fit_raises(features):
    """A manifest naming an absent residue is an upstream mapping error, not a weak template."""
    bad = _manifest()
    bad["protein"]["A"]["999"] = {"restype": "VAL", "pb": [0, 0, 0]}
    with pytest.raises(TemplateManifestError, match="does not fit"):
        featurize_direct_template(
            atom_array=_atom_array(),
            manifest_entry=bad,
            n_templates=N_TEMPLATES,
            n_tokens=N_TOKENS,
        )


def test_empty_manifest_raises_rather_than_silently_doing_nothing():
    """An all-empty template is indistinguishable from no template; that must not pass."""
    with pytest.raises(TemplateManifestError, match="templated no tokens"):
        featurize_direct_template(
            atom_array=_atom_array(),
            manifest_entry={"protein": {}, "ligand": {}},
            n_templates=N_TEMPLATES,
            n_tokens=N_TOKENS,
        )


def test_ligand_template_reaches_the_model_pair_representation():
    """End-to-end: does a ligand template actually change the protein-ligand pair block?

    This is the check that had to pass before spending any GPU time. Everything else in this
    file verifies that the tensors are *shaped* right; this verifies the signal is not
    discarded on the way into the model. It runs the real ``TemplatePairEmbedderAllAtom`` on
    two manifests that differ only in whether the ligand atoms are templated, and asserts the
    protein-ligand cross block responds.

    Under the previous chain-based pair mask this test could not have passed at any
    featurisation: protein and ligand are different chains, so every protein-ligand pair was
    multiplied by zero.
    """
    import warnings

    warnings.filterwarnings("ignore")
    from openfold3.core.model.feature_embedders.template_embedders import (
        TemplatePairEmbedderAllAtom,
    )
    from openfold3.projects.of3_all_atom.project_entry import OF3ProjectEntry

    config = OF3ProjectEntry().get_model_config_with_presets()
    torch.manual_seed(0)
    embedder = TemplatePairEmbedderAllAtom(
        **config.architecture.template.template_pair_embedder
    ).eval()

    protein_only = _manifest()
    protein_only["ligand"] = {"Z": {}}
    with_ligand = _manifest()

    def embed(manifest_entry):
        feats = featurize_direct_template(
            atom_array=_atom_array(),
            manifest_entry=manifest_entry,
            n_templates=N_TEMPLATES,
            n_tokens=N_TOKENS,
        )
        batch = {k: v.unsqueeze(0) for k, v in feats.items()}
        # asym_id is still required by the legacy fallback path; supply a real two-chain
        # split so that a regression to chain-based masking would be caught here too.
        asym = torch.ones((1, N_TOKENS), dtype=torch.int32)
        asym[:, 3:] = 2
        batch["asym_id"] = asym
        with torch.no_grad():
            return embedder._embed_feats(batch)

    a = embed(protein_only)
    b = embed(with_ligand)

    # Protein tokens are 0..2, ligand tokens are 3..5. C1 and N2 (tokens 3, 4) are templated.
    cross_a = a[:, 0, 0:2, 3:5, :]
    cross_b = b[:, 0, 0:2, 3:5, :]
    assert not torch.allclose(cross_a, cross_b, atol=1e-5), (
        "the protein-ligand pair block did not respond to the ligand template, so the "
        "ligand geometry is being discarded before it reaches the model"
    )

    # And the ligand-ligand block must respond too: C1-N2 is a real templated distance.
    assert not torch.allclose(a[:, 0, 3:5, 3:5, :], b[:, 0, 3:5, 3:5, :], atol=1e-5)

    # The untemplated ligand atom O3 (token 5) must stay inert in both.
    torch.testing.assert_close(
        b[:, 0, 0:2, 5, :], a[:, 0, 0:2, 5, :], atol=1e-6, rtol=1e-5
    )
