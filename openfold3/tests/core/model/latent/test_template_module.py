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

import pytest
import torch

from openfold3.core.model.latent.template_module import TemplateEmbedderAllAtom
from openfold3.projects.of3_all_atom.project_entry import OF3ProjectEntry
from openfold3.tests.utils.data_utils import random_template_features


def _random_template_batch(
    batch_size: int, n_templ: int, n_token: int
) -> dict[str, torch.Tensor]:
    """Random template features plus two chains, so that inter-chain masking of
    the pair features is exercised."""
    asym_id = torch.ones((batch_size, n_token))
    asym_id[:, n_token // 2 :] = 2.0
    return {
        "token_mask": torch.ones((batch_size, n_token)),
        "asym_id": asym_id,
        **random_template_features(batch_size, n_templ, n_token),
    }


class TestTemplateEmbedderAllAtom:
    @pytest.fixture
    def embedder(self, seeded_rng):
        of3_config = OF3ProjectEntry().get_model_config_with_presets()
        return TemplateEmbedderAllAtom(of3_config.architecture.template).eval()

    @staticmethod
    def _random_pair_inputs(embedder, batch_size, n_token):
        c_in = embedder.config.template_pair_embedder.c_in
        z = torch.randn((batch_size, n_token, n_token, c_in))
        pair_mask = torch.randint(0, 2, size=(batch_size, n_token, n_token)).float()
        return z, pair_mask

    def test_shape(self, embedder):
        batch_size = 2
        n_templ = 3
        n_token = 10

        batch = _random_template_batch(batch_size, n_templ, n_token)
        z, pair_mask = self._random_pair_inputs(embedder, batch_size, n_token)

        t = embedder(batch=batch, z=z, pair_mask=pair_mask, chunk_size=None)

        assert t.shape == z.shape
        assert torch.isfinite(t).all()

    def test_duplicated_templates_match_single_template(self, embedder):
        """Templates are averaged, so a template given twice embeds like once."""
        batch_size = 2
        n_token = 8

        batch_single = _random_template_batch(batch_size, 1, n_token)
        batch_double = {
            k: v.repeat_interleave(2, dim=1) if k.startswith("template_") else v
            for k, v in batch_single.items()
        }
        z, pair_mask = self._random_pair_inputs(embedder, batch_size, n_token)

        with torch.no_grad():
            t_single = embedder(
                batch=batch_single, z=z, pair_mask=pair_mask, chunk_size=None
            )
            t_double = embedder(
                batch=batch_double, z=z, pair_mask=pair_mask, chunk_size=None
            )

        torch.testing.assert_close(t_double, t_single, atol=1e-5, rtol=1e-4)

    def test_group_id_equal_to_asym_id_reproduces_legacy_masking(self, embedder):
        """``template_group_id = asym_id`` must embed bit-for-bit like the old asym mask.

        This is the backward-compatibility proof for replacing the chain mask with a
        template-group mask. It is exact, not approximate: the two code paths should be
        computing the identical product, so any tolerance here would hide a real difference.
        """
        batch_size = 2
        n_templ = 3
        n_token = 10

        legacy = _random_template_batch(batch_size, n_templ, n_token)
        grouped = dict(legacy)
        grouped["template_group_id"] = (
            legacy["asym_id"].to(torch.int32).unsqueeze(1).expand(-1, n_templ, -1).clone()
        )
        z, pair_mask = self._random_pair_inputs(embedder, batch_size, n_token)

        with torch.no_grad():
            t_legacy = embedder(
                batch=legacy, z=z, pair_mask=pair_mask, chunk_size=None
            )
            t_grouped = embedder(
                batch=grouped, z=z, pair_mask=pair_mask, chunk_size=None
            )

        torch.testing.assert_close(t_grouped, t_legacy, atol=0.0, rtol=0.0)

    def test_separate_groups_do_not_exchange_geometry(self, embedder):
        """Geometry of tokens in different groups must not reach the other's pair block.

        Built as a difference test rather than an absolute one: perturb only the second
        group's coordinates and assert the first group's own pair block is untouched. That
        isolates the mask from every other term, including the restype embeddings, which are
        deliberately *not* masked.
        """
        batch_size = 1
        n_templ = 1
        n_token = 10
        half = n_token // 2

        batch = _random_template_batch(batch_size, n_templ, n_token)
        group_id = torch.zeros((batch_size, n_templ, n_token), dtype=torch.int32)
        group_id[:, :, half:] = 1
        batch["template_group_id"] = group_id

        # The perturbation must change distances *within* group 1, not just move it: the
        # distogram is built from pairwise distances and the unit vectors live in each
        # residue's own frame, so both are invariant to a rigid translation of a whole
        # group. A uniform shift would leave every block identical and the test would
        # pass while testing nothing.
        moved = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        generator = torch.Generator().manual_seed(1234)
        moved["template_pseudo_beta_coords"][:, :, half:] += torch.randn(
            moved["template_pseudo_beta_coords"][:, :, half:].shape,
            generator=generator,
        ) * 5.0
        moved["template_frame_atom_coords"][:, :, half:] += torch.randn(
            moved["template_frame_atom_coords"][:, :, half:].shape,
            generator=generator,
        ) * 5.0

        with torch.no_grad():
            a = embedder.template_pair_embedder._embed_feats(batch)
            b = embedder.template_pair_embedder._embed_feats(moved)

        # Group 0's own block saw none of group 1's movement.
        torch.testing.assert_close(
            b[..., :half, :half, :], a[..., :half, :half, :], atol=1e-6, rtol=1e-5
        )
        # Sanity: the perturbation did change group 1's own block, so the test can fail.
        assert not torch.allclose(
            b[..., half:, half:, :], a[..., half:, half:, :], atol=1e-4
        )

    def test_grouped_multimer_template_crosses_chains(self, embedder):
        """Two chains in one template group DO exchange geometry — the point of the change.

        Same perturbation as above, but now both halves share a group id while still being
        different chains. The first half's pair block must now respond, which is precisely
        what the legacy ``asym_id`` mask made impossible.
        """
        batch_size = 1
        n_templ = 1
        n_token = 10
        half = n_token // 2

        batch = _random_template_batch(batch_size, n_templ, n_token)
        assert not torch.equal(
            batch["asym_id"][:, :half], batch["asym_id"][:, half:]
        ), "fixture must have two distinct chains for this test to mean anything"
        batch["template_group_id"] = torch.zeros(
            (batch_size, n_templ, n_token), dtype=torch.int32
        )

        # Same reasoning as above: perturb intra-group distances, not the group's position.
        moved = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        generator = torch.Generator().manual_seed(4321)
        moved["template_pseudo_beta_coords"][:, :, half:] += torch.randn(
            moved["template_pseudo_beta_coords"][:, :, half:].shape,
            generator=generator,
        ) * 5.0

        with torch.no_grad():
            a = embedder.template_pair_embedder._embed_feats(batch)
            b = embedder.template_pair_embedder._embed_feats(moved)

        cross_a = a[..., :half, half:, :]
        cross_b = b[..., :half, half:, :]
        assert not torch.allclose(cross_a, cross_b, atol=1e-4), (
            "cross-chain block did not respond to the other chain's coordinates, so the "
            "group mask is not letting multimer template geometry through"
        )

    def test_group_id_minus_one_masks_the_token(self, embedder):
        """``-1`` means "no template here" and must mask even against other ``-1`` tokens.

        Without the ``>= 0`` guard, two untemplated tokens would compare equal and be
        treated as co-templated — feeding the model the distance between two coordinates
        that are both just zero-filled padding.
        """
        batch_size = 1
        n_templ = 1
        n_token = 8

        batch = _random_template_batch(batch_size, n_templ, n_token)
        batch["template_group_id"] = torch.full(
            (batch_size, n_templ, n_token), -1, dtype=torch.int32
        )
        mask = embedder.template_pair_embedder._template_pair_mask(batch)
        assert not mask.any(), "all-untemplated batch produced a non-empty pair mask"

    def test_offload_path_slices_group_id(self, embedder):
        """The per-template offload path must agree with the batched path.

        ``_forward_offload`` slices every ``template_``-prefixed tensor on the template
        axis, so a new per-template feature is only correct if it is named and shaped to
        satisfy that. If ``template_group_id`` were shaped differently, the offload path
        would slice the wrong axis and mask the wrong pairs -- and it would do so silently,
        because offloading is an inference-time memory setting that no other test enables.
        """
        batch_size = 1
        n_templ = 3
        n_token = 10
        half = n_token // 2

        batch = _random_template_batch(batch_size, n_templ, n_token)
        group_id = torch.zeros((batch_size, n_templ, n_token), dtype=torch.int32)
        group_id[:, :, half:] = 1
        # Give one slot no template at all, so the -1 path is exercised under offloading.
        group_id[:, 2, :] = -1
        batch["template_group_id"] = group_id

        z, pair_mask = self._random_pair_inputs(embedder, batch_size, n_token)

        with torch.no_grad():
            batched = embedder(
                batch=batch, z=z, pair_mask=pair_mask, offload_inference=False
            )
            offloaded = embedder(
                batch=batch, z=z, pair_mask=pair_mask, offload_inference=True
            )

        torch.testing.assert_close(offloaded, batched, atol=1e-5, rtol=1e-4)

    def test_token_permutation_equivariance(self, embedder):
        """Permuting tokens in every input permutes both token axes of the output.

        The distogram and unit-vector features are built from coordinates inside
        the embedder, so this checks they are computed consistently per token pair.
        """
        batch_size = 2
        n_templ = 2
        n_token = 8

        batch = _random_template_batch(batch_size, n_templ, n_token)
        z, pair_mask = self._random_pair_inputs(embedder, batch_size, n_token)
        perm = torch.randperm(n_token)

        batch_perm = {
            k: v[:, :, perm] if k.startswith("template_") else v[:, perm]
            for k, v in batch.items()
        }
        z_perm = z[:, perm][:, :, perm]
        pair_mask_perm = pair_mask[:, perm][:, :, perm]

        with torch.no_grad():
            t = embedder(batch=batch, z=z, pair_mask=pair_mask, chunk_size=None)
            t_perm = embedder(
                batch=batch_perm, z=z_perm, pair_mask=pair_mask_perm, chunk_size=None
            )

        torch.testing.assert_close(t_perm, t[:, perm][:, :, perm], atol=1e-5, rtol=1e-4)


class TestShortRangeDistogram:
    """The finer parallel distogram: provably inert at init, and provably finer.

    It exists because a ligand atom has no backbone frame, so the unit-vector channel is masked
    off for every pair involving one and the distogram carries the ligand template's entire
    signal -- at 1.25 A bins with only six below 10 A.
    """

    @staticmethod
    def _conf():
        from openfold3.projects.of3_all_atom.project_entry import OF3ProjectEntry

        return OF3ProjectEntry().get_model_config_with_presets()

    def _batch(self, batch_size=1, n_templ=1, n_token=8, scale=6.0, seed=0):
        gen = torch.Generator().manual_seed(seed)
        return {
            "asym_id": torch.ones((batch_size, n_token), dtype=torch.int32),
            "template_group_id": torch.zeros((batch_size, n_templ, n_token), dtype=torch.int32),
            "template_restype": torch.randint(
                0, 20, (batch_size, n_templ, n_token), generator=gen
            ).int(),
            "template_pseudo_beta_mask": torch.ones((batch_size, n_templ, n_token)),
            "template_backbone_frame_mask": torch.ones((batch_size, n_templ, n_token)),
            "template_pseudo_beta_coords": torch.randn(
                (batch_size, n_templ, n_token, 3), generator=gen
            ) * scale,
            "template_frame_atom_coords": torch.randn(
                (batch_size, n_templ, n_token, 3, 3), generator=gen
            ) * scale,
        }

    def test_enabled_channel_is_initialised_to_exactly_zero(self):
        from openfold3.core.model.feature_embedders.template_embedders import (
            TemplatePairEmbedderAllAtom,
        )

        kwargs = dict(self._conf().architecture.template.template_pair_embedder)
        assert kwargs.get("distogram_short") is not None, "config should enable it by default"
        emb = TemplatePairEmbedderAllAtom(**kwargs)
        w = emb.dgram_short_linear.weight
        assert w.shape == (kwargs["c_out"], kwargs["distogram_short"].n_bins)
        assert w.abs().max().item() == 0.0
        assert emb.dgram_short_linear.bias is None

    def test_enabling_it_changes_nothing_until_trained(self):
        """A model with the channel must be bit-for-bit identical to one without.

        This is what lets any later behaviour change be attributed to the channel rather than
        to its introduction -- the same property the restype widening was held to.
        """
        from openfold3.core.model.feature_embedders.template_embedders import (
            TemplatePairEmbedderAllAtom,
        )

        kwargs = dict(self._conf().architecture.template.template_pair_embedder)
        without = {k: v for k, v in kwargs.items() if k != "distogram_short"}

        torch.manual_seed(3)
        a = TemplatePairEmbedderAllAtom(**without).eval()
        torch.manual_seed(3)
        b = TemplatePairEmbedderAllAtom(**kwargs).eval()
        # Share every pretrained-equivalent weight; only the new zero layer is extra.
        missing = b.load_state_dict(a.state_dict(), strict=False)
        assert set(missing.missing_keys) == {"dgram_short_linear.weight"}
        assert not missing.unexpected_keys

        batch = self._batch()
        with torch.no_grad():
            out_a = a._embed_feats(batch)
            out_b = b._embed_feats(batch)
        torch.testing.assert_close(out_b, out_a, atol=0.0, rtol=0.0)

    def test_short_channel_resolves_distances_the_coarse_one_cannot(self):
        """The point of the channel: sub-angstrom moves must change its bins.

        Two tokens 5.0 A apart vs 5.4 A apart fall in the SAME coarse bin (1.25 A wide) but
        different fine bins (0.30 A). Without this, a template could not express the difference
        at all, however well trained.
        """
        from openfold3.core.model.feature_embedders.template_embedders import (
            dgram_from_positions,
        )

        conf = self._conf().architecture.template.template_pair_embedder
        near = torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]])
        far = torch.tensor([[[0.0, 0.0, 0.0], [5.4, 0.0, 0.0]]])

        coarse_n = dgram_from_positions(near, conf.distogram.min_bin,
                                        conf.distogram.max_bin, conf.distogram.n_bins)
        coarse_f = dgram_from_positions(far, conf.distogram.min_bin,
                                        conf.distogram.max_bin, conf.distogram.n_bins)
        fine_n = dgram_from_positions(near, conf.distogram_short.min_bin,
                                       conf.distogram_short.max_bin,
                                       conf.distogram_short.n_bins)
        fine_f = dgram_from_positions(far, conf.distogram_short.min_bin,
                                       conf.distogram_short.max_bin,
                                       conf.distogram_short.n_bins)

        assert torch.equal(coarse_n, coarse_f), (
            "a 0.4 A move should be invisible to the 1.25 A distogram; if this fails the "
            "premise for adding a finer channel is wrong"
        )
        assert not torch.equal(fine_n, fine_f), "the 0.30 A channel must resolve a 0.4 A move"

    def test_short_channel_covers_intramolecular_ligand_distances(self):
        """A bonded ligand pair at ~1.4 A must land in a bin, not fall off the bottom.

        The coarse distogram starts at 3.25 A, so every bonded and 1-3 distance in a ligand is
        off-scale for it -- the template cannot convey the conformer at all through that channel.
        """
        from openfold3.core.model.feature_embedders.template_embedders import (
            dgram_from_positions,
        )

        conf = self._conf().architecture.template.template_pair_embedder
        bonded = torch.tensor([[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]])
        coarse = dgram_from_positions(bonded, conf.distogram.min_bin,
                                      conf.distogram.max_bin, conf.distogram.n_bins)
        fine = dgram_from_positions(bonded, conf.distogram_short.min_bin,
                                    conf.distogram_short.max_bin,
                                    conf.distogram_short.n_bins)
        # off-diagonal entry only
        assert coarse[0, 0, 1].sum() == 0.0, "1.4 A is off-scale for the coarse distogram"
        assert fine[0, 0, 1].sum() == 1.0, "1.4 A must occupy exactly one fine bin"
