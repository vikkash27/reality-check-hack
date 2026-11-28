import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "requires the portable encoder environment",
)
class AttentionTest(unittest.TestCase):
    def test_neighbourhood_matches_dense_mask_at_edges_and_tile_boundaries(self):
        import torch
        from training.public_washer_correction.portable import attention2d

        generator = torch.Generator().manual_seed(19)
        q, k, v = [torch.randn((1, 10, 6, 2, 8), generator=generator) for _ in range(3)]
        actual = attention2d(q, k, v, (5, 5))
        points = [(r, c) for r in range(10) for c in range(6)]
        mask = torch.zeros(60, 60, dtype=torch.bool)
        for i, (r, c) in enumerate(points):
            top, left = max(0, min(5, r - 2)), max(0, min(1, c - 2))
            for j, (y, x) in enumerate(points):
                mask[i, j] = top <= y < top + 5 and left <= x < left + 5
        query, key, value = [a.reshape(1, 60, 2, 8).transpose(1, 2) for a in (q, k, v)]
        expected = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )
        torch.testing.assert_close(
            actual, expected.transpose(1, 2).reshape_as(actual), rtol=1e-5, atol=1e-6
        )
