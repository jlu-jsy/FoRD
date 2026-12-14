import unittest

import torch

from models.beam_search import BeamSearch
from objective import focused_terms, training_loss


class FoRDTests(unittest.TestCase):
    def test_union_includes_gold_and_both_competitors(self):
        x = torch.tensor([4., 1., 0., -2.], requires_grad=True)
        y = torch.tensor([1., 3., 0., -1.], requires_grad=True)
        kl, nll, hinge, gap = focused_terms(x, y, torch.tensor(2), 1, 2., .1)
        p, q = [(a[:3] / 2).softmax(0) for a in (x, y)]
        expected = 2 * ((p - q) * (p.log() - q.log())).sum()
        torch.testing.assert_close(kl, expected)
        torch.testing.assert_close(torch.autograd.grad(kl, x)[0],
                                   torch.autograd.grad(expected, x)[0])
        self.assertAlmostEqual(hinge.item(), 1.35, places=5)
        torch.testing.assert_close(-nll + gap / 2, x.log_softmax(0)[2])

    def test_unequal_lengths_and_padding(self):
        cfg = dict(objective='paper', rdrop_mode='focused', label_smoothing=0.,
                   focused_topk=8, focused_temperature=2., focused_margin=.1,
                   focused_first_step_boost=2., focused_topk_weight=1.,
                   focused_gold_weight=1., focused_margin_weight=0.,
                   focused_path_weight=1., focused_path_length_penalty=.6, rdrop_alpha=1.)
        x, y = torch.tensor([0., 0.]), torch.tensor([2., 1.])
        scores = [[x, y], [None, y]]
        labels = [[y, y], [None, y]]
        mask = torch.tensor([[1, 1], [0, 1]])
        actual = training_loss(scores, scores, labels, mask, cfg)
        torch.testing.assert_close(actual, -(4*x.log_softmax(0)[0]+3*y.log_softmax(0)[0])/2)

    def test_beam_and_dedup(self):
        beam = BeamSearch(None, 10, 10, False)
        a = dict(final_smi='C.O', steps=1, log_prob=-1.)
        b = dict(final_smi='O.C', steps=2, log_prob=-1.05)
        self.assertEqual(beam.get_top_k_paths([a, b])[0], b)
        self.assertEqual(beam._dedup_finished_paths([a, b]), [b])
        beam.length_penalty = 0
        self.assertEqual(beam._dedup_finished_paths([a, b]), [a])


if __name__ == '__main__':
    unittest.main()
