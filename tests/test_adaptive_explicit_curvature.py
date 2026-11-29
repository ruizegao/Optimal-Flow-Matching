import unittest

import torch

from adaptive_experiments.reference import solve_reference


class ExplicitCurvatureTests(unittest.TestCase):
    def test_certifies_exact_one_with_declared_positive_curvature(self):
        class Potential(torch.nn.Module):
            def forward(self, z):
                return .25 * z.square().sum(dim=1, keepdim=True)
        model = Potential().eval()
        xt = torch.tensor([.2,-.4], dtype=torch.float64)
        result = solve_reference(model,xt,1.,potential_strong_convexity=.5)
        self.assertTrue(result.accepted)
        torch.testing.assert_close(result.z,2*xt,rtol=0,atol=1e-12)
        self.assertFalse(solve_reference(model,xt,1.).accepted)
        with self.assertRaises(ValueError):
            solve_reference(model,xt,1.,potential_strong_convexity=-.5)


if __name__ == "__main__":
    unittest.main()
