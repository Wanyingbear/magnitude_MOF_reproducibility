"""Run with python code/test_magnitude.py. The CIF test also requires pymatgen."""
from pathlib import Path
import unittest
import numpy as np
from magnitude import curve, direct_curve, compute, RADII


class MagnitudeTests(unittest.TestCase):
    def test_closed_balls(self):
        # Equal distances and the two-point formula. The anchor need not be first.
        x = np.array([[3.,0,0],[0,0,0],[-3.,0,0],[10.,0,0]])
        for t in (.01, .25, 1., 4.):
            m, v = curve(x, t, [0,2.99,3,9.99,10])
            np.testing.assert_array_equal(v,[1,1,3,3,4])
            np.testing.assert_allclose(m, direct_curve(x,t,[0,2.99,3,9.99,10]),rtol=1e-12)
            self.assertAlmostEqual(curve(x[:2],t,[3])[0][0],2/(1+np.exp(-3*t)))
            np.testing.assert_allclose(curve(x,t)[0],curve(x[::-1],t)[0],rtol=1e-12)
        np.testing.assert_array_equal(curve(np.zeros((1,3)))[0],np.ones(50))
        with self.assertRaises(ValueError):
            curve(x,0)

    def test_angle(self):
        # Three-point construction in Proposition 4.1.
        for t in (.25, 1.):
            scores = []
            for s in (4.5, 5.5):
                h = np.sqrt(3**2-(s/2)**2)
                x = np.array([[0,0,0],[h,s/2,0],[h,-s/2,0]])
                m = curve(x,t)[0][-1]
                a,b = np.exp(-t*np.array([3,s]))
                self.assertAlmostEqual(m,1+2*(1-a)**2/(1+b-2*a*a))
                scores.append(m)
            self.assertGreater(scores[1],scores[0])

    def test_cif(self):
        from cif_environments import representatives
        groups, anchors = representatives(Path(__file__).resolve().parents[1] / "examples" / "example.cif")
        n,m,v,q = compute(groups,verify=True)
        np.testing.assert_array_equal(n,[1,1,1])
        np.testing.assert_array_equal(anchors,[0,0,0])
        np.testing.assert_array_equal(q[:,0],q[:,1])
        # Oxygen across the unit cell boundary is 1.8 angstroms away.
        np.testing.assert_array_equal(v[:,RADII==2].ravel(),[1,2,2])
        np.testing.assert_array_equal(v[:,RADII==4].ravel(),[2,2,3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
