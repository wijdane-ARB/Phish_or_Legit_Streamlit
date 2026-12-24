import itertools
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Engine, NAMES, normalize, hmm_posteriors, metrics_from_confusion

class TestPhishLegit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_normalization(self):
        self.assertEqual(normalize("Hi! www.example.com x@y.org 123?"), ("hi","!","lienweb","adressemail","nombre","?"))
        self.assertEqual(len(normalize("hi " * 1000)), 128)

    def test_real_neural_weights(self):
        p=self.engine.predict("Please review the attached report before the meeting tomorrow")
        self.assertEqual([q.model for q in p[:4]], list(NAMES[:4]))
        expected=[0.0000,0.0000,0.0031,0.0061]
        np.testing.assert_allclose([q.score for q in p[:4]],expected, atol=0.00006)
        for q in p:
            self.assertAlmostEqual(float(q.weights.sum()),1.,places=6)
            self.assertEqual(len(q.weights),len(q.tokens))
            self.assertTrue(np.isfinite(q.score))
        np.testing.assert_allclose(p[0].weights,np.full(len(p[0].tokens),1/len(p[0].tokens)))
        np.testing.assert_allclose(p[2].weights,np.full(len(p[2].tokens),1/len(p[2].tokens)))

    def test_empty(self):
        with self.assertRaises(ValueError):
            self.engine.predict("    ")

    def test_metrics(self):
        m=metrics_from_confusion(90,0,10,0)
        self.assertAlmostEqual(m["Accuracy"],.9)
        self.assertAlmostEqual(m["BA"],.5)
        self.assertEqual(metrics_from_confusion(5,0,0,0)["BA"],None)
        self.assertAlmostEqual(metrics_from_confusion(19,1,16,4)["BA"],.575)

    def test_hmm_forward_backward_exact(self):
        # Petite chaîne : vérification indépendante par énumération des états.
        obs=np.array([0,1,0])
        start=np.array([.6,.4]);trans=np.array([[.7,.3],[.2,.8]])
        emission=np.array([[.8,.2],[.25,.75]])
        exact=np.zeros((3,2))
        Z=0.
        for path in itertools.product(range(2),repeat=3):
            weight=start[path[0]]*emission[path[0],obs[0]]
            for t in range(1,3):
                weight*=trans[path[t-1],path[t]]*emission[path[t],obs[t]]
            Z+=weight
            for t,k in enumerate(path): exact[t,k]+=weight
        np.testing.assert_allclose(hmm_posteriors(obs,start,trans,emission),exact/Z,atol=1e-7)

if __name__ == "__main__":
    unittest.main()
