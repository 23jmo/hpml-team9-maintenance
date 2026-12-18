import unittest
import numpy as np
from simulator import BANK, Env, DIM, scenario, scripted

class SimulatorTests(unittest.TestCase):
    def test_replay(self):
        def trace():
            env = Env(scenario('train', 58))
            rows = []
            while not env.done:
                x,r,d,info = env.step(scripted(env.obs()))
                rows.append((x.tobytes(),r,d,info))
            return rows
        self.assertEqual(trace(), trace())

    def test_typed_splits(self):
        banks = [set(sum(sections, [])) for sections in BANK.values()]
        self.assertEqual(sum(map(len,banks)), len(set.union(*banks)))
        self.assertEqual(len(set.union(*banks)), 232)

    def test_mask_unseen_and_ack(self):
        a,b = Env([(0,1),(5,1)]),Env([(2,2),(5,1)])
        self.assertEqual(a.obs().shape,(DIM,))
        np.testing.assert_array_equal(a.obs(), b.obs())
        self.assertTrue((a.obs()[1:37].reshape(12,3)[:,0]==1).all())
        # Two indistinguishable transcripts; the restart repairs only a.
        for action in (1,7,12):
            x,r,_,_ = a.step(action); y,s,_,_ = b.step(action)
            np.testing.assert_array_equal(x,y)
        self.assertNotEqual(r,s)

    def test_dependency_invalidation_and_history(self):
        e = Env([(0,1),(5,2)])
        for a in (2,6,7,8,12): x,_,_,_ = e.step(a)
        self.assertEqual(x[1:37].reshape(12,3)[2].argmax(),0)
        hist = x[37:].reshape(4,31)
        self.assertEqual(list(hist[:,:25].argmax(1)),[6,7,8,12])
        self.assertEqual(list(hist[:,25:].argmax(1)),[2,2,2,4])
        y,*_ = e.step(2)
        self.assertEqual(y[1:37].reshape(12,3)[2].argmax(),1)

    def test_reward_and_termination(self):
        e = Env([(5,2)])
        self.assertAlmostEqual(e.step(40)[1],-0.55)
        self.assertAlmostEqual(e.step(17)[1],-0.20)
        x,r,d,info = e.step(23)
        self.assertAlmostEqual(r,3.45); self.assertTrue(d and info['success'])
        with self.assertRaises(RuntimeError): e.step(1)

    def test_time_limit(self):
        e = Env([(2,1)])
        for t in range(20):
            _,r,d,info = e.step(0)
            self.assertEqual(d,t==19); self.assertFalse(info['success'])
            self.assertEqual(r,-0.05)

    def test_scripted_restores_every_development_combination(self):
        for split in ('train','val'):
            for faults in sum(BANK[split],[]):
                e=Env(faults); x=e.obs()
                while not e.done:
                    x,_,_,info=e.step(scripted(x))
                self.assertTrue(info['success'],faults)

    def test_transitive_cache_and_sibling(self):
        e=Env([(0,1),(1,1)])
        for a in range(6): e.step(a)
        x,*_=e.step(12)
        self.assertEqual(list(x[1:19].reshape(6,3).argmax(1)),[0,2,0,0,0,0])
