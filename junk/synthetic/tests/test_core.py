import unittest
from functools import lru_cache
from dataclasses import replace
import numpy as np
from taxi.model import catalogue, load_config, true_model, offer_field, fit_model, solve_dp
from taxi.simulation import Policy, Observation, simulate


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.c = load_config()
        self.o = catalogue(self.c)

    def test_splits_are_disjoint(self):
        sets = [set(range(*self.c[k])) for k in ('train_seeds','validation_seeds','test_seeds')]
        for i in range(3):
            for j in range(i):
                self.assertFalse(sets[i] & sets[j])

    def test_seed_replay_and_probabilities(self):
        q,p = true_model(self.c,.15,4)
        np.testing.assert_allclose(q[:,0]/q[:,2],4)
        np.testing.assert_allclose(p.sum(-1),1)
        a = offer_field(42,q,p,480)
        np.testing.assert_array_equal(a,offer_field(42,q,p,480))
        self.assertFalse(np.array_equal(a,offer_field(43,q,p,480)))
        for z in range(3):
            self.assertTrue(np.all(self.o.origin[a[:,z][a[:,z]>=0]] == z))

    def test_bellman_against_exhaustive_tree(self):
        # Independent recursion enumerates no-offer and two order outcomes.
        o = replace(self.o, duration=np.ones(27,dtype=int)*2,
                    distance=np.ones(27,dtype=int), reward=np.arange(27,dtype=float)-4)
        q=np.array([[.2,.5,.8]])
        p=np.zeros((1,3,27)); p[:,:,0]=.4; p[:,:,13]=.6
        v=solve_dp(q,p,o,5,3)
        @lru_cache(None)
        def brute(h,l,z):
            if h==0: return 0.
            w=brute(h-1,l,z)
            value=(1-q[0,z])*w
            for oid in [0,13]:
                a=-np.inf
                if h>=o.duration[oid] and l>=o.distance[oid]:
                    a=o.reward[oid]+brute(h-int(o.duration[oid]),l-int(o.distance[oid]),int(o.destination[oid]))
                value+=q[0,z]*p[0,z,oid]*max(a,w)
            return value
        for h in range(6):
            for l in range(4):
                for z in range(3):
                    self.assertAlmostEqual(v[h,l,z],brute(h,l,z),places=10)

    def test_no_demand_and_terminal(self):
        q,p=true_model(self.c,.15,2)
        v=solve_dp(q*0,p,self.o,60,20)
        self.assertTrue(np.all(v==0))
        self.assertTrue(np.all(v[:,0]==0))

    def test_feasibility_and_negative_reward(self):
        policy=Policy('all',self.o)
        oid=0; tau=int(self.o.duration[oid]); d=int(self.o.distance[oid])
        self.assertFalse(policy.accept(Observation(tau-1,d,0,oid)))
        self.assertFalse(policy.accept(Observation(tau,d-1,0,oid)))
        self.assertTrue(policy.accept(Observation(tau,d,0,oid)))
        neg=replace(self.o,reward=-np.ones(27))
        q,p=true_model(self.c,.15,1)
        v=solve_dp(q,p,neg,60,20)
        self.assertTrue(np.all(v==0))
        self.assertFalse(Policy('dp',neg,values=v).accept(Observation(60,20,0,0)))

    def test_accounting_and_trace(self):
        q,p=true_model(self.c,.30,4)
        for name,threshold in [('all',0),('per_minute',20),('per_km',45)]:
            for seed in range(5):
                field=offer_field(seed,q,p,480)
                m,trace=simulate(field,Policy(name,self.o,threshold),trace=True)
                self.assertEqual(m['time_violation'],0)
                self.assertEqual(m['distance_violation'],0)
                self.assertLessEqual(m['distance'],200)
                self.assertEqual(m['waiting_minutes']+m['pickup_minutes']+m['occupied_minutes'],480)
                self.assertAlmostEqual(m['fare']-10*m['distance'],m['reward'])
                self.assertAlmostEqual(trace[-1,0],m['reward'])
                self.assertAlmostEqual(trace[-1,1],m['waiting_minutes'])

    def test_no_orders_and_zero_budget(self):
        field=np.full((60,3),-1,dtype=int)
        m,_=simulate(field,Policy('all',self.o),budget=0)
        self.assertEqual(m['reward'],0)
        self.assertEqual(m['waiting_minutes'],60)

    def test_empty_training_cells_and_pooling(self):
        counts=np.zeros((1,3,27),dtype=int)
        exposures=np.full((1,3),100)
        for alpha in [0,10]:
            q,p=fit_model(counts,exposures,alpha,self.o)
            self.assertTrue(np.all(np.isfinite(p)))
            np.testing.assert_allclose(p.sum(-1),1)
        counts[0,0,0]=20; counts[0,1,13]=30; counts[0,2,26]=10
        q,p=fit_model(counts,exposures,10,self.o,pooled=True)
        np.testing.assert_allclose(q[:,0],q[:,2])
        np.testing.assert_allclose(p[:,0],p[:,2])
        v=solve_dp(q,p,self.o,60,20)
        np.testing.assert_allclose(v[:,:,0],v[:,:,2])

    def test_future_changes_do_not_change_first_decision(self):
        # Policy API has no field/history argument: a counterfactual suffix is inaccessible.
        p=Policy('per_minute',self.o,threshold=10)
        a=np.full((60,3),-1); b=a.copy(); a[0,0]=b[0,0]=0; b[1:]=12
        self.assertEqual(p.accept(Observation(60,200,0,int(a[0,0]))),
                         p.accept(Observation(60,200,0,int(b[0,0]))))


if __name__=='__main__': unittest.main()
