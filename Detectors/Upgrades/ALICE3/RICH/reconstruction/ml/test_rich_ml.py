#!/usr/bin/env python3
"""Synthetic ML unit/smoke tests; no ROOT/O2 needed. Real ROOT I/O tested separately."""
import argparse
import json
import sys
from unittest.mock import MagicMock
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import rich_ml as ml
from run_ml_validation import partition

class TestML(unittest.TestCase):
    def setUp(self):
        self.schema=dict(angles=[.5,1.,2.,3.],times=[1.,2.,3.],phi=[0,90,180,270,360],n_aerogel=1.03,n_gas=1.0006,time_sigma_model="combined")
        n=100
        species=np.tile(ml.PDG,20)
        self.d=pd.DataFrame(dict(dataset_id='train',event_id_final=np.repeat(np.arange(20),5),track_label_final=np.tile(np.arange(5),20),track_number_final=5,pdg_id_final=species,has_aerogel=1,has_gas=1,gas_projection_valid=1,momentum_final=5.,momentum_gas_final=5.,eta_of_emission_final=0.1,phi_of_emission_final=0.2,eta_of_emission_gas_final=0.1,phi_of_emission_gas_final=0.2))
        for k in ml.choose_features('aerogelplusgas',self.schema,2,2):
            if k not in self.d: self.d[k]=np.arange(n)%5
        self.m=dict(dataset_id='train',simulation_sha256='train-simulation',feature_sha256='train-features',schema=self.schema)
    def test_features(self):
        a=ml.choose_features('aerogel',self.schema,2,2);g=ml.choose_features('gas',self.schema,2,2);b=ml.choose_features('aerogelplusgas',self.schema,2,2)
        self.assertEqual(len([x for x in a if x.startswith('Nhits_')]),20)
        self.assertEqual(len(g),17);self.assertEqual(len(b),39)
        self.assertIn('Nhits_ElecHyp_2dot0theta_2dot0time_0to90phi_All_hits',b)
        self.assertFalse(any('pdg' in x or 'truth' in x for x in b))
        self.assertEqual(ml.targets(self.d,'aerogelplusgas','aerogel-threshold',1.03).sum(),len(self.d))
        # Legacy azimuth convention, positive and negative pz.
        p=np.array([[1.,0.,.1],[1.,0.,-.1]])
        self.assertTrue(np.allclose(ml.azimuth(np.array([[0.,0.,1.],[0.,0.,-1.]]),p),0))
    def test_timing_and_envelope(self):
        a=argparse.Namespace(time_sigma_model='combined',track_time_resolution_ps=None,aerogel_tracks=None,coarse_xy_cm=100,coarse_z_cm=30,coarse_time_ns=3)
        self.assertAlmostEqual(np.hypot(.1,ml.track_sigma_ns({'trackTimeResolutionPs':'50'},a)),.11180339887498949)
        with self.assertRaisesRegex(ValueError,'Missing track timing'): ml.track_sigma_ns({},a)
        a.track_time_resolution_ps=0.;self.assertEqual(ml.track_sigma_ns({},a),0.)
        a.time_sigma_model='sptr';self.assertEqual(ml.track_sigma_ns({'trackTimeResolutionPs':'50'},a),0.)
        cfg=dict(candidateCoarseXYCm='100',candidateCoarseZCm='50',candidateCoarseTimeNs='3')
        ml.validate_candidate_envelope(cfg,a)
        a.coarse_z_cm=60
        with self.assertRaisesRegex(ValueError,'exceeds stored'): ml.validate_candidate_envelope(cfg,a)
        a.coarse_z_cm=0
        with self.assertRaisesRegex(ValueError,'exceeds stored'): ml.validate_candidate_envelope(cfg,a)
        cfg['candidateCoarseZCm']='0';ml.validate_candidate_envelope(cfg,a)
    def test_event_partition(self):
        self.assertEqual(partition([list(range(20)),list(reversed(range(20)))]),(list(range(10)),list(range(10,20))))
        self.assertEqual(partition([[4,2,1]]),([1],[2,4]))
        with self.assertRaises(ValueError): partition([[0,1],[1,2]])
        with self.assertRaises(ValueError): partition([[0,0]])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'split.json';path.write_text(json.dumps(list(range(10))))
            mock=MagicMock();mock.open.return_value.__enter__.return_value['events']['event_id_final'].array.return_value=np.arange(20)
            with patch.dict(sys.modules,{'uproot':mock}):
                train,ms=ml.restrict_events(self.d,[self.m],['features.root'],path)
                self.assertEqual(len(train),50);self.assertEqual(ms[0]['event_ids'],list(range(10)))
                path.write_text(json.dumps(list(range(10,20))))
                test,ts=ml.restrict_events(self.d,[self.m],['features.root'],path)
                self.assertEqual(len(test),50);ml.check_test_provenance(ms,ts)
                self.assertFalse(set(train.event_id_final)&set(test.event_id_final))
                with self.assertRaisesRegex(ValueError,'overlap'): ml.check_test_provenance(ms,ms)
                with self.assertRaisesRegex(ValueError,'overlap'): ml.check_test_provenance([self.m],ts)
                with self.assertRaisesRegex(ValueError,'overlap'): ml.check_test_provenance(ms,[dict(ts[0],feature_sha256='different')])
                path.write_text('[20]')
                with self.assertRaisesRegex(ValueError,'Unknown'): ml.restrict_events(self.d,[self.m],['features.root'],path)
                path.write_text('[1,1]')
                with self.assertRaisesRegex(ValueError,'unique'): ml.restrict_events(self.d,[self.m],['features.root'],path)
    def test_same_file_train_test(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); model=base/'model';tr=base/'train.json';te=base/'test.json';tr.write_text(json.dumps(list(range(10))));te.write_text(json.dumps(list(range(10,20))))
            a=argparse.Namespace(output=str(model),train=['features'],event_list=str(tr),mode='aerogelplusgas',theta_sigma=2.,time_sigma=2.,legacy_aerogel_kinematics=False,extra_features=[],target_policy='auto',pmax=20.,estimators=2,depth=2,learning_rate=.1,subsample=1.,reg_alpha=.1,reg_lambda=.03,seed=7,jobs=1)
            b=argparse.Namespace(output=str(base/'test'),model=str(model),test=['features'],event_list=str(te),threshold=.5,pmax=10.,pbin=2.,centrality_edges='0,50,100',no_plots=True)
            mock=MagicMock();mock.open.return_value.__enter__.return_value['events']['event_id_final'].array.return_value=np.arange(20)
            with patch.dict(sys.modules,{'uproot':mock}),patch.object(ml,'load_dataset',return_value=(self.d.copy(),[self.m])):
                ml.train(a);ml.test(b)
                pred=pd.read_csv(Path(b.output)/'predictions.csv');self.assertEqual(len(pred),50);self.assertEqual(set(pred.event_id_final),set(range(10,20)))
                self.assertFalse(list(Path(b.output).glob('*.pdf')))
                b.event_list=str(tr);b.output=str(base/'overlap')
                with self.assertRaisesRegex(ValueError,'overlap'):ml.test(b)
    def test_train_and_disjoint_test(self):
        with tempfile.TemporaryDirectory() as td:
            for mode in ('aerogel','gas','aerogelplusgas'):
                model=Path(td)/mode
                a=argparse.Namespace(output=str(model),train=['train'],mode=mode,theta_sigma=2.,time_sigma=2.,legacy_aerogel_kinematics=False,extra_features=[],target_policy='auto',pmax=20.,estimators=2,depth=2,learning_rate=.1,subsample=1.,reg_alpha=.1,reg_lambda=.03,seed=7,jobs=1)
                with patch.object(ml,'load_dataset',return_value=(self.d.copy(),[self.m])): ml.train(a)
                self.assertTrue((model/'Prot.json').exists())
                b=argparse.Namespace(output=str(Path(td)/(mode+'-test')),model=str(model),test=['test'],threshold=.5,pmax=10.,pbin=2.,centrality_edges='0,50,100')
                with patch.object(ml,'load_dataset',return_value=(self.d.copy(),[self.m])):
                    with self.assertRaisesRegex(ValueError,'overlap'): ml.test(b)
                if mode=='aerogelplusgas':
                    data=self.d.copy();data['dataset_id']='test';m=dict(self.m,dataset_id='test',simulation_sha256='test-simulation',feature_sha256='test-features')
                    with patch.object(ml,'load_dataset',return_value=(data,[m])):ml.test(b)
                    self.assertTrue((Path(b.output)/'predictions.csv').exists())
                    self.assertEqual(len(pd.read_csv(Path(b.output)/'predictions.csv')),len(data))
if __name__=='__main__':unittest.main()
