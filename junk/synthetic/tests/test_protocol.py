import unittest
import json
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from taxi.validation import summarize_validation
from taxi.hypotheses import aggregate


class ProtocolTests(unittest.TestCase):
    def test_equal_candidates_and_new_splits(self):
        old=json.loads(Path('configs/experiment.json').read_text());new=json.loads(Path('configs/experiment_v2.json').read_text())
        self.assertEqual([len(new[k]) for k in ['threshold_per_minute','threshold_per_km','smoothing_strengths']],[20]*3)
        used=set().union(*(set(range(*old[k])) for k in ['train_seeds','validation_seeds','test_seeds']))
        for k in ['train_seeds','validation_seeds','test_seeds']:
            part=set(range(*new[k]));self.assertFalse(used&part);used |= part
        for k in old:
            if k not in ['version','train_seeds','validation_seeds','test_seeds','smoothing_strengths','bootstrap_seed']:
                self.assertEqual(old[k],new[k],k)

    def test_validation_does_not_require_test(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/'validation_episodes.csv').write_text('split,scenario,method,reward,waiting_share,distance_share,time_violation,distance_violation\nvalidation,x,all,10,.5,.5,0,0\nvalidation,x,all,20,.4,.6,0,0\n')
            s=summarize_validation(p);self.assertEqual(s[0]['reward_mean'],15)
            self.assertFalse((p/'test_episodes.csv').exists())

    def test_cluster_aggregation_preserves_paired_cancellation(self):
        # Opposite differences by scenario cancel for EACH seed, not only in expectation.
        with TemporaryDirectory() as d:
            p=Path(d);(p/'frozen.json').write_text(json.dumps({'config':{'test_seeds':[0,4],'bootstrap_repetitions':200}}))
            with (p/'test_episodes.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['scenario','method','seed','reward'])
                for seed in range(4):
                    for sid,sgn in [('q0.30_r1',1),('q0.30_r2',-1)]:
                        for m in ['dp','per_minute','dp_no_zone']:
                            w.writerow([sid,m,seed,100+sgn*(seed+1) if m=='dp' else 100])
            for r in aggregate(p):
                self.assertEqual(r['difference'],0);self.assertEqual(r['ci_low'],0);self.assertEqual(r['ci_high'],0)

if __name__=='__main__':unittest.main()
