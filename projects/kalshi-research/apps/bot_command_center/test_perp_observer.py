"""Fixture-only coverage of separate perp experiments and retained research."""
import json
import tempfile
import unittest
from pathlib import Path
from datetime import datetime,timezone,timedelta
from unittest.mock import patch
import telemetry
from perp_exports import normalize_evaluation

class PerpObserver(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.now=datetime.now(timezone.utc);self.spec=('perps','Perps','Room','fixture','#ffffff')
        self.run=self.root/'fixture';self.run.mkdir()
        self.patcher=patch.object(telemetry,'RUNS',self.root);self.patcher.start()
    def tearDown(self):self.patcher.stop();self.temp.cleanup()
    def write(self,**extra):
        data=dict(heartbeat=self.now.isoformat(),phase='observing / paper comparisons',live_enabled=False,policy='multi_perp_1x_v1',cycles=7)
        data.update(extra);(self.run/'status.json').write_text(json.dumps(data));return telemetry.read_bot(self.spec,self.now)
    def test_independent_books_positions_and_realized_marks(self):
        b=self.write(books={'momentum':{'cash':'300','realized_net':'-2','net':'9','unrealized':'11','collateral':'15','positions':{'KXBTCPERP':{'quantity':2,'side':-1,'basis':'3','secret':'hidden'}}},'cash_control':{'cash':'300','realized_net':'0','positions':{}}})
        self.assertEqual(b['books']['momentum']['realized_net'],'-2');self.assertEqual(b['books']['momentum']['net'],'9')
        self.assertEqual(b['books']['cash_control']['open_positions'],0);self.assertEqual(b['books']['momentum']['open_positions'],1)
        self.assertEqual(b['positions'][0]['side'],'SHORT');self.assertEqual(b['positions'][0]['arm'],'momentum')
        self.assertNotIn('hidden',json.dumps(b));self.assertNotIn('total_pnl',b)
    def test_explicit_pause_beats_running_phase_and_blocks_progress_copy(self):
        b=self.write(paused=True,decisions=999);self.assertEqual(b['state'],'stopped')
        self.assertNotIn('999',json.dumps(b['updates']))
    def test_perp_attempt_and_close_clocks_keep_the_strategy(self):
        b=self.write(recent_attempts=[{'at':'2026-10-11T12:00:00Z','kind':'entry_attempt','strategy':'momentum','ticker':'KXBTCPERP','filled':0}],recent_trades=[{'closed_at':'2026-10-11T12:05:00Z','strategy':'reversal','ticker':'KXETHPERP','net_before_funding':'-0.50'}])
        self.assertEqual(b['events'][1]['arm'],'momentum');self.assertIsNone(b['events'][1]['net'])
        self.assertEqual(b['events'][0]['at'],'2026-10-11T12:05:00Z');self.assertEqual(b['events'][0]['net'],'-0.50')
    def test_coverage_unknowns_and_error_bodies_do_not_become_clean_inputs(self):
        b=self.write(assets={'KXBTCPERP':{'funding_unknown':True,'input_error':'secret-error','candle_coverage':{'observed':None,'expected':61,'missing':None},'last_entry_reasons':{'momentum':'secret-error'}}})
        text=json.dumps(b['updates']);self.assertIn('funding is unresolved',text);self.assertNotIn('0/61',text)
        self.assertNotIn('secret-error',json.dumps(b));self.assertTrue(b['assets']['KXBTCPERP']['input_error_reported'])
    def test_fee_expiry_and_missing_horizons_are_not_losses(self):
        b=self.write(fee_valid_until=(self.now-timedelta(seconds=1)).isoformat(),missing_horizon=3)
        text=json.dumps(b['updates']);self.assertIn('fee scenario has expired',text);self.assertIn('not counted as losses',text)
    def test_retained_evaluation_never_becomes_a_new_book(self):
        path=self.root/'investigations'/'perp_matched_evaluation_20261011';path.mkdir(parents=True)
        report={'as_of':(self.now-timedelta(hours=1)).isoformat(),'matched_observations':{'same_asset_bucket_and_candle_end':80},'broader_actual':{'momentum':{'window_new_closed':6,'window_closed_net_before_funding':'0.13'}},'original_same_input_counterfactual':{'momentum':{'window_new_closed':1,'window_closed_net_before_funding':'0.10'}},'secret':'hidden'}
        (path/'EVALUATION.json').write_text(json.dumps(report));b=self.write(books={'momentum':{'cash':'300'}})
        self.assertEqual(list(b['books']),['momentum']);self.assertEqual(b['retained_reports'][0]['matched'],80)
        rows=b['retained_reports'][0]['rows'];self.assertTrue(any('Retrospective' in k for k,v in rows))
        update=next(u for u in b['updates'] if u['export']=='evaluation');self.assertIn('Dated matched evaluation',update['text'])
        self.assertNotIn('hidden',json.dumps(b))
    def test_learning_result_time_is_independent_of_fresh_heartbeat(self):
        self.spec=('learning','Learning','Room','fixture','#ffffff')
        b=self.write(as_of=(self.now-timedelta(minutes=10)).isoformat(),comparisons=[{'evidence_hold':True}],observation_count=999)
        self.assertEqual(b['state'],'fresh');self.assertEqual(b['result_age'],600)
        self.assertIn('New results are not confirmed',b['updates'][0]['text']);self.assertNotIn('999',json.dumps(b['updates']))
    def test_matched_calibration_readiness_never_authorizes_promotion(self):
        self.spec=('calibrators','Calibrators','Room','fixture','#ffffff')
        b=self.write(arms={'fresh':{'bank':{'cash':'300'}}},report={'readiness':{'complete_events':40,'test_days':3,'ready':True,'promotion_authorized':False},'pairwise_vs_reference':{'fresh':{'delta_brier':-0.01}}})
        self.assertEqual(b['books']['fresh']['cash'],'300');self.assertTrue(any('delta_brier' in k for k,v in b['books']['fresh']['details']))
        self.assertIn('does not authorize promotion',json.dumps(b['updates']));self.assertIn('Scores are not trading',json.dumps(b['updates']))

if __name__=='__main__':unittest.main()
