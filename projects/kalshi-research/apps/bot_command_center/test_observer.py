"""Boundary checks using only disposable fixtures, never bot runtime/ledger access."""
import json
import hashlib
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch
import telemetry

class ObserverBoundary(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.spec=('fixture','Fixture','Room','fixture','#ffffff');self.now=datetime.now(timezone.utc)
        self.run=self.root/'fixture';self.run.mkdir();self.path=self.run/'status.json'
        self.patcher=patch.object(telemetry,'RUNS',self.root);self.patcher.start()
    def tearDown(self):self.patcher.stop();self.temp.cleanup()
    def write(self,**extra):
        s={'heartbeat':self.now.isoformat(),'phase':'running','live_enabled':False,'cycles':5};s.update(extra);self.path.write_text(json.dumps(s),encoding='utf-8')
    def read(self):return telemetry.read_bot(self.spec,self.now)
    def test_reads_do_not_modify_source_or_create_files(self):
        self.write(books={'first':{'cash':'100','net':'-5'},'control':{'cash':'300','net':'2'}})
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.run.iterdir()}
        for _ in range(5):self.read()
        after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.run.iterdir()}
        self.assertEqual(before,after)
    def test_books_remain_independent_and_no_secret_fields_exported(self):
        self.write(books={'first':{'cash':'100','net':'-5','secret':'do-not-export'},'control':{'cash':'300','net':'2'}},api_key='do-not-export',feed={'url':'secret'})
        b=self.read();self.assertEqual(b['books']['first']['cash'],'100');self.assertEqual(b['books']['control']['cash'],'300');self.assertNotIn('do-not-export',json.dumps(b));self.assertNotIn('total_pnl',b)
    def test_missing_and_malformed_are_unavailable(self):
        self.assertEqual(self.read()['state'],'unavailable');self.path.write_text('{',encoding='utf-8');self.assertEqual(self.read()['state'],'unavailable')
    def test_old_heartbeat_is_stale_even_when_phase_running(self):
        self.write(heartbeat=(self.now-timedelta(seconds=121)).isoformat());self.assertEqual(self.read()['state'],'stale')
    def test_error_precedes_fresh_and_closed_exchange_waits(self):
        self.write(error='problem');self.assertEqual(self.read()['state'],'error')
        self.write(waiting={'reason':'exchange_closed'});b=self.read();self.assertEqual(b['state'],'waiting');self.assertEqual(b['phase'],'exchange_closed')
    def test_absent_or_future_heartbeat_never_reports_fresh(self):
        self.write(heartbeat=None);self.assertEqual(self.read()['state'],'unknown')
        self.write(heartbeat=(self.now+timedelta(seconds=20)).isoformat());self.assertEqual(self.read()['state'],'unknown')
    def test_paper_mode_requires_explicit_false(self):
        self.write(live_enabled=None);self.assertFalse(self.read()['paper'])
        self.write(live_enabled=True);self.assertFalse(self.read()['paper'])
    def test_bounded_excerpts_and_no_invented_events(self):
        self.write(decisions=38,positions=[{'ticker':'fixture','quantity':2}]*100)
        b=self.read();self.assertEqual(b['events'],[]);self.assertEqual(len(b['positions']),20)
    def test_nested_comparison_banks_and_positions_remain_separate(self):
        self.write(arms={'fresh':{'bank':{'cash':'123','realized_net_pnl':'-8'},'positions':[{'ticker':'A','quantity':2}]},'control':{'bank':{'cash':'300','realized_net_pnl':'4'},'positions':[{'ticker':'B','quantity':1}]}})
        b=self.read();self.assertEqual(b['books']['fresh']['cash'],'123');self.assertEqual(b['books']['control']['realized_net_pnl'],'4')
        self.assertEqual([v['arm'] for v in b['positions']],['fresh','control'])
    def test_timing_study_null_net_and_missing_probes_are_not_zero_profit(self):
        self.spec=('timing','Timing','Room','fixture','#ffffff')
        self.write(money_authority=False,report={'slots':{'10':{'forecasts':6,'priced_events':2}},'scenarios':{'10:1:0.5':{'after_cost_net':None,'missing_probes':3,'observed_no_fills':0}}})
        b=self.read();self.assertEqual(b['kind'],'diagnostic');self.assertEqual(b['books']['scenarios / 10:1:0.5']['after_cost_net'],None)
        self.assertEqual(b['books']['scenarios / 10:1:0.5']['missing_probes'],3);self.assertNotIn('cash',b['books']['slots / 10'])
    def test_reference_limits_exclude_old_positions_and_authorization_payload(self):
        self.write(books={'hold':{'cash':'90'}},reference={'classification':'losing reference; not profit-qualified','policy':{'event_cost_cap':'1.00','net_loss_cap':'50.00','max_clusters':250,'old_positions':['secret-id'],'authorization':'do-not-export','clusters':['event-1']},'reserved_by_arm':{'hold':'0.75','unrelated':'secret-reserve'}})
        b=self.read();self.assertEqual(b['reference']['observed_clusters'],1);self.assertEqual(b['reference']['reserved_by_arm'],{'hold':'0.75'})
        self.assertNotIn('secret-',json.dumps(b));self.assertNotIn('do-not-export',json.dumps(b))
    def test_cross_strike_nested_live_flag_is_explicit_and_top_level_wins(self):
        self.spec=('cross','Cross','Room','fixture','#ffffff')
        self.write(policy={'live_enabled':False,'money_authority':False,'paper_entries_authorized':False})
        data=json.loads(self.path.read_text());data.pop('live_enabled');self.path.write_text(json.dumps(data))
        b=self.read();self.assertTrue(b['paper']);self.assertEqual(b['kind'],'observer');self.assertEqual(b['books'],{})
        self.write(live_enabled=True,policy={'live_enabled':False});self.assertFalse(self.read()['paper'])
    def test_supervision_flags_do_not_become_trade_results(self):
        self.spec=('supervisor','Supervisor','Room','fixture','#ffffff')
        self.write(lanes=[{'run':'/synthetic/exports/retired','intentional_stop':True,'identity_matches':False,'economic_progress_stalled':False,'secret':'do-not-export'}])
        b=self.read();self.assertEqual(b['kind'],'supervisor');self.assertEqual(b['books']['retired']['details'][0],('intentional_stop','True'));self.assertNotIn('cash',b['books']['retired']);self.assertNotIn('do-not-export',json.dumps(b))
    def test_learning_candidate_flags_and_families_are_separate(self):
        self.spec=('learning','Learning','Room','fixture','#ffffff')
        self.write(comparisons=[{'model_id':'candidate','family':'BTC','test_events':12,'evidence_hold':True,'review_ready':False,'after_cost_selection':{'filtered_net':'-2','pending_labels':3}}, {'model_id':'candidate','family':'ETH','test_events':0}])
        b=self.read();self.assertEqual(len(b['books']),2);views=list(b['books'].values());self.assertEqual(views[0]['evidence_hold'],True);self.assertEqual(views[1]['test_events'],0);self.assertNotIn('net',views[0])
    def test_research_report_freshness_is_separate_from_heartbeat(self):
        self.spec=('research','Research','Room','fixture','#ffffff')
        self.write(money_authority=False)
        (self.run/'REPORT.json').write_text(json.dumps({'created_at':(self.now-timedelta(hours=1)).isoformat(),'summary':{'net':'-2','secret':'do-not-export'}}))
        b=self.read();self.assertEqual(b['state'],'fresh');self.assertEqual(b['report_age'],3600);self.assertEqual(b['books'],{});self.assertNotIn('do-not-export',json.dumps(b))
    def test_main_family_breakdown_is_not_a_second_bank(self):
        self.spec=('main','Main','Room','fixture','#ffffff')
        self.write(bank={'cash':'80','realized_net_pnl':'-20','by_experiment':{'BTC':{'realized_net_pnl':'-15','pending':2},'ETH':{'realized_net_pnl':'-5'}}},experiments={'BTC':{'status':'running','decisions':4}})
        b=self.read();self.assertEqual(list(b['books']),['main']);self.assertIn(('Main family accounting / BTC / pending','2'),b['diagnostics']);self.assertEqual(b['books']['main']['cash'],'80')

if __name__=='__main__':unittest.main()
