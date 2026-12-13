"""Reported bubble safety and provenance checks; no real bot files are used."""
import unittest
from datetime import timezone, timedelta
from unittest.mock import patch
from project_updates import build_updates, count, amount

class ProjectUpdates(unittest.TestCase):
    def setUp(self):
        zone = patch("project_updates.ZoneInfo", return_value=timezone(timedelta(hours=-4)))
        zone.start()
        self.addCleanup(zone.stop)
    def bot(self, **extra):
        value=dict(id='main',state='fresh',phase='running',heartbeat='2026-10-10T21:30:00+00:00',age=2,cycles=7,books={},reference={})
        value.update(extra);return value
    def text(self, bot, source):return '\n'.join(v['text'] for v in build_updates(bot,source))
    def test_unknown_activity_never_uses_retained_progress(self):
        for state in ('unavailable','error','unknown','stale','stopped'):
            rows=build_updates(self.bot(state=state,age=300),{'experiments':{'BTC':{'decisions':999}}})
            self.assertEqual(len(rows),1);self.assertNotIn('999',rows[0]['text']);self.assertNotIn('cycle',rows[0]['text'])
    def test_exchange_wait_is_not_a_busy_or_trade_claim(self):
        text=self.text(self.bot(state='waiting',phase='exchange_closed'),{})
        self.assertIn('Exchange closed',text);self.assertNotIn('reports running',text)
    def test_real_counters_and_per_book_values_have_provenance(self):
        rows=build_updates(self.bot(books={'one':{'open_positions':2},'two':{'open_positions':5}}),{'experiments':{'BTC':{'decisions':19}}})
        self.assertTrue(any('19 decisions' in r['text'] and r['evidence']=='experiments.BTC.decisions' for r in rows))
        self.assertTrue(any('one: 2 reported open positions' in r['text'] for r in rows))
        self.assertTrue(any('two: 5 reported open positions' in r['text'] for r in rows))
        self.assertFalse(any('7 reported open positions' in r['text'] for r in rows))
        self.assertTrue(all(r['stamp']=='17:30:00 ET' for r in rows))
    def test_missing_probes_and_missing_labels_are_not_fills(self):
        text=self.text(self.bot(id='timing'),{'report':{'pending_events':2,'slots':{'10':{'forecasts':None,'priced_events':None}},'scenarios':{'10:1:0.5':{'missing_probes':3,'observed_no_fills':None}}}})
        self.assertIn('3 missing probe results. No fill is inferred.',text)
        self.assertIn('2 pending events',text);self.assertNotIn('observed no-fills',text);self.assertNotIn('0 forecasts',text)
    def test_intentional_stops_are_not_identity_alerts(self):
        text=self.text(self.bot(id='supervisor'),{'lanes':[{'intentional_stop':True,'identity_matches':False,'economic_progress_stalled':True},{'intentional_stop':False,'identity_matches':True}]})
        self.assertIn('2 lanes; 1 are intentionally stopped',text);self.assertIn('All 1 non-stopped',text)
        self.assertNotIn('mismatches',text);self.assertNotIn('stalled economic',text)
    def test_unknown_flags_do_not_imply_all_healthy_or_adopted(self):
        self.assertNotIn('identities match',self.text(self.bot(id='supervisor'),{'lanes':[{}]}))
        text=self.text(self.bot(id='learning'),{'comparisons':[{'evidence_hold':True},{'review_ready':True}], 'auto_adoption':False})
        self.assertIn('1 candidate views carry evidence holds',text);self.assertIn('Automatic adoption is disabled',text)
        self.assertNotIn('adopted',text)
    def test_bad_counters_and_money_do_not_become_zero(self):
        for v in (None,True,False,-1,1.5,'NaN','Infinity',float('nan')):self.assertIsNone(count(v))
        for v in (None,True,False,-1,'NaN','Infinity',float('nan')):self.assertIsNone(amount(v))
        text=self.text(self.bot(cycles=None,reference={'event_cost_cap':None,'net_loss_cap':'NaN'}),{})
        self.assertNotIn('$0',text);self.assertNotIn('cycle 0',text)
    def test_false_halt_does_not_raise_an_alarm(self):
        self.assertNotIn('reports a halt',self.text(self.bot(books={'one':{'halt':False,'sticky_halt':False}}),{}))
        self.assertIn('reports a halt',self.text(self.bot(books={'one':{'halt':'loss_limit'}}),{}))
    def test_secrets_and_arbitrary_error_text_are_not_copied(self):
        text=self.text(self.bot(),{'api_key':'do-not-export','pairing_error':'do-not-export','current_holds':{'do-not-export':1},'phase':'do-not-export'})
        self.assertNotIn('do-not-export',text)
    def test_separate_research_report_keeps_its_own_time(self):
        rows=build_updates(self.bot(id='research',report_age=800,report_created_at='2026-10-10T20:00:00+00:00'),{})
        self.assertEqual(rows[0]['export'],'report');self.assertEqual(rows[0]['stamp'],'16:00:00 ET')
        self.assertEqual(rows[0]['evidence'],'REPORT.json.created_at')

if __name__=='__main__':unittest.main()
