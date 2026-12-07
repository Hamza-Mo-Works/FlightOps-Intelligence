"""Local deterministic regression checks; requires no Databricks access.

Run in this directory: python -m unittest discover -p 'test_*.py' -v
"""
import json
import sys
import types
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

# Databricks SDK may not be installed outside of the Databricks App.
try:
    import databricks.sdk
except ImportError:
    sdk = types.ModuleType('databricks.sdk')
    sdk.WorkspaceClient = type('WorkspaceClient', (), {})
    sys.modules['databricks.sdk'] = sdk
    core = types.ModuleType('databricks.sdk.core')
    core.Config = type('Config', (), {})
    sys.modules['databricks.sdk.core'] = core

import importlib.util
spec = importlib.util.spec_from_file_location('flightops_backend', Path(__file__).with_name('flightops_backend.py'))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def make_trend(days=31, skip_dates=(), null_dates=()):
    rows = []
    for i in range(days):
        dt = (date(2025, 7, 1) + timedelta(days=i)).isoformat()
        if dt in skip_dates:
            continue
        rate = None if dt in null_dates else round(61 + 0.62 * i, 2)
        rows.append({
            'period_start':dt,
            'metrics':{'M003': {'name':'On-time Arrival Rate','value':rate,
                                'unit':'percent','observations':19700}}
        })
    return {'status':'success', 'domain':'OPS', 'intent':'trend', 'grain':'day',
            'metric_ids':['M003'], 'period':['2025-07-01','2025-07-31'],
            'result_count':len(rows), 'results':rows}


class SqlCompletenessTests(unittest.TestCase):
    def test_all_31_rows_preserved_for_view(self):
        source = make_trend()
        view = b.prepare_sql_presentation(source)
        self.assertEqual(len(view['rows']), 31)
        self.assertEqual(view['rows'][0]['Date'], '2025-07-01')
        self.assertEqual(view['rows'][-1]['Date'], '2025-07-31')
        self.assertEqual(view['missing_dates'], [])
        self.assertEqual(view['null_value_dates'], [])
        self.assertIn('On-Time Arrival Rate (%)', view['rows'][28])

    def test_missing_days_explicitly_flagged_not_filled(self):
        source = make_trend(skip_dates=('2025-07-30', '2025-07-31'))
        view = b.prepare_sql_presentation(source)
        self.assertEqual(len(view['rows']), 29)
        self.assertEqual(view['rows'][-1]['Date'], '2025-07-29')
        self.assertEqual(view['missing_dates'], ['2025-07-30', '2025-07-31'])

    def test_null_days_preserved_and_flagged(self):
        source = make_trend(null_dates=('2025-07-29',))
        view = b.prepare_sql_presentation(source)
        self.assertIsNone(view['rows'][28]['On-Time Arrival Rate (%)'])
        self.assertEqual(view['null_value_dates'], ['2025-07-29'])
        self.assertEqual(len(view['rows']), 31)

    def test_llm_gets_only_summary_but_view_gets_full_31(self):
        source = make_trend()
        summarized = b._model_tool_payload(source)
        self.assertNotIn('results', summarized)
        self.assertEqual(summarized['result_count'], 31)
        self.assertEqual(summarized['metric_summaries']['M003']['first']['date'], '2025-07-01')
        self.assertEqual(summarized['metric_summaries']['M003']['last']['date'], '2025-07-31')
        self.assertEqual(len(source['results']), 31)

    def test_comparisons_and_rankings_also_use_source_rows(self):
        source = {'status':'success','intent':'ranking', 'domain':'CARRIER',
                  'result_count':2,'metric_ids':['M009'],
                  'results':[
                      {'airline':'YX','metrics':{'M009':{'value':8.97,'unit':'percent','observations':1000}}},
                      {'airline':'OH','metrics':{'M009':{'value':7.15,'unit':'percent','observations':1500}}},
                  ]}
        rows = b.prepare_sql_presentation(source)['rows']
        self.assertEqual(len(rows), 2)
        self.assertEqual([row['Airline'] for row in rows], ['YX','OH'])
        self.assertEqual([row['Carrier Cancellation Rate (%)'] for row in rows], [8.97,7.15])

    def test_e2e_mock_tool_call_sql_rows_not_cut_off(self):
        synthetic = make_trend()
        captured = []
        def fake_ask_model(messages, **options):
            captured.append(messages)
            if len(captured) == 1:
                return {'choices':[{'message':{'content':None,'tool_calls':[{'id':'call1','function':{
                    'name':'run_flight_analysis', 'arguments':json.dumps({'intent':'trend','metric_ids':['M003']})}}]}}]}
            return {'choices':[{'message':{'content':'Rates varied during July 2025. See the complete SQL chart and table below.'}}]}
        with patch.object(b,'ask_model',side_effect=fake_ask_model), patch.object(b,'execute_analysis',return_value=synthetic):
            response = b.answer_question('How did on-time performance change throughout July?', 'OPS')
        self.assertEqual(response['tool_result']['result_count'],31)
        self.assertEqual(len(response['tool_result']['results']),31)
        self.assertEqual(len(b.prepare_sql_presentation(response['tool_result'])['rows']),31)
        self.assertEqual(json.loads(captured[1][-1]['content'])['result_count'],31)
        self.assertNotIn('results', json.loads(captured[1][-1]['content']))
        self.assertEqual(response['tool_calls_executed'],1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
