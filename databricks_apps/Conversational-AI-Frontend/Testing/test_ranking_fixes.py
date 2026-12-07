"""Offline checks for FlightOps ranking safety. No live Databricks requests.
Run: python test_ranking_fixes.py
"""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# Shim the SDK for local tests without the Databricks runtime.
try:
    import databricks.sdk
except ImportError:
    sdk_mod = types.ModuleType('databricks.sdk')
    class WorkspaceClient:
        pass
    sdk_mod.WorkspaceClient = WorkspaceClient
    sys.modules['databricks.sdk'] = sdk_mod
    core_mod = types.ModuleType('databricks.sdk.core')
    class Config:
        pass
    core_mod.Config = Config
    sys.modules['databricks.sdk.core'] = core_mod

import importlib.util
spec = importlib.util.spec_from_file_location(
    'flightops_backend_under_test', Path(__file__).with_name('flightops_backend.py')
)
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)

METRICS = {
    'M005': {'numerator_column':'total_departures','denominator_column':None,'aggregation_rule':'SUM','unit':'flights','metric_name':'Scheduled Departures'},
    'M006': {'numerator_column':'total_departure_delay_minutes','denominator_column':'departure_delay_observations','aggregation_rule':'RATIO_OF_SUMS','unit':'minutes','metric_name':'Average Departure Delay'},
    'M007': {'numerator_column':'total_taxi_out_minutes','denominator_column':'taxi_out_observations','aggregation_rule':'RATIO_OF_SUMS','unit':'minutes','metric_name':'Average Taxi-Out Time'},
    'M009': {'numerator_column':'cancelled_flights','denominator_column':'total_flights','aggregation_rule':'RATIO_OF_SUMS','unit':'percent','metric_name':'Carrier Cancellation Rate'},
    'M010': {'numerator_column':'on_time_arrivals','denominator_column':'arrival_delay_observations','aggregation_rule':'RATIO_OF_SUMS','unit':'percent','metric_name':'Carrier On-Time Arrival Rate'},
}

class RankingTests(unittest.TestCase):
    def test_direction_lexicon(self):
        examples = [
            ('Which airports had the highest average departure delays?', 'M006', 'DESC'),
            ('Which airports had the lowest average departure delays?', 'M006', 'ASC'),
            ('Five longest taxi-out times', 'M007', 'DESC'),
            ('Five shortest taxi-out times', 'M007', 'ASC'),
            ('Which five airports had the most scheduled departures?', 'M005', 'DESC'),
            ('Which five airports had the fewest scheduled departures?', 'M005', 'ASC'),
            ('Five carriers with highest cancellation rates', 'M009', 'DESC'),
            ('Five carriers with lowest cancellation rates', 'M009', 'ASC'),
            ('Which carriers have the best cancellation rate?', 'M009', 'ASC'),
            ('Which carriers have the worst cancellation rate?', 'M009', 'DESC'),
            ('Which airlines had the best on-time arrival rate?', 'M010', 'DESC'),
            ('Which airlines had the worst on-time arrival rate?', 'M010', 'ASC'),
            ('Which were the most reliable airlines by cancellations?', 'M009', 'ASC'),
            ('Which were the least reliable airlines by cancellations?', 'M009', 'DESC'),
            ('Bottom five carriers by on-time arrival rate', 'M010', 'ASC'),
            ('Top five carriers by on-time arrival rate', 'M010', 'DESC'),
        ]
        for q, metric_id, expected in examples:
            with self.subTest(q=q):
                self.assertEqual(backend.resolve_ranking_direction(q, metric_id), expected)
                # Original question should override a contradictory LLM-proposed direction.
                opposite = 'ASC' if expected == 'DESC' else 'DESC'
                self.assertEqual(backend.resolve_ranking_direction(q, metric_id, opposite), expected)

    def test_unambiguous_and_invalid(self):
        for q,mid in [
            ('highest and lowest cancellation rates', 'M009'),
            ('best and worst airline cancellation rates', 'M009'),
            ('Which airports had the best departure volumes?', 'M005'),
            ('best airlines with highest cancellation rates', 'M009')
        ]:
            with self.subTest(q=q):
                with self.assertRaises(backend.AnalysisRejected):
                    backend.resolve_ranking_direction(q,mid)

    def test_query_ascending_and_threshold(self):
        executions=[]
        def fake_cached(sql, params, bucket):
            executions.append((sql,params))
            airport = 'LGA' if ' ASC NULLS LAST' in sql else 'JFK'
            return [{'origin_airport':airport,'m007':18.0 if airport == 'LGA' else 32.81,'m007_observations':1000}]
        plan = {
            'intent':'ranking','metric_ids':['M007'],
            'airlines':[],'airports':[], 'top_n':5, 'sort_direction':'DESC'
        }
        with patch.object(backend,'load_semantic_metrics',return_value=METRICS), \
             patch.object(backend,'_cached_aggregate',side_effect=fake_cached):
            result=backend.execute_analysis(plan,'AIRPORT',user_question='Which five airports had the lowest taxi-out times in July?')
        self.assertEqual(result['sort_direction'],'ASC')
        self.assertEqual(result['results'][0]['origin_airport'],'LGA')
        self.assertIn('ORDER BY m007 ASC NULLS LAST, origin_airport ASC LIMIT 5',executions[0][0])
        self.assertIn('HAVING SUM(taxi_out_observations) >= 100',executions[0][0])

    def test_query_desc_volume(self):
        executions=[]
        def fake_cached(sql,params,bucket):
            executions.append(sql)
            return [{'origin_airport':'ORD','m005':30503,'m005_observations':30503}]
        plan = {'intent':'ranking','metric_ids':['M005'],'airlines':[],'airports':[],'top_n':5}
        with patch.object(backend,'load_semantic_metrics',return_value=METRICS), \
             patch.object(backend,'_cached_aggregate',side_effect=fake_cached):
            result=backend.execute_analysis(plan,'AIRPORT',user_question='Which airports had the most scheduled departures?')
        self.assertEqual(result['sort_direction'],'DESC')
        self.assertIn('ORDER BY m005 DESC NULLS LAST, origin_airport ASC LIMIT 5',executions[0])
        self.assertNotIn('HAVING',executions[0])

    def test_count_from_question(self):
        examples = [
            ("Which five airports had the lowest taxi-out times?", 1, 5),
            ("Top 3 carriers by cancellation rate", 5, 3),
            ("Bottom ten carriers by on-time arrival rate", 5, 10),
            ("Which airport had the highest departure delays?", 5, 1),
            ("Which airline had the lowest cancellation rate?", 5, 1),
            ("Which airports had the highest departure delays?", 5, 5),
        ]
        for question, suggested, expected in examples:
            with self.subTest(question=question):
                self.assertEqual(backend.resolve_ranking_count(question, suggested), expected)
        with self.assertRaises(backend.AnalysisRejected):
            backend.resolve_ranking_count("Top 12 airports by scheduled departures")

    def test_cancellation_lowest_order(self):
        queries=[]
        def fake_cached(sql, params, bucket):
            queries.append(sql)
            return [{'airline':'G4','m009':0.20,'m009_observations':5000}]
        plan = {'intent':'ranking','metric_ids':['M009'],'airlines':[],
                'airports':[], 'top_n':5,'sort_direction':'DESC'}
        with patch.object(backend,'load_semantic_metrics',return_value=METRICS), \
             patch.object(backend,'_cached_aggregate',side_effect=fake_cached):
            result=backend.execute_analysis(plan, 'CARRIER',
                        user_question='Which airline had the lowest cancellation rate?')
        self.assertEqual(result['sort_direction'],'ASC')
        self.assertEqual(result['result_count'],1)
        self.assertIn('ORDER BY m009 ASC NULLS LAST, airline ASC LIMIT 1', queries[0])
        self.assertIn('HAVING SUM(total_flights) >= 100', queries[0])

    def test_prevent_wrong_direction_and_sql_injection(self):
        plan = {'intent':'ranking','metric_ids':['M009'],'sort_direction':'DESC; DROP TABLE x'}
        with self.assertRaises(backend.AnalysisRejected):
            backend.validate_plan(plan,'CARRIER')

if __name__=='__main__':
    unittest.main(verbosity=2)
