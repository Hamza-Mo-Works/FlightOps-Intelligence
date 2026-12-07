"""Offline full-year tests. Requires no Databricks access."""
import unittest
from datetime import date,timedelta
from unittest.mock import patch
import flightops_backend as b

METRICS = {
    'M001': {'numerator_column': 'total_flights', 'denominator_column': None, 'aggregation_rule': 'SUM', 'unit': 'flights', 'metric_name': 'Total Flights'},
    'M002': {'numerator_column': 'cancelled_flights', 'denominator_column': 'total_flights', 'aggregation_rule': 'RATIO_OF_SUMS', 'unit': 'percent', 'metric_name': 'Cancellation Rate'},
    'M003': {'numerator_column': 'on_time_arrivals', 'denominator_column': 'completed_flights', 'aggregation_rule': 'RATIO_OF_SUMS', 'unit': 'percent', 'metric_name': 'On-Time Arrival Rate'},
    'M009': {'numerator_column': 'cancelled_flights', 'denominator_column': 'total_flights', 'aggregation_rule': 'RATIO_OF_SUMS', 'unit': 'percent', 'metric_name': 'Carrier Cancellation Rate'},
}

class YearTests(unittest.TestCase):
    def test_full_year_default(self):
        plan=b.validate_plan({'intent':'metric_calculation','metric_ids':['M001']},'OPS')
        self.assertEqual((plan['start_date'], plan['end_date']), ('2025-01-01','2025-12-31'))

    def test_july_still_supported(self):
        plan=b.validate_plan({'intent':'metric_calculation','metric_ids':['M001'], 'start_date':'2025-07-01','end_date':'2025-07-31'},'OPS')
        self.assertEqual(plan['start_date'],'2025-07-01')
        self.assertEqual(plan['end_date'],'2025-07-31')

    def test_reject_outside_data_coverage(self):
        for start, end in [('2024-12-01','2025-01-31'), ('2026-01-01','2026-01-31')]:
            with self.subTest(start=start), self.assertRaises(b.AnalysisRejected):
                b.validate_plan({'intent':'metric_calculation','metric_ids':['M001'], 'start_date':start,'end_date':end},'OPS')

    def test_monthly_2025_trend_sql(self):
        sql_log=[]
        def fake_sql(statement, params, bucket):
            sql_log.append((statement,params))
            return [{'period_start':'2025-01-01','m001':539747,'m001_observations':539747},
                    {'period_start':'2025-07-01','m001':631428,'m001_observations':631428},
                    {'period_start':'2025-12-01','m001':582304,'m001_observations':582304}]
        with patch.object(b,'load_semantic_metrics',return_value=METRICS), patch.object(b,'_cached_aggregate',side_effect=fake_sql):
            answer=b.execute_analysis({'intent':'trend','metric_ids':['M001'],'grain':'month'},'OPS','Show monthly flights in 2025')
        self.assertEqual(answer['result_count'],3)
        self.assertIn("DATE_TRUNC('MONTH', flight_date)",sql_log[0][0]); self.assertEqual(sql_log[0][1],('2025-01-01','2025-12-31'))

    def test_two_month_comparison_single_sql(self):
        queries=[]
        def fake_sql(statement,params,bucket):
            queries.append((statement,params))
            return [{'period_label':'2025-01-01 to 2025-01-31','m001':539747,'m001_observations':539747},
                    {'period_label':'2025-12-01 to 2025-12-31','m001':582304,'m001_observations':582304}]
        plan={'intent':'period_comparison','metric_ids':['M001'],'periods':[
            {'start_date':'2025-01-01','end_date':'2025-01-31'},
            {'start_date':'2025-12-01','end_date':'2025-12-31'}]}
        with patch.object(b,'load_semantic_metrics',return_value=METRICS), patch.object(b,'_cached_aggregate',side_effect=fake_sql):
            answer=b.execute_analysis(plan,'OPS')
        self.assertEqual(answer['result_count'],2)
        self.assertEqual(len(queries),1)
        self.assertIn('UNION ALL',queries[0][0])
        self.assertEqual(queries[0][1][1:3],('2025-01-01','2025-01-31'))
        self.assertEqual(queries[0][1][4:6],('2025-12-01','2025-12-31'))
        self.assertEqual(len(b.prepare_sql_presentation(answer)['rows']),2)
        self.assertEqual(b.prepare_sql_presentation(answer)['rows'][0]['Period'],'2025-01-01 to 2025-01-31')

    def test_invalid_comparison_rejected(self):
        for periods in [
            [],
            [{'start_date':'2025-01-01','end_date':'2025-01-31'}],
            [{'start_date':'2025-01-01','end_date':'2025-01-31'}]*2,
            [{'start_date':'2025-01-01','end_date':'2025-01-31'}, {'start_date':'2026-01-01','end_date':'2026-01-31'}],
        ]:
            with self.subTest(periods=periods), self.assertRaises(b.AnalysisRejected):
                b.validate_plan({'intent':'period_comparison','metric_ids':['M001'],'periods':periods},'OPS')

    def test_preserve_all_365_sql_rows(self):
        results=[]
        for idx in range(365):
            day=(date(2025,1,1)+timedelta(days=idx)).isoformat()
            results.append({'period_start':day,'metrics':{'M003':{'name':'On-Time Arrival Rate','value':72.0,'unit':'percent','observations':18000}}})
        result={'status':'success','domain':'OPS','intent':'trend','grain':'day','period':['2025-01-01','2025-12-31'], 'metric_ids':['M003'],'result_count':365,'results':results}
        self.assertEqual(len(b.prepare_sql_presentation(result)['rows']),365)
        self.assertEqual(b.prepare_sql_presentation(result)['missing_dates'],[])
        self.assertEqual(b._model_tool_payload(result)['result_count'],365)
        self.assertNotIn('results',b._model_tool_payload(result))

    def test_tool_schema_includes_comparison(self):
        tool=b.build_tool_schema('OPS')[0]['function']['parameters']['properties']
        self.assertIn('period_comparison',tool['intent']['enum'])
        self.assertIn('periods',tool)

if __name__=='__main__': unittest.main(verbosity=2)
