# SPDX-License-Identifier: MIT

import unittest

from intervals import reports


HEADER = '# hk frame anatomy pid=9 chip=example every=1 ts=all'
END = '# end submits=1 sampled=1 unretired=0 notes=2 dropped=1'


def decode(*rows, window=None):
    result, = reports([HEADER, *rows], window)
    return result


class IntervalTests(unittest.TestCase):
    def test_overlapping_queues(self):
        report = decode(
            'S s=2 q=4 recs=2 dropped=0 result=0',
            'S s=1 q=2 recs=1 dropped=0 result=0',
            'C s=2 i=0 ts=pp ts_ns=14,20',
            'C s=2 i=1 ts=pE ts_ns=15,16',
            'R s=1 i=0 s=s8:L-:c ts=pppE ts_ns=10,17,13,19',
            '# end submits=2 sampled=2 unretired=0 notes=0 dropped=0',
            window=(11, 22))
        # Triple overlap contributes once to overlap, as does double overlap.
        self.assertEqual(report['observed'], {
            'window_ns': [11, 22],
            'engine_ns': {'tiling': 6, 'fragment': 6, 'compute': 6},
            'union_ns': 9, 'overlap_ns': 6, 'uncovered_ns': 2,
        })
        self.assertFalse(report['partial'])

    def test_touching_and_clipped_intervals(self):
        rows = ['S s=1 recs=2 dropped=0 result=0',
                'R s=1 ts=pppp ts_ns=2,5,5,7',
                'C s=1 ts=pp ts_ns=8,11', END]
        observed = decode(*rows)['observed']
        self.assertEqual(observed['window_ns'], [2, 11])
        self.assertEqual(observed['overlap_ns'], 0)
        self.assertEqual(observed['uncovered_ns'], 1)
        self.assertEqual(decode(*rows, window=(7, 8))['observed']['union_ns'], 0)
        self.assertEqual(decode(*rows, window=(3, 4))['observed']['union_ns'], 1)
        self.assertFalse(decode(*rows)['partial'])  # Only notes were dropped.

    def test_skip_unreliable_stamps(self):
        report = decode(
            'S s=1 recs=5 dropped=1 result=0',
            'R s=1 ts=pQpp ts_ns=1,500,5,4',
            'C s=1 ts=pp ts_ns=1,100 (not retired at device destruction)',
            'C s=1 ts=-- ts_ns=0,0 (no timestamp slot)',
            'C s=1 ts=pp ts_ns=0,0',
            'C s=1 ts=qp ts_ns=0,3', END)
        self.assertIsNone(report['observed'])
        self.assertTrue(report['partial'])
        for key in ('dropped_slots', 'unretired_records', 'missing_pairs', 'invalid_pairs'):
            self.assertEqual(report['coverage'][key], 1)
        self.assertEqual(report['coverage']['query_pairs'], 2)

    def test_incomplete_and_sparse_sessions(self):
        one, two = reports([
            HEADER.replace('every=1 ts=all', 'every=4 ts=edges'),
            'S s=1 recs=1 dropped=0 result=-4',
            'C s=1 ts=pp ts_ns=1,500 (submit failed)',
            '# end submits=6 sampled=2 unretired=0 notes=0 dropped=0',
            HEADER, 'S s=1 recs=2 dropped=0 result=0', 'C s=1 ts=pp ts_ns=2,9'])
        self.assertTrue(one['partial'])
        self.assertIsNone(one['observed'])
        self.assertEqual(one['coverage']['unsampled_submits'], 4)
        self.assertEqual(one['coverage']['missing_submits'], 1)
        self.assertEqual(one['coverage']['failed_submits'], 1)
        self.assertFalse(two['footer_seen'])
        self.assertTrue(two['partial'])
        self.assertEqual(two['coverage']['missing_records'], 1)
        self.assertEqual(two['observed']['union_ns'], 7)

    def test_bad_input(self):
        with self.assertRaisesRegex(ValueError, 'window'):
            decode(window=(5, 5))
        with self.assertRaisesRegex(ValueError, 'overlapping sessions'):
            decode(HEADER)
        with self.assertRaisesRegex(ValueError, 'line 3'):
            decode('S s=1 recs=1 dropped=0 result=0', 'C s=1 ts=pp ts_ns=1')


if __name__ == '__main__':
    unittest.main()
