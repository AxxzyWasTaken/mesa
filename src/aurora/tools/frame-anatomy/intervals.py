#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize observed command intervals in Borealis frame anatomy logs."""

import argparse
import heapq
import json
from collections import Counter


ENGINES = ('tiling', 'fragment', 'compute')


def measure(events, window):
    """Sweep endpoints across queues. Each engine contributes at most once."""
    if not events and window is None:
        return None
    events.sort()
    lo, hi = window or (events[0][0], events[-1][0])
    active = [0] * len(ENGINES)
    totals = dict.fromkeys(ENGINES, 0)
    union = overlap = 0
    previous = lo
    for time, engine, delta, _ in events:
        time = max(lo, min(hi, time))
        if time > previous:
            duration = time - previous
            count = 0
            for name, depth in zip(ENGINES, active):
                if depth:
                    totals[name] += duration
                    count += 1
            if count:
                union += duration
            if count > 1:
                overlap += duration
            previous = time
        active[engine] += delta
    return dict(window_ns=[lo, hi], engine_ns=totals, union_ns=union,
                overlap_ns=overlap, uncovered_ns=hi - lo - union)


def gaps(events, window, submits):
    """Find fully bracketed gaps in the sorted union across all engines."""
    active = 0
    left = None
    for endpoint in events:
        time, engine, delta, command = endpoint
        if not active and left and time > left[0]:
            start, prev_engine, _, prev_command = left
            if not window or (start >= window[0] and time <= window[1]):
                prev_seq, prev_index = prev_command
                seq, index = command
                prev_queue, prev_cpu = submits[prev_seq]
                queue, cpu = submits[seq]
                yield dict(start_ns=start, end_ns=time, duration_ns=time - start,
                           before=dict(submit=prev_seq, queue=prev_queue,
                                       command=prev_index, engine=ENGINES[prev_engine]),
                           after=dict(submit=seq, queue=queue,
                                      command=index, engine=ENGINES[engine]),
                           cpu_submit_delta_ns=cpu - prev_cpu)
        active += delta
        if not active:
            left = endpoint


class Session:
    def __init__(self, header, line, top_gaps):
        self.top_gaps = top_gaps
        self.submits = {}
        self.header = dict(header_line=line, pid=int(header['pid']), chip=header['chip'],
                           every=int(header['every']), mode=header['ts'])
        self.events = []
        self.remaining = {}
        self.failed = set()
        self.counts = Counter()

    def submit(self, fields):
        seq = int(fields['s'])
        if seq in self.remaining:
            raise ValueError('duplicate submit, possibly interleaved devices')
        if self.top_gaps:
            self.submits[seq] = int(fields['q']), int(fields['cpu_ns'])
        records = int(fields['recs'])
        commands = int(fields.get('cmds', records))
        dropped = int(fields['dropped'])
        if not 0 <= dropped <= records <= commands:
            raise ValueError('inconsistent command totals')
        self.remaining[seq] = records
        # An appended host flush is counted in cmds but has no R/C record.
        if commands > records:
            self.counts['unrecorded_commands'] += commands - records
        self.counts['dropped_slots'] += dropped
        if int(fields['result']) != 0:
            self.failed.add(seq)

    def command(self, kind, fields, line):
        seq = int(fields['s'])
        if self.remaining.get(seq, 0) <= 0:
            raise ValueError('unexpected command for submit %d' % seq)
        self.remaining[seq] -= 1
        self.counts['records'] += 1
        if seq in self.failed or '(submit failed)' in line:
            self.counts['failed_records'] += 1
            return
        if '(not retired at device destruction)' in line:
            self.counts['unretired_records'] += 1
            return
        if '(no timestamp slot)' in line:
            return  # Already counted by the submit's dropped field.

        engines = (0, 1) if kind == 'R' else (2,)
        flags = fields['ts']
        stamps = [int(x) for x in fields['ts_ns'].split(',')]
        if len(stamps) != 2 * len(engines) or len(flags) != len(stamps):
            raise ValueError('unexpected timestamp count')
        for i, engine in enumerate(engines):
            source = flags[2 * i:2 * i + 2]
            start, end = stamps[2 * i:2 * i + 2]
            # Query pool slots may have been reused before readback.
            if 'Q' in source or 'q' in source:
                self.counts['query_pairs'] += 1
            elif '-' in source or not start or not end:
                self.counts['missing_pairs'] += 1
            elif source not in ('pp', 'pE') or start < 0 or end < start:
                self.counts['invalid_pairs'] += 1
            else:
                self.counts['observed_pairs'] += 1
                if end > start:
                    command = (seq, int(fields['i'])) if self.top_gaps else None
                    self.events.append((start, engine, 1, command))
                    self.events.append((end, engine, -1, command))

    def report(self, window, footer=None):
        counts = self.counts
        counts['submits_seen'] = len(self.remaining)
        counts['failed_submits'] = len(self.failed)
        counts['missing_records'] = sum(self.remaining.values())
        if footer is not None:
            sampled = int(footer['sampled'])
            counts['unsampled_submits'] = int(footer['submits']) - sampled
            counts['missing_submits'] = sampled - len(self.remaining)
            if counts['missing_submits'] < 0 or counts['unsampled_submits'] < 0:
                raise ValueError('inconsistent submit totals')
            # The footer's dropped count refers to notes, not timestamp slots.
        partial = (footer is None or self.header['mode'] != 'all' or
                   self.header['every'] != 1 or
                   any(counts[key] for key in (
                       'missing_submits', 'unsampled_submits', 'failed_submits',
                       'unrecorded_commands', 'missing_records', 'unretired_records',
                       'failed_records',
                       'dropped_slots', 'missing_pairs', 'query_pairs', 'invalid_pairs')))
        result = dict(**self.header, footer_seen=footer is not None, partial=partial,
                      coverage=counts, observed=measure(self.events, window))
        if self.top_gaps:
            result['gaps'] = heapq.nlargest(
                self.top_gaps, gaps(self.events, window, self.submits),
                key=lambda gap: gap['duration_ns'])
        return result


def reports(lines, window=None, top_gaps=0):
    if top_gaps < 0:
        raise ValueError('expected a nonnegative gap count')
    if window is not None and not 0 <= window[0] < window[1]:
        raise ValueError('expected a nonempty GPU time window')
    session = None
    found = False
    for number, line in enumerate(lines, 1):
        header = line.startswith('# hk frame anatomy ')
        footer = line.startswith('# end submits=')
        if not (header or footer or line.startswith(('S s=', 'R s=', 'C s='))):
            continue
        # The first s= is the submit ID. Render records reuse s= for stencil.
        fields = dict(word.split('=', 1) for word in reversed(line.split()) if '=' in word)
        try:
            if header:
                if session:
                    raise ValueError('overlapping sessions cannot be separated')
                session = Session(fields, number, top_gaps)
                found = True
            elif not session:
                raise ValueError('missing frame anatomy header')
            elif footer:
                yield session.report(window, fields)
                session = None
            elif line.startswith('S '):
                session.submit(fields)
            else:
                session.command(line[0], fields, line)
        except (KeyError, ValueError) as error:
            raise ValueError(f'line {number}: {error}') from error
    if session:
        yield session.report(window)
    if not found:
        raise ValueError('no frame anatomy sessions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=argparse.FileType('r'), help='log file or - for stdin')
    parser.add_argument('--window', nargs=2, type=int, metavar=('START_NS', 'END_NS'),
                        help='half-open interval in GPU nanoseconds')
    parser.add_argument('--top-gaps', type=int, default=0, metavar='N',
                        help='show N longest gaps bounded by observed commands')
    args = parser.parse_args()
    try:
        for report in reports(args.log, args.window, args.top_gaps):
            print(json.dumps(report, sort_keys=True))
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
