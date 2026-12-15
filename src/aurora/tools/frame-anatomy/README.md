# Borealis frame anatomy intervals

Read a log collected with `BRL_FRAME_ANATOMY` and print one JSON object per
device session. Use a separate file per concurrent device. Sequential sessions
in an appended log are fine. Run from this directory.

```sh
python3 intervals.py capture.log
python3 intervals.py --window 1000000000 2000000000 capture.log
zstd -dc capture.log.zst | python3 intervals.py -
python3 -B test_intervals.py
```

The window is half-open in GPU nanoseconds (`ts_ns`). It defaults to the span of
usable command intervals. Without a window or usable intervals, `observed` is
null. Times are merged across queues. `engine_ns` counts each engine separately,
`union_ns` counts time covered by any engine once, and `overlap_ns` counts time
covered by at least two distinct engines once. `uncovered_ns` can include
unobserved work. Command intervals include waits, so these numbers cannot
establish GPU execution utilization or idle time.

Coverage counts describe the entire session. Only profiler stamps and copied
query ends are trusted. Query pool readbacks may already have been reused.
`partial` flags sparse sampling, missing or rejected observations, and incomplete
logs. The tool never extrapolates unsampled work. Missing counters are zero,
except that without a footer the total missed and unsampled submits are unknown.

The default sampling period is 200 submits. With `BRL_FRAME_ANATOMY_TS=edges`
only the first and last recorded commands of a sampled submit receive profiler
timestamps. Dense sampling and the default `all` timestamp mode can alter
cross-engine scheduling. Keep timing runs independent of diagnostic captures.
