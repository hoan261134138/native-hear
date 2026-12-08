# N4 source inspection

Actual GitHub source inspections (upstream blob IDs recorded):
- [sed_eval/sound_event.py](https://github.com/TUT-ARG/sed_eval/blob/master/sed_eval/sound_event.py), `a25432cc1b6e288a944a32d47ea1913940ba5a53`: event/segment-based evaluation contracts and separation of observed event candidates from ground truth.
- [mir_eval/util.py](https://github.com/mir-evaluation/mir_eval/blob/main/mir_eval/util.py), `f44a4fda2f9984f89a3f23df8ec0df135773ba89`: event matching, intervals, bipartite maximum matching. This release intentionally does not force matching of ambiguous detector candidates, and does not implement a new evaluation metric.

Independent code, no copied upstream implementation or model weights. Existing source references in previous release docs remain unchanged.
