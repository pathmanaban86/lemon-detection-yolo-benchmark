# Model-selection guide

Because the four accuracy-leading variants are statistically comparable on
accuracy (mAP@0.5 0.903–0.908, no significant pairwise difference), model choice
should be driven by **deployment constraints** — throughput, model size, and
parameter count — not by marginal accuracy differences. This reproduces Table 7 of
the manuscript.

| Scenario | Recommended | Key thresholds | Target hardware / rationale |
|---|---|---|---|
| Real-time on-robot / UAV | **YOLOv11n** | ≥ 70 FPS; ≤ 6 MB | Jetson, Raspberry Pi; latency- and power-bound; nano footprint decisive. Matches larger variants' mAP@0.5 to within seed noise. |
| Real-time, max throughput | **YOLOv8n** | ≥ 80 FPS | Mobile / embedded where frame rate is paramount; slight accuracy trade-off (0.892 mAP@0.5). |
| Shared cloud / packhouse UI | **YOLOv11s** | ≥ 70 FPS; ≤ 20 MB | Single instance serving many users; highest mean mAP@0.5 (0.908) at moderate cost. |
| Offline yield mapping / phenotyping | **YOLOv11l / YOLOv11m** | compute unconstrained | Cloud / workstation GPU; highest mean mAP@0.5–0.95 (0.724); accuracy gain over lighter variants is not statistically significant. |

## Reading the two axes

- **Capacity axis (YOLOv11 nano→large):** mean mAP@0.5 rises only from 0.903 to
  0.907 — within seed-level noise — while parameters grow 2.6 M → 25.3 M and FPS
  falls 72 → 29. Added capacity buys no significant accuracy on this single-class
  task, only cost.
- **Architecture axis (nano-scale v5nu, v8n, v11n, v12n):** mAP@0.5 spans
  0.892–0.903, with newer v11n / v12n modestly ahead at equal scale. Architecture,
  not capacity, is the more efficient lever here.

## What the models do *not* do

The single `lemon` class aggregates mature, immature, post-harvest, diseased, and
damaged fruit as appearance variation. None of the trained models performs maturity
recognition, disease identification, grading, or quality assessment. Those would
require separately annotated classes and corresponding metrics.
