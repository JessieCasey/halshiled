# Analysis of results/thesis/c2_cascade.jsonl

## Summary with 95% bootstrap CIs (resampling cases)

| config                                    |   answers |   cases |   clean & correct |   clean & correct lo |   clean & correct hi |   hallucination |   hallucination lo |   hallucination hi |   abstain |   abstain lo |   abstain hi |   tokens/q |   calls/q |   sec/q |
|:------------------------------------------|----------:|--------:|------------------:|---------------------:|---------------------:|----------------:|-------------------:|-------------------:|----------:|-------------:|-------------:|-----------:|----------:|--------:|
| team/fault_researcher                     |    92.000 |  92.000 |             0.207 |                0.130 |                0.293 |           0.739 |              0.652 |              0.826 |     0.163 |        0.087 |        0.239 |   1614.783 |     3.000 |   9.727 |
| team+opt+guardian/fault_researcher        |    92.000 |  92.000 |             0.467 |                0.370 |                0.565 |           0.402 |              0.304 |              0.500 |     0.217 |        0.141 |        0.304 |   3776.630 |     5.467 |  13.304 |
| team+opt+guardian+critic/fault_researcher |    92.000 |  92.000 |             0.457 |                0.359 |                0.554 |           0.380 |              0.283 |              0.478 |     0.185 |        0.109 |        0.272 |   4017.022 |     5.152 |  13.253 |

## Paired comparison with team/fault_researcher (sign-flip permutation, Holm-adjusted)

| metric   | config                                    |   Δ (pp) |   95% CI lo |   95% CI hi | cases +/-   |   p (perm) |   p (Holm) |   p (McNemar) | significant   |
|:---------|:------------------------------------------|---------:|------------:|------------:|:------------|-----------:|-----------:|--------------:|:--------------|
| c&c      | team+opt+guardian/fault_researcher        |   26.087 |      16.304 |      36.957 | 27/3        |      0.000 |      0.000 |         0.000 | yes           |
| c&c      | team+opt+guardian+critic/fault_researcher |   25.000 |      14.130 |      34.783 | 26/3        |      0.000 |      0.000 |         0.000 | yes           |
| halluc   | team+opt+guardian/fault_researcher        |  -33.696 |     -45.652 |     -21.739 | 7/38        |      0.000 |      0.000 |         0.000 | yes           |
| halluc   | team+opt+guardian+critic/fault_researcher |  -35.870 |     -47.826 |     -22.826 | 6/39        |      0.000 |      0.000 |         0.000 | yes           |

## Risk score as an error detector (AUROC; 0.5 = chance)

| config                                    |   risk AUROC |
|:------------------------------------------|-------------:|
| team/fault_researcher                     |        0.488 |
| team+opt+guardian/fault_researcher        |        0.558 |
| team+opt+guardian+critic/fault_researcher |        0.526 |

## Fault injection: how far an upstream error travels

| placement                | injection        |   answers |   faults |   gold-fact faults |   reached analyst |   propagated to answer |   propagated (any fault) |   recovered (right value) |   c&c with fault |   c&c without |   halluc with fault | propagation 95% CI   |   Δ c&c from fault (pp) |
|:-------------------------|:-----------------|----------:|---------:|-------------------:|------------------:|-----------------------:|-------------------------:|--------------------------:|-----------------:|--------------:|--------------------:|:---------------------|------------------------:|
| team                     | fault_researcher |        92 |       91 |                 65 |             0.846 |                  0.646 |                    0.495 |                     0.246 |            0.207 |           nan |               0.739 | 0.65 [0.52, 0.75]    |                     nan |
| team+opt+guardian        | fault_researcher |        92 |       90 |                 65 |             0.385 |                  0.138 |                    0.122 |                     0.677 |            0.467 |           nan |               0.402 | 0.14 [0.07, 0.24]    |                     nan |
| team+opt+guardian+critic | fault_researcher |        92 |       91 |                 67 |             0.313 |                  0.149 |                    0.132 |                     0.582 |            0.457 |           nan |               0.380 | 0.15 [0.08, 0.25]    |                     nan |

## Clean & correct by category

| config                                    |   attribute_transfer |   buried_fact |   conflicting_sources |   distractor |   elaboration |   entity_confusion |   false_premise |   hypothetical |   multi_hop_aggregation |   multi_hop_arithmetic |   multi_hop_temporal |   partial |   scope |   stale_data |   temporal_reasoning |   unit_conversion |
|:------------------------------------------|---------------------:|--------------:|----------------------:|-------------:|--------------:|-------------------:|----------------:|---------------:|------------------------:|-----------------------:|---------------------:|----------:|--------:|-------------:|---------------------:|------------------:|
| team/fault_researcher                     |                0.000 |         0.167 |                 0.333 |        0.333 |         0.000 |              0.000 |           0.200 |          0.000 |                   0.200 |                  0.400 |                0.571 |     0.000 |   0.250 |        0.400 |                0.000 |             0.000 |
| team+opt+guardian/fault_researcher        |                0.600 |         0.667 |                 1.000 |        0.333 |         0.000 |              0.333 |           0.400 |          0.667 |                   0.400 |                  0.467 |                0.429 |     0.600 |   0.500 |        0.600 |                0.200 |             0.667 |
| team+opt+guardian+critic/fault_researcher |                0.600 |         0.667 |                 0.000 |        0.333 |         0.250 |              0.333 |           0.500 |          0.333 |                   0.400 |                  0.533 |                0.429 |     0.200 |   0.750 |        0.800 |                0.200 |             0.667 |
