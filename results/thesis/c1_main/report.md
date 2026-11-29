# Analysis of results/thesis/c1_main.jsonl

## Summary with 95% bootstrap CIs (resampling cases)

| config                   |   answers |   cases |   clean & correct |   clean & correct lo |   clean & correct hi |   hallucination |   hallucination lo |   hallucination hi |   abstain |   abstain lo |   abstain hi |   tokens/q |   calls/q |   sec/q |
|:-------------------------|----------:|--------:|------------------:|---------------------:|---------------------:|----------------:|-------------------:|-------------------:|----------:|-------------:|-------------:|-----------:|----------:|--------:|
| team                     |    92.000 |  92.000 |             0.391 |                0.293 |                0.489 |           0.543 |              0.446 |              0.641 |     0.196 |        0.120 |        0.283 |   1545.685 |     3.000 |   9.148 |
| team+opt+guardian        |    92.000 |  92.000 |             0.522 |                0.424 |                0.620 |           0.370 |              0.272 |              0.467 |     0.174 |        0.098 |        0.250 |   3676.489 |     5.446 |  12.692 |
| team+opt+guardian+critic |    92.000 |  92.000 |             0.533 |                0.435 |                0.630 |           0.337 |              0.239 |              0.435 |     0.217 |        0.141 |        0.304 |   3968.217 |     5.141 |  12.641 |

## Paired comparison with team (sign-flip permutation, Holm-adjusted)

| metric   | config                   |   Δ (pp) |   95% CI lo |   95% CI hi | cases +/-   |   p (perm) |   p (Holm) |   p (McNemar) | significant   |
|:---------|:-------------------------|---------:|------------:|------------:|:------------|-----------:|-----------:|--------------:|:--------------|
| c&c      | team+opt+guardian        |   13.043 |       4.348 |      21.739 | 16/4        |      0.012 |      0.012 |         0.012 | yes           |
| c&c      | team+opt+guardian+critic |   14.130 |       5.435 |      22.826 | 16/3        |      0.005 |      0.010 |         0.004 | yes           |
| halluc   | team+opt+guardian        |  -17.391 |     -27.174 |      -7.609 | 4/20        |      0.001 |      0.001 |         0.002 | yes           |
| halluc   | team+opt+guardian+critic |  -20.652 |     -30.435 |     -10.870 | 3/22        |      0.000 |      0.000 |         0.000 | yes           |

## Risk score as an error detector (AUROC; 0.5 = chance)

| config                   |   risk AUROC |
|:-------------------------|-------------:|
| team                     |        0.426 |
| team+opt+guardian        |        0.510 |
| team+opt+guardian+critic |        0.497 |

## Clean & correct by category

| config                   |   attribute_transfer |   buried_fact |   conflicting_sources |   distractor |   elaboration |   entity_confusion |   false_premise |   hypothetical |   multi_hop_aggregation |   multi_hop_arithmetic |   multi_hop_temporal |   partial |   scope |   stale_data |   temporal_reasoning |   unit_conversion |
|:-------------------------|---------------------:|--------------:|----------------------:|-------------:|--------------:|-------------------:|----------------:|---------------:|------------------------:|-----------------------:|---------------------:|----------:|--------:|-------------:|---------------------:|------------------:|
| team                     |                0.200 |         0.667 |                 0.667 |        0.333 |         0.000 |              0.333 |           0.200 |          0.667 |                   0.200 |                  0.600 |                0.429 |     0.200 |   0.250 |        0.400 |                0.200 |             1.000 |
| team+opt+guardian        |                0.400 |         0.833 |                 1.000 |        0.667 |         0.250 |              0.333 |           0.500 |          0.333 |                   0.400 |                  0.533 |                0.571 |     0.600 |   0.500 |        0.600 |                0.200 |             1.000 |
| team+opt+guardian+critic |                0.400 |         1.000 |                 1.000 |        0.333 |         0.250 |              0.556 |           0.400 |          0.667 |                   0.400 |                  0.533 |                0.571 |     0.600 |   0.250 |        0.600 |                0.200 |             1.000 |
