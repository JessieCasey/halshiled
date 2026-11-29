# Analysis of results/thesis/c3_hotpot.jsonl

## Summary with 95% bootstrap CIs (resampling cases)

| config                   |   answers |   cases |   clean & correct |   clean & correct lo |   clean & correct hi |   hallucination |   hallucination lo |   hallucination hi |   abstain |   abstain lo |   abstain hi |   tokens/q |   calls/q |   sec/q |
|:-------------------------|----------:|--------:|------------------:|---------------------:|---------------------:|----------------:|-------------------:|-------------------:|----------:|-------------:|-------------:|-----------:|----------:|--------:|
| team                     |   100.000 | 100.000 |             0.490 |                0.390 |                0.590 |           0.300 |              0.210 |              0.390 |     0.000 |        0.000 |        0.000 |   1745.560 |     3.000 |   7.954 |
| team+opt+guardian        |   100.000 | 100.000 |             0.480 |                0.380 |                0.580 |           0.300 |              0.210 |              0.390 |     0.050 |        0.010 |        0.100 |   3868.950 |     4.680 |  10.798 |
| team+opt+guardian+critic |   100.000 | 100.000 |             0.560 |                0.460 |                0.660 |           0.210 |              0.130 |              0.290 |     0.040 |        0.010 |        0.080 |   6392.240 |     5.010 |  10.584 |

## Paired comparison with team (sign-flip permutation, Holm-adjusted)

| metric   | config                   |   Δ (pp) |   95% CI lo |   95% CI hi | cases +/-   |   p (perm) |   p (Holm) |   p (McNemar) | significant   |
|:---------|:-------------------------|---------:|------------:|------------:|:------------|-----------:|-----------:|--------------:|:--------------|
| c&c      | team+opt+guardian        |   -1.000 |      -9.000 |       7.000 | 7/8         |      1.000 |      1.000 |         1.000 |               |
| c&c      | team+opt+guardian+critic |    7.000 |      -1.000 |      15.000 | 13/6        |      0.166 |      0.332 |         0.167 |               |
| halluc   | team+opt+guardian        |    0.000 |      -8.000 |       8.000 | 8/8         |      1.000 |      1.000 |         1.000 |               |
| halluc   | team+opt+guardian+critic |   -9.000 |     -17.000 |      -1.000 | 5/14        |      0.067 |      0.133 |         0.064 |               |

## Risk score as an error detector (AUROC; 0.5 = chance)

| config                   |   risk AUROC |
|:-------------------------|-------------:|
| team                     |        0.524 |
| team+opt+guardian        |        0.580 |
| team+opt+guardian+critic |        0.554 |

## Clean & correct by category

| config                   |   hotpot_bridge |   hotpot_comparison |
|:-------------------------|----------------:|--------------------:|
| team                     |           0.476 |               0.562 |
| team+opt+guardian        |           0.452 |               0.625 |
| team+opt+guardian+critic |           0.571 |               0.500 |
