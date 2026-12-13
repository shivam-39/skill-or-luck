# e7_combined

Finding: Raw fixed-n test needs 200,913 hands for 5 bb/100; the best valid stack (SPRT, both reducers, power 0.810) needs 123,232: a 1.63x saving (1.68x against a raw fixed-n test at the same power). Naive Bayesian stopping (P>0.95) needs 139,674 hands but has Type I 0.19; calibrated to Type I 0.04 (P>0.99) it needs 225,236 hands with power 1.00.

Source: ground_truth, commit 7de34d2
