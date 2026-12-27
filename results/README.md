# Aggregate measurements

These are measurements from our runs. All accuracy, macro-F1 and gain columns are on the 0–100 scale unless specified. No file contains per-image outcomes, image embeddings or fitted parameters.

| File | Unit and use |
| --- | --- |
| [accuracy.csv](accuracy.csv) | One row per domain and method. The three seed columns reconstruct the main comparison across 17 domains. |
| [pairs.csv](pairs.csv) | Domain-balanced accuracy on each side of the 172 matched appearance-shift pairs by classifier seed. Each prediction uses the entire label vocabulary. |
| [pilot.csv](pilot.csv) | Two training-fold separation residuals, their average and excess validation error for each of the 432 supported DomainNet100 cells. The separation columns use cosine units. |
| [retrieval.csv](retrieval.csv) | Within-checkpoint comparisons by split, classifier seed, dataset and method. The reader can recompute the overall means by averaging datasets. |
| [ablation.csv](ablation.csv) | Accuracy for the paired classifier, branch ablations and local training with seeds 4–7. |
| [separation_seeds.csv](separation_seeds.csv) | Full and confidence-plus-proximity accuracy and changes by relative-separation tertile and seed. |
| [separation.csv](separation.csv) | Cell-balanced estimates and 95% intervals for the rival-evidence comparison. The stored contrast is high minus low. Reverse its sign and exchange the interval endpoints for low minus high. |

## How to interpret the rows

The paired classifier uses the exact deployment weights on which FedRival operates. Standard pFedMMA in the main comparison uses its own validation rule. The paired PACS model uses the mean of the last 20 adapter states. In the retrieval and ablation files, `base` is the paired classifier, `full` or `avg_full` is FedRival, `cn` or `avg_near` removes rival evidence, and `cd` or `avg_pair` removes visual proximity. The remaining retrieval controls are standard kNN (`knn`), a training-free cache rule (`tip`) and validation-tuned kNN (`tuned`). The confidence-only head is `avg_conf`. The `individual` heads use no server.

Each classifier seed averages the metrics of three scoring heads. Compute equal-domain means within each benchmark, then an equal-benchmark mean for each classifier seed. Report the sample standard deviation across those seeds. Run `python -m fedrival.summary` to check the headline values with the Python standard library.

The separation study sorts 72 classes within each of six domains by signed training residual. Each tertile contains 24 classes per domain. Gains measure the change when adding rival evidence to confidence and similarity. The intervals resample 72 class identities jointly across domains 10,000 times with the original groups and weights fixed. The released interval endpoints come from that analysis. Re-estimating the intervals requires intermediate cell-level measurements.

## Reproduction checks

The public feature code was compared with the archived training and validation inputs of Office31, classifier seed 4. In the CPU replay, one validation candidate's third-neighbor identity changed at a near tie. That candidate trailed by more than two standardized units. Applying the archived heads to the recomputed features reproduced every validation and test decision across three heads. CPU training and CUDA training use different random permutations.

The public drift implementation was also checked on the eight training folds from DomainNet100 seeds 4–7. The largest absolute deviation from the archived 432-cell panel was below 0.000001.
