# Data and training protocol

## Image sources and paths

Obtain the original data under each provider's terms. The compact manifests contain only partition metadata. The path in each record starts at the domain folder. A directory alias can accommodate a different archive layout. Keep class and filename case unchanged.

| Benchmark | Classes | A1 | A2 | V | T | Example path below the data root |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [DomainNet100](https://ai.bu.edu/M3SDA/) | 100 | 27,762 | 27,579 | 28,064 | 47,942 | `clipart/aircraft_carrier/clipart_001_000012.jpg` |
| [OfficeHome](https://www.hemanthdv.org/officeHomeDataset.html) | 65 | 3,076 | 3,034 | 3,107 | 3,093 | `Art/Alarm_Clock/00002.jpg` |
| [PACS](https://domaingeneralization.github.io/) | 7 | 1,722 | 1,740 | 1,789 | 3,008 | `art_painting/dog/pic_055.jpg` |
| [Office31](https://faculty.cc.gatech.edu/~judy/domainadapt/) | 31 | 801 | 823 | 847 | 837 | `amazon/back_pack/frame_0001.jpg` |

Each task uses its complete class vocabulary, with the first 100 class indices retained for DomainNet. Domain order and label indices are fixed in [datasets.json](datasets.json). Every domain is one client. The four tasks have separate label spaces.

## Frozen partitions

Each `*.csv.xz` is a UTF-8 CSV compressed with XZ. Read with Python's `lzma.open(path, "rt")`. Fields are `relative_path,class_id,group,partition`. Group numbers are anonymous global identifiers, assigned after splitting. All tasks together contain 155,224 image entries. Run `python -m fedrival.protocol` from the repository root to verify the files.

The original inventory joined source identities, repeated sample identifiers and identical file contents into connected groups before partitioning. Groups touching a historical test example stayed in T. For other groups, the first 16 hex digits of SHA-256 over the UTF-8 string `20261028|original_group_id`, interpreted as an integer modulo 100, determined A1 (0–24), A2 (25–49), the reserved partition (50–74) or V (75–99). Use the released assignments directly. Renumbered group IDs cannot reconstruct the original hash input.

Only included real images from A1, A2, V and T are listed. The unused reserve, exact train/test duplicate exclusions, conflicting content-label groups and synthetic examples are outside the released evaluation. Training uses A = A1 ∪ A2. A single group's members always remain in the same partition, including across tasks. The original test partitions were used previously in this research program. Replication changes classifier seeds on the same images.

[matched_pairs.csv](matched_pairs.csv) identifies the 172 matched high/low **appearance shift** class pairs. The class IDs refer to the corresponding dataset vocabulary. The original selection matched within domains on training support and zero-shot error using cross-fold CLIP appearance residuals. These are slices of T. Use all candidate labels for prediction, then average accuracy within each true class and average pairs within domain. The separate **signed separation** study uses 72 common DomainNet100 classes in six domains.

## Paired classifier

- CLIP ViT-B/16, 224 pixels, random resized crop and horizontal flip for training. Use bicubic resize, center crop and CLIP normalization for evaluation.
- The external pFedMMA model uses width 32, scale 0.001 and blocks 5–12. Only shared multimodal adapters are averaged, weighted by client training counts. Modality-specific adapters stay local.
- All domains participate for 50 rounds. Use SGD with learning rate 0.001, momentum 0.9, weight decay 0.0005 and batch size 32. Reset momentum between clients. Each client takes one local epoch or five on Office31. Drop the final incomplete batch when there is at least one full batch.
- The worker count in the archived runs was eight per loader. Set a lower value with `--workers` if shared memory is limited. Worker count affects crop randomness. The seven arrays in `sampler_states.npz` store initial PyTorch CPU sampler states for matching the original batch order. PACS seeds 4–7 use the direct seeded generator. The sampler states contain no learned weights or features.
- For the full classifier, use the earliest round with the best mean validation accuracy across clients. For fold models, use round 50. PACS uses the arithmetic mean of adapter weights over rounds 31–50 for all three models, with a separate paired control using the same average. Selection never maximizes T accuracy.

## Frozen feature interface

Each seed directory contains NPZ archives with no pickled objects. Use unit FP32 image vectors `x` and raw FP32 `logits`. The `paths` array must contain the corresponding manifest paths as NumPy strings. Each file with logits also stores a `classes` string array matching the label order. The loader checks path and class order before training.

| File | Model fitted on | Embedding rows | Logit rows |
| --- | --- | --- | --- |
| A1.npz | A1 | All A1, then all A2 | A2 only |
| A2.npz | A2 | All A1, then all A2 | A1 only |
| reference.npz | A | A in original CSV order | None |
| V.npz | A | V in CSV order | V |
| T.npz | A | T in CSV order | T |

A1 and A2 are formed by filtering the manifest without sorting. Each held-out query uses a classifier and a reference bank fitted on the opposite fold. At evaluation, V and T use the full-A classifier and bank. Do not put any of these exports in a public repository.

## Fusion

Within one client and class, average embeddings by group, then normalize the resulting vectors. Exclude the reference group when measuring same-class and competing-class support. Support is the mean similarity of up to three nearest groups. Use the strongest competing class over the entire local label set. A reference missing either side is ineligible for the rival calculations.

Keep the five highest classifier logits, with stable class-index ties. Each candidate has six confidence features, six proximity features, four zero slots and four rival features. Estimate the mean and standard deviation over all out-of-fold rows, including those with a shortlist miss. Apply a 0.01 floor to standard deviations. Only train on queries whose true label is shortlisted. Evaluate all queries.

The 20→32→1 GELU head has a zero-initialized output layer. The score combines three times the standardized logit gap with a centered, bounded adjustment. Each client minimizes cross-entropy plus 0.02 times the mean squared adjustment. Use AdamW for 24 rounds with one local epoch, learning rate 0.002, weight decay 0.001 and batch size 1,024. Preserve optimizer moments locally. Only the 705 FP32 parameters cross the server interface, with equal weight per domain. The implementation simulates the clients within one process.
