# latentpedia-shard-proto — numbers

| claim (Discussion #2) | measurement | value |
| --- | --- | --- |
| (i) leiden minimizes cut edges by construction | cut fraction of undirected simple edges | 22.2316% |
| | cut edges / total edges | 165,595,179 / 744,862,512 |
| | leiden communities | 295,152 |
| (ii) only boundary mass crosses the wire | boundary bytes per round | 1.35 GiB |
| | total boundary bytes, all rounds | 94.48 GiB |
| | vs shipping the whole CSR (11.10 GiB) | 851.231422% |
| (iii) distributed PPR is competitive | iterations to converge | 70 |
| | distributed wall time | 3057.3 s |
| | monolithic GDS_PPR wall time | 234.3 s |
| | speedup | 0.08× |
| (iv) digit-for-digit accuracy | top-25 order identity | PASS |
| | 6dp value match | PASS |
| | max abs delta | 7.705e-14 |
| (v) viewpoint concentration | top shard's share of PPR mass | 43.44% |

Anchor set: A1_tol1e-9  anchors=[0]  
Ground-truth tolerance: 1e-09

## per-shard PPR mass

| shard | mass | fraction | nodes with mass |
| --- | --- | --- | --- |
| 0 | 0.434395239 | 43.4395% | 20,044,192 |
| 1 | 0.030537506 | 3.0538% | 14,459,630 |
| 2 | 0.047570815 | 4.7571% | 9,516,097 |
| 3 | 0.059552759 | 5.9553% | 9,516,097 |
| 4 | 0.070519020 | 7.0519% | 9,516,097 |
| 5 | 0.177270683 | 17.7271% | 9,516,097 |
| 6 | 0.138329183 | 13.8329% | 9,516,097 |
| 7 | 0.041824796 | 4.1825% | 9,516,097 |
