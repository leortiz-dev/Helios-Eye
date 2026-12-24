# 0002. Greedy k-center coreset with random projection

## Context
The PatchCore memory bank for MVTec AD categories holds on the order of 10^5 to 10^6 patch
features of 1536 dimensions. Exact nearest-neighbor search at inference is too slow.

## Decision
Subsample the memory with greedy k-center selection, computing distances on a
Johnson-Lindenstrauss random projection to 128 dimensions.

## Alternatives considered
- Random subsampling: cheap, but drops rare normal patterns and raises false positives.
- Exact k-center in full dimension: correct but dominated by distance computation cost.
- Learned or clustering-based selection (k-means): harder to justify and less deterministic.

## Consequences
- Selection is deterministic for a fixed seed, which makes experiments reproducible.
- Projection introduces approximation error; the ablation on projection_dim will quantify it.