# Multimodal Fusion Literature Review

## Classical fusion levels

Early fusion combines raw or low-level features before one model. It can capture interactions but is sensitive to heterogeneous scales and missing modalities.

Late fusion trains unimodal models and combines predictions. It is robust and interpretable but can miss feature-level interactions.

Intermediate/hybrid fusion aligns learned representations in latent space and adds a fusion head. It is the most defensible candidate for a future paired experiment.

## Mechanisms

| Mechanism | Principle | Advantage | Limitation |
|---|---|---|---|
| Concatenation | Join representations | Simple | Ignores learned interaction structure |
| Weighted sum/product | Combine logits or representations | Low cost | Requires calibrated scales |
| GMU | Learns modality gates | Missing-modality adaptation | Can overfit |
| FiLM | One representation conditions another | Explicit feature modulation | Pairing required |
| TFN | Cartesian product of representations | Captures high-order interactions | High parameters/cost |
| LMF | Low-rank TFN approximation | Lower cost than TFN | Approximation loss |
| MCB/MFB | Bilinear pooling with compact projections | Expressive compact interactions | Tuning and implementation complexity |
| Cross-attention | Attend modality tokens to each other | Rich token interaction | Compute-heavy |
| Multimodal Transformers | Joint token sequence | Strong contextual fusion | Large data/hardware |
| Attention Bottlenecks | Restrict cross-modal exchange through bottleneck tokens | Control over cost | Can discard information |
| CLIP-like contrastive | Align shared representation spaces | Strong retrieval/alignment | Needs aligned pairs |
| Graph fusion | Fuse entities/relations | Explicit structure | Graph construction uncertainty |

## Challenges

- Heterogeneous text and occupational representations
- Semantic rather than verified alignment
- Missing modalities
- Modality imbalance
- Compute cost
- Interpretability
- Candidate-level leakage and invalid pseudo-pairs

## Project-specific conclusion

There is no valid candidate-level ground truth. The first design should be a text-only baseline plus O*NET retrieval context. Intermediate/hybrid fusion becomes appropriate only after verified paired candidate data is available.
