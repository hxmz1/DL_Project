# Precise Future Fusion Architecture Proposal

## Status

This is an architecture proposal only. It is not implemented, trained, or evaluated.

## Diagram

```text
CV text -> Text encoder -> h_t -> W_t -> z_t
Optional structured candidate features -> MLP -> h_s -> W_s -> z_s
z_t, z_s -> gated/concatenation fusion -> classifier -> class probabilities
O*NET retrieval context -> auxiliary encoder/context -> optional text conditioning
```

## Dimensions

- Text encoder output: `h_t ∈ R^768`
- Projected text: `z_t ∈ R^256`
- Structured vector: `x_s ∈ R^d_s`
- Projected structured: `z_s ∈ R^128`
- Concatenated vector: `z ∈ R^(384)`
- Gated vector: `z ∈ R^256`
- Kaggle outputs: 24 classes

## Equations

`h_t = TextEncoder(x_t)`

`z_t = W_t h_t + b_t`

`h_s = MLP(x_s)`

`z_s = W_s h_s + b_s`

Concatenation:

`z = [z_t || z_s]`

Gated:

`g = sigmoid(W_g [z_t || z_s] + b_g)`

`z = g ⊙ z_t + (1-g) ⊙ z_s`

Prediction:

`p(y|x_t,x_s) = softmax(W_c z+b_c)`

## Pseudocode

```text
text_repr = text_encoder(cv_text)
text_latent = text_projection(text_repr)
if structured_features_available:
    struct_latent = mlp(structured_features)
    fused = concat(text_latent, struct_latent)
else:
    fused = text_latent
logits = classifier(fused)
return softmax(logits)
```

## Training

Use cross-entropy, AdamW, seed 42, candidate-ID group splits, early stopping, macro-F1 model selection, and class weighting only after measuring distribution. A verified O*NET contrastive auxiliary loss may be added for aligned pairs.

## Missing modalities

Use modality masks and text-only fallback. Never fill a missing candidate feature with a fabricated O*NET assignment.

## Baselines and ablations

- Text-only model
- Structured-only model
- Late-fusion model
- Simple concatenation baseline
- Gated intermediate baseline
- Ablations removing O*NET context and structured branches

## Evaluation

Use candidate-ID holdout splits; accuracy, macro-F1, per-class precision/recall, calibration, confusion matrices, leakage checks, and runtime/memory records.
