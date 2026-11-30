# Paired R@5: hybrid_rerank:bge-base vs alternatives (e1-dev-local)

n = 255 citations with gold evidence; paired bootstrap 95% CIs (citations; articles as clusters).

| A − B | R@5 A | R@5 B | difference | 95% CI | cluster CI |
|---|---|---|---|---|---|
| hybrid_rerank:bge-base − hybrid:bge-base | 0.592 | 0.584 | +0.008 | [-0.047, +0.059] | [-0.019, +0.037] |
| hybrid_rerank:bge-base − dense:bge-base | 0.592 | 0.580 | +0.012 | [-0.043, +0.059] | [-0.047, +0.077] |
