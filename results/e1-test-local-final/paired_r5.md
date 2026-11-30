# Paired R@5: hybrid_rerank:bge-base vs alternatives (e1-test-local-final)

n = 487 citations with gold evidence; paired bootstrap 95% CIs (citations; articles as clusters).

| A − B | R@5 A | R@5 B | difference | 95% CI | cluster CI |
|---|---|---|---|---|---|
| hybrid_rerank:bge-base − hybrid:bge-base | 0.491 | 0.520 | -0.029 | [-0.070, +0.012] | [-0.077, +0.016] |
| hybrid_rerank:bge-base − dense:bge-base | 0.491 | 0.544 | -0.053 | [-0.097, -0.010] | [-0.120, +0.004] |
