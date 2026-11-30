# Paired R@5: hybrid_rerank:bge-base vs alternatives (e1-train-local)

n = 1697 citations with gold evidence; paired bootstrap 95% CIs (citations; articles as clusters).

| A − B | R@5 A | R@5 B | difference | 95% CI | cluster CI |
|---|---|---|---|---|---|
| hybrid_rerank:bge-base − hybrid:bge-base | 0.480 | 0.505 | -0.025 | [-0.048, -0.001] | [-0.049, -0.002] |
| hybrid_rerank:bge-base − dense:bge-base | 0.480 | 0.509 | -0.029 | [-0.052, -0.005] | [-0.054, -0.002] |
