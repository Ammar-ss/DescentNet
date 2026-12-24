# DescentNet trained on three different splits: AoP on the same 501 IUGC Testing images

| model | images | AoP error, mean abs (deg) | median abs (deg) | mean signed (deg) | landmark error (px) | Wilcoxon p vs seed42 |
|---|---|---|---|---|---|---|
| DescentNet split seed1 | 501 | 63.75 | 60.42 | -63.75 | 51.10 | <0.001 |
| DescentNet split seed2 | 501 | 62.12 | 59.23 | -62.08 | 51.18 | <0.001 |
| DescentNet split seed42 (the main model) | 501 | 5.11 | 3.57 | -1.99 | 6.26 |  |
