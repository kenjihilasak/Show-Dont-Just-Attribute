# Observed-Edit Plausibility Package

This package owns attribution generation, token-space evaluation, method
comparison, diagnostics, and report refresh for the observed-edit plausibility
protocol.

| Module | Responsibility |
|---|---|
| `ig` | Manual embedding-space Integrated Gradients |
| `gradient_shap` | Manual embedding-space GradientSHAP with PAD, MASK, or independent simple-sentence references |
| `shap` | SHAP PartitionExplainer over a text-classification pipeline |
| `attention_lrp` | Attention-aware LRP over LXT-patched BERT backward rules |
| `common` | Shared data, label, alignment, validation, and metric API |
| `compare_methods` | Configurable common-universe comparison, including IG and GradientSHAP reference variants |
| `compare_model_robustness_plausibility` | IG/SHAP comparison across classifier checkpoints |
| `plot_pr_curves` | IG-only and five-language IG-vs-SHAP PR curves |
| `pos_diagnostics` | POS-conditioned IG-vs-SHAP diagnostics |
| `refresh_reports` | JSON/Markdown refresh from saved CSV outputs |
| `build_gradient_methods_rebuttal` | Data-grounded paper/rebuttal note |

All default outputs are written below:

```text
reports/uncertainty_filtering/<run_id>/observed_edit_plausibility/
```

AttnLRP token outputs live in `methods/attention_lrp/`. Its derived dependency
and subtree aggregation is owned by
`cross_analysis/analyze_attention_lrp_syntax.py` and writes to
`reports/uncertainty_filtering/<run_id>/cross_analysis/attention_lrp_syntax/`.

GradientSHAP reference variants write to `methods/gradient_shap/` (PAD),
`methods/gradient_shap_mask/`, and
`methods/gradient_shap_simple_distribution/`. The corpus-reference condition
draws only from independent same-language strict-confidence Vikidia-simple
sentences, excludes the current source row, and records pool hashes and selected
row IDs for reproducibility.

Use module execution with `PYTHONPATH=src`; direct execution of files inside
this package is not the supported interface.
