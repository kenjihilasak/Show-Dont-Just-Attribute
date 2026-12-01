# Show, Don't Just Attribute: Grounding Interpretability Scores in Human Edits

Data and code for the paper *Show, Don't Just Attribute: Grounding Interpretability Scores in Human Edits* (Hilasaca, Khallaf and Sharoff).

The paper asks whether token attributions from sentence-complexity classifiers rank the words that are edited between Wikipedia and Vikidia above the words that are kept. It compares Integrated Gradients (three baselines), SHAP (probability and logit) and AttnLRP in English, Spanish, French and Italian.

## Contents

```
data/
  pairs/pairs_{en,es,fr,it}.csv.gz      all 102,923 aligned Wikipedia–Vikidia sentence pairs,
                                        with classifier predictions, MC Dropout uncertainty (SMP)
                                        and sentence-alignment similarity
  tokens/{classifier}_{lang}.csv.gz     evaluated source tokens (common universe, 9,571 pairs):
                                        edit label and attribution score of every method
analysis/
  reproduce_tables.py                   reproduces Table 1, Table 2 and Appendices D–E from data/
code/
  word_align_simalign.py                word alignment of sentence pairs (SimAlign, IterMax, XLM-R large)
  uncertainty_filter/data_pipeline/     classifier scoring with MC Dropout and confident-pair filtering
  uncertainty_filter/observed_edit_plausibility/
                                        edit labels, IG / SHAP / AttnLRP attribution, evaluation and plots
```

## Quick start

```bash
pip install -r requirements.txt
python analysis/reproduce_tables.py            # all tables, with document-bootstrap intervals
python analysis/reproduce_tables.py --skip-boot   # Tables 1 and 2 only, in about a minute
```

## Data

### `data/pairs/pairs_{lang}.csv.gz`

One row per sentence pair before filtering.

| Column | Meaning |
|---|---|
| `source_row_id`, `num_doc` | Pair and document identifiers |
| `wiki_text`, `viki_text` | Wikipedia sentence and aligned Vikidia sentence |
| `{wiki,viki}_predicted_label`, `{wiki,viki}_prob_complex` | Deterministic prediction of the primary classifier |
| `{wiki,viki}_SMP_max_mean_uncertainty` | Sampled Max Probability uncertainty from 20 MC Dropout passes |
| `alignment_score` | Similarity used by the sentence aligner (BGE-M3 for English, LaBSE for es/fr/it) |
| `labse_cosine` | LaBSE cosine for all languages (available for confident pairs) |

A pair is retained when the Wikipedia sentence is predicted *complex*, the Vikidia sentence *simple*, and both have SMP ≤ 0.1.

### `data/tokens/{classifier}_{lang}.csv.gz`

One row per evaluable source token (spaCy token; punctuation, whitespace and special tokens excluded).

| Column | Meaning |
|---|---|
| `source_row_id`, `num_doc`, `doc_name` | Pair and document identifiers |
| `wiki_token_idx`, `wiki_token`, `wiki_lemma`, `wiki_pos`, `wiki_is_stop`, `wiki_token_start`, `wiki_token_end` | spaCy token and character span |
| `edit_label`, `edit_event_type` | Alignment-derived edit event (deletion, lexical/function substitution, expansion, inflection change, retained) |
| `h_i` | Binary observed-edit label: 1 if deleted, substituted with a different lemma, or expanded |
| `ig_pad`, `ig_mask`, `ig_zero` | Integrated Gradients with padding, `[MASK]` and zero baselines (complex-class logit) |
| `shap`, `shap_logit` | Partition SHAP on the complex-class probability and logit |
| `attnlrp` | AttnLRP relevance of the complex-class logit |

Subword or segment scores are mapped to a spaCy token as the signed sum of all pieces whose character spans overlap it.

Classifiers (Hugging Face):

| File prefix | Model | Evaluated languages |
|---|---|---|
| `fr_sent_gmm_sbert_latest` (primary) | `hannah-khallaf/fr-Sent-GMM-sbert-latest` | en, es, fr, it |
| `en_intersection_ct_ntm_gmm_12_1` | `hannah-khallaf/english-sent-intersection-ct-ntm-gmm-12-1` | es, fr, it |
| `en_sent_ls_gmm_sbert_4_12` | `hannah-khallaf/en-sent-ls-gmm-sbert-4-12` | es, fr, it |
| `fr_sent_ls_gmm_bert_30_11` | `hannah-khallaf/fr-sent-ls-gmm-bert-30-11` | en, es, it |

Robustness classifiers are evaluated without their training language.

## Pipeline

1. **Sentence alignment.** Wikipedia and Vikidia articles are aligned with [SentAlign](https://github.com/steinst/SentAlign) using the language-specific thresholds of [Align and Shine](https://aclanthology.org/2026.bucc-1.8/) (Hilasaca et al., 2026; code at [kenjihilasak/Align-and-Shine](https://github.com/kenjihilasak/Align-and-Shine)). This step is not included here.
2. **Uncertainty filtering.** `code/uncertainty_filter/data_pipeline/score_wiki_viki_uncertainty.py` and `filter_confident_pairs.py`.
3. **Word alignment.** `code/word_align_simalign.py`.
4. **Edit labels and attributions.** `code/uncertainty_filter/observed_edit_plausibility/` (`ig.py`, `ig_baseline_sensitivity.py`, `shap.py`, `attention_lrp.py`).
5. **Evaluation.** `compare_methods.py`, `pos_diagnostics.py`, `plot_pr_curves.py`, and `analysis/reproduce_tables.py`.

The scripts in `code/` are provided as used for the paper. Step 2 imports the MC Dropout helpers of the `uncertainty_benchmark` package from [To Predict or Not to Predict](https://github.com/Nouran-Khallaf/To-Predict-or-Not-to-Predict) (Khallaf and Sharoff, LREC 2026):

```bash
pip install git+https://github.com/Nouran-Khallaf/To-Predict-or-Not-to-Predict.git
```

## Citation

```bibtex
@misc{hilasaca-etal-2026-show,
  title  = {Show, Don't Just Attribute: Grounding Interpretability Scores in Human Edits},
  author = {Hilasaca, Luis Kenji and Khallaf, Nouran and Sharoff, Serge},
  year   = {2026}
}
```

## License

Code is released under the Apache License 2.0 (see `LICENSE`). Sentence text in `data/` comes from Wikipedia and Vikidia, both under CC BY-SA, and follows that license.
