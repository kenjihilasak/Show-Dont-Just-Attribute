"""Reproduce the paper's tables from the released data.

Usage:  python analysis/reproduce_tables.py [--data data] [--boot 1000]

Prints: Table 1 (filtering funnel), Table 2 (pooled AP, all classifiers),
Appendix D (high-similarity subset) and Appendix E (mean sentence-level AP).
"""
import argparse, glob, os, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP

M = ['ig_pad', 'ig_mask', 'ig_zero', 'shap', 'shap_logit', 'attnlrp']
LANGS = ['en', 'es', 'fr', 'it']
PRIMARY = 'fr_sent_gmm_sbert_latest'

def load_tokens(data, clf, lang):
    return pd.read_csv(f'{data}/tokens/{clf}_{lang}.csv.gz', keep_default_na=False, low_memory=False)

def load_pairs(data, lang):
    return pd.read_csv(f'{data}/pairs/pairs_{lang}.csv.gz', keep_default_na=False, low_memory=False)

def table1(data):
    print('\n== Table 1: pairs retained at each step')
    tot = np.zeros(4, int)
    for l in LANGS:
        u = load_pairs(data, l)
        c = (u.wiki_predicted_label == 'complex') & (u.viki_predicted_label == 'simple')
        s = c & (pd.to_numeric(u.wiki_SMP_max_mean_uncertainty) <= .1) & (pd.to_numeric(u.viki_SMP_max_mean_uncertainty) <= .1)
        e = load_tokens(data, PRIMARY, l).source_row_id.nunique()
        row = np.array([len(u), c.sum(), s.sum(), e]); tot += row
        print(f'{l}  source={row[0]:6d} contrast={row[1]:6d} smp={row[2]:6d} eval={row[3]:5d} ({100*row[3]/row[0]:.2f}%)')
    print(f'all source={tot[0]:6d} contrast={tot[1]:6d} smp={tot[2]:6d} eval={tot[3]:5d} ({100*tot[3]/tot[0]:.2f}%)')

def table2(data):
    print('\n== Table 2: pooled AP')
    for f in sorted(glob.glob(f'{data}/tokens/*.csv.gz')):
        clf, l = os.path.basename(f)[:-7].rsplit('_', 1)
        d = load_tokens(data, clf, l)
        print(f'{clf:32s} {l} prev={d.h_i.mean():.3f} ' + ' '.join(f'{m}={AP(d.h_i, d[m]):.3f}' for m in M))

def doc_boot(df, stat, n, rng):
    docs = df.num_doc.unique(); g = dict(tuple(df.groupby('num_doc')))
    return np.percentile([stat(pd.concat([g[x] for x in rng.choice(docs, len(docs))])) for _ in range(n)], [2.5, 97.5], axis=0)

def similarity_subset(data, n, rng):
    print('\n== Appendix D: high-similarity subset (en: BGE >= .80; es/fr/it: LaBSE >= .70; all <= .95)')
    for l in LANGS:
        d = load_tokens(data, PRIMARY, l)
        p = load_pairs(data, l)[['source_row_id', 'alignment_score', 'labse_cosine']]
        d = d.merge(p, on='source_row_id', how='left')
        col, lo = ('alignment_score', .80) if l == 'en' else ('labse_cosine', .70)
        q = d[(pd.to_numeric(d[col]) >= lo) & (pd.to_numeric(d[col]) <= .95)]
        ap = {m: AP(q.h_i, q[m]) for m in M}; best = max(['ig_mask', 'ig_zero'], key=ap.get)
        ci = doc_boot(q, lambda b: [100*(AP(b.h_i, b.shap)-AP(b.h_i, b[best])), 100*(AP(b.h_i, b.attnlrp)-AP(b.h_i, b[best]))], n, rng)
        print(f'{l} pairs={q.source_row_id.nunique()} prev={q.h_i.mean():.3f} best_ig={ap[best]:.3f} shap={ap["shap"]:.3f} attnlrp={ap["attnlrp"]:.3f} '
              f'SHAP-IG [{ci[0][0]:+.1f},{ci[1][0]:+.1f}] AttnLRP-IG [{ci[0][1]:+.1f},{ci[1][1]:+.1f}]')

def sentence_level(data, n, rng):
    print('\n== Appendix E: mean sentence-level AP (sentences with both classes)')
    for l in LANGS:
        d = load_tokens(data, PRIMARY, l)
        rows = [dict(num_doc=g.num_doc.iloc[0], **{m: AP(g.h_i, g[m]) for m in M})
                for _, g in d.groupby('source_row_id') if 0 < g.h_i.sum() < len(g)]
        r = pd.DataFrame(rows); mean = r[M].mean(); best = max(['ig_mask', 'ig_zero'], key=mean.get)
        ci = doc_boot(r, lambda b: [100*(b.shap-b[best]).mean(), 100*(b.attnlrp-b[best]).mean()], n, rng)
        print(f'{l} pairs={len(r)} ' + ' '.join(f'{m}={mean[m]:.3f}' for m in M) +
              f' SHAP-IG [{ci[0][0]:+.1f},{ci[1][0]:+.1f}] AttnLRP-IG [{ci[0][1]:+.1f},{ci[1][1]:+.1f}]')

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--data', default='data'); a.add_argument('--boot', type=int, default=1000)
    a.add_argument('--skip-boot', action='store_true', help='only Tables 1 and 2')
    args = a.parse_args(); rng = np.random.default_rng(0)
    table1(args.data); table2(args.data)
    if not args.skip_boot:
        similarity_subset(args.data, args.boot, rng); sentence_level(args.data, args.boot, rng)
