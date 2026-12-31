import pandas as pd, glob, json, numpy as np
P1=['MEND154','MEND156','MEND157','MEND158','MEND159','MEND160','MEND161','MEND162']
SC={'log':('pearson_log1p','rho_PO_pearson_log1p','rho_OT_log1p_exact'),'prop':('pearson_tilde','rho_PO_pearson_tilde','rho_OT_spotnorm')}
R='outputs/results_hest_prad_all'; sets={}
for sc,(m,po,ot) in SC.items():
    d=pd.concat([pd.read_csv(f).assign(sid=f.split('results_')[-1].split('_')[0]) for f in glob.glob(f'{R}/per_gene_results_*_{m}_finetuned.csv')])
    rej=d.reject_fdr_5pct.astype(bool); below=rej&(d[po]<=d[ot]); above=rej&(d[po]>d[ot]); p1=d.sid.isin(P1)
    per=below.groupby(d.sid).sum(); pct=100*below.groupby(d.sid).mean()
    print(sc,'pairs',len(d),'flag',below.sum(),f'{100*below.mean():.2f}%','slides>=1',(per>0).sum(),'none',(per==0).sum(),'above',above.sum(),
          'above<0.15',f'{(d[ot][above]<0.15).mean():.2f}','pt1',f'{100*below[p1].mean():.1f}','pt2',f'{100*below[~p1].mean():.1f}',
          'median rhoOT',f'{d[ot].median():.2f}','pct per slide range',f'{pct.min():.1f}-{pct.max():.1f}')
    print('  top',per.sort_values(ascending=False).head(5).to_dict())
    sets[sc]=set(zip(d.sid[below],d.gene_symbol[below]))
    if sc=='log':
        g=d[d.sid=='MEND151'].set_index('gene_symbol')
        for gene in ['EPCAM','FOXA1','CDH1','PTPRF','KLK3','AR','ACPP','MSMB']:
            if gene in g.index: r=g.loc[gene]; print('  MEND151',gene,round(r[po],2),round(r[ot],2),'mean',round(r.mean_count,2),'rej',bool(r.reject_fdr_5pct))
print('both',len(sets['log']&sets['prop']))
for gene in ['EPCAM','FOXA1','CDH1','PTPRF']: print(gene,'prop-flag MEND151',('MEND151',gene) in sets['prop'],'log',('MEND151',gene) in sets['log'])
nsp=[json.load(open(f))['n_spots'] for f in glob.glob(f'{R}/summary_*_pearson_log1p_finetuned.json')]; print('spots',sum(nsp),min(nsp),max(nsp))
C=pd.concat([pd.read_csv(f).assign(sc='log' if 'log1p' in f else 'prop') for f in glob.glob('outputs/results_csplit_all/per_gene_*_pearson_*.csv')])
for sc in ['log','prop']:
    g=C[C.sc==sc]; f=g.reject_below_diag.astype(bool); nr=~g.reject_fdr_5pct.astype(bool)
    print('csplit',sc,'pairs',len(g),'halfflag',f.sum(),f'{100*f.mean():.1f}%','win flagged',f'{100*g.heldout_win[f].mean():.1f}','win notrej',f'{100*g.heldout_win[nr].mean():.1f}')
