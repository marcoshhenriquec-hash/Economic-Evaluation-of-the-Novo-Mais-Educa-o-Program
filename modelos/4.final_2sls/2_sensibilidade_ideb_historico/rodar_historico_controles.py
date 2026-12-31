"""Historico financeiro PNME e sensibilidade ao IDEB 2015/2017.

Mantem BF/Censo 2017, PNME financeiro 2018 e IDEB 2019. Linhas BF
mantidas, ausencias excluidas e corte estrito >50%. Sem argumentos,
usa as bases candidatas em dados/. --dados permite reconstruir da fonte.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy import stats
from calculo_iv import ols_hc1, iv_hc1

ROOT=Path(__file__).resolve().parent
MONTHS=['JANAIRO','FEVEREIRO','MARCO','ABRIL','MAIO','JUNHO','JULHO','AGOSTO','SETEMBRO','OUTUBRO','NOVEMBRO','DEZEMBRO']
KEY=['CO_ENTIDADE','ANO']
CASES=[
 ('referencia_2017',2017,False,'disponivel_2017'),
 ('2017_comum',2017,False,'comum_2015_2017'),
 ('2015_comum',2015,False,'comum_2015_2017'),
 ('2017_comum_historico',2017,True,'comum_2015_2017'),
 ('2015_comum_historico',2015,True,'comum_2015_2017'),
 ('2015_disponivel',2015,False,'disponivel_2015'),
 ('2015_disponivel_historico',2015,True,'disponivel_2015'),
]


def read(path,sep=','):
    d=pd.read_csv(path,sep=sep,encoding='utf-8-sig',dtype={'CO_ENTIDADE':'string','INEP_ESCOLA':'string'})
    d=d.loc[:,~d.columns.str.startswith('Unnamed:')].rename(columns={'NU_ANO_CENSO':'ANO','INEP_ESCOLA':'CO_ENTIDADE'})
    d['CO_ENTIDADE']=d.CO_ENTIDADE.str.strip().str.replace(r'\.0$','',regex=True).str.zfill(8)
    return d


def unique(d,keys,name):
    if d.duplicated(keys).any():raise ValueError(f'{name}: chave repetida')


def prepare(folder):
    names=['2017_a_2019_pbf.csv','censo_escolar_2015_2019.csv',
           'escolas_pnme_dedup_co_escola_ano.csv','ideb_2015_2017_2019_wide.csv']
    paths=[folder/name for name in names]
    raw=read(paths[0],';')
    raw=raw.loc[raw.ANO.eq(2017)].copy()
    count_raw=len(raw);identical=int(raw.duplicated().sum())
    take=raw.SERIE.str.contains('ensino fundamental',case=False,na=False)
    take &= ~raw.SERIE.str.contains('não informada',case=False,na=False)
    accepted=raw.loc[take].copy()
    accepted['PEAK']=accepted[MONTHS].max(axis=1)
    agg=raw.groupby(KEY).size().rename('BF_LINHAS_BRUTAS').to_frame()
    agg['BF_NUMERADOR_2017']=accepted.groupby(KEY).PEAK.sum(min_count=1)
    censo=read(paths[1]);unique(censo,KEY,'Censo')
    censo=censo.loc[censo.ANO.eq(2017)].rename(columns={c:c+'_2017' for c in ['QT_MAT_FUND','urbana','dep_estadual','dep_municipal']})
    d=censo.merge(agg.reset_index(),on=KEY,how='left',validate='one_to_one')
    d['situacao_BF']=np.select([d.BF_LINHAS_BRUTAS.isna(),d.BF_NUMERADOR_2017.isna(),d.BF_NUMERADOR_2017.eq(0)],
        ['sem_registro_bruto','sem_serie_aceita','zero_registrado_EF'],default='positivo_registrado_EF')
    d['razao_fora_0_1']=d.BF_NUMERADOR_2017.notna()&(
        d.BF_NUMERADOR_2017.lt(0)|d.BF_NUMERADOR_2017.gt(d.QT_MAT_FUND_2017))
    d['pct_BF_2017']=d.BF_NUMERADOR_2017/d.QT_MAT_FUND_2017
    pnme=read(paths[2],';');unique(pnme,KEY,'PNME')
    if not pnme.vl_total.gt(0).all():raise ValueError('Valor financeiro nao positivo')
    for year in [2017,2018]:
        d[f'D_FINANCEIRO_{year}']=d.CO_ENTIDADE.isin(pnme.loc[pnme.ANO.eq(year),'CO_ENTIDADE']).astype(int)
    ideb=read(paths[3]);unique(ideb,KEY,'IDEB')
    wide=ideb.pivot(index='CO_ENTIDADE',columns='ANO',values=['IDEB_AI','IDEB_AF'])
    wide.columns=[f'{v}_{int(year)}' for v,year in wide.columns]
    d=d.merge(wide.reset_index(),on='CO_ENTIDADE',how='left',validate='one_to_one')
    out=ROOT/'dados';out.mkdir(exist_ok=True)
    flow=[]
    for seg in ['AI','AF']:
        required=['BF_NUMERADOR_2017','QT_MAT_FUND_2017','urbana_2017','dep_estadual_2017','dep_municipal_2017',f'IDEB_{seg}_2019']
        before=d.dropna(subset=required)
        candidate=before.loc[before.QT_MAT_FUND_2017.gt(0)&~before.razao_fora_0_1].copy()
        eligible=candidate[f'IDEB_{seg}_2015'].notna()|candidate[f'IDEB_{seg}_2017'].notna()
        candidate=candidate.loc[eligible].copy()
        candidate['corte_estrito_2017']=(candidate.BF_NUMERADOR_2017>.5*candidate.QT_MAT_FUND_2017).astype(int)
        candidate.to_csv(out/f'base_candidata_{seg.lower()}.csv',index=False,encoding='utf-8-sig')
        has15=candidate[f'IDEB_{seg}_2015'].notna();has17=candidate[f'IDEB_{seg}_2017'].notna()
        flow.append({'segmento':seg,'candidatas_uniao_baselines':len(candidate),'n_baseline_2017':int(has17.sum()),
            'n_baseline_2015':int(has15.sum()),'n_comum':int((has15&has17).sum()),
            'n_somente_2017':int((~has15&has17).sum()),'n_somente_2015':int((has15&~has17).sum())})
    pd.DataFrame(flow).to_csv(ROOT/'fluxo_baselines.csv',index=False,encoding='utf-8-sig')
    meta={'data':'2026-10-29','BF_Censo':2017,'PNME_financeiro':2018,'desfecho_IDEB':2019,
        'regra':'BF_NUMERADOR_2017 > 0.5 * QT_MAT_FUND_2017',
        'BF_linhas_2017':count_raw,'linhas_identicas_excedentes_mantidas':identical,
        'numerador':'Soma dos maximos mensais por linha aceita, mantendo todas as ocorrencias.',
        'ausencias':'Excluidas; zeros registrados preservados; razoes fora de 0 a 1 excluidas e nao truncadas.',
        'amostras':'Baselines disponiveis 2015/2017 e amostra comum; nao se exige IDEB 2017 para a amostra disponivel de 2015.',
        'controles_comuns':'Matriculas, urbana e dependencias administrativas do Censo de 2017.',
        'historico':'D_FINANCEIRO_2017, sem comprovar ano ou intensidade de atividades.',
        'fontes':[{'arquivo':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in paths],
        'fluxo':flow}
    (ROOT/'construcao_e_proveniencia.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FLUXO',json.dumps(flow,ensure_ascii=False))


def select(d,seg,sample):
    has15=d[f'IDEB_{seg}_2015'].notna();has17=d[f'IDEB_{seg}_2017'].notna()
    if sample=='comum_2015_2017':keep=has15&has17
    elif sample=='disponivel_2015':keep=has15
    elif sample=='disponivel_2017':keep=has17
    else:raise ValueError(sample)
    return d.loc[keep].copy()


def estimate(data,seg,case,baseline,history,sample):
    d=select(data,seg,sample)
    y=d[f'IDEB_{seg}_2019'].to_numpy(float);treat=d.D_FINANCEIRO_2018.to_numpy(float)
    z=d.corte_estrito_2017.to_numpy(float)
    cols=[np.ones(len(d)),d[f'IDEB_{seg}_{baseline}'],d.QT_MAT_FUND_2017/1000,
          d.urbana_2017,d.dep_estadual_2017,d.dep_municipal_2017]
    names=['Intercept',f'IDEB_{seg}_{baseline}','matriculas_mil_2017','urbana_2017','dep_estadual_2017','dep_municipal_2017']
    if history:cols.append(d.D_FINANCEIRO_2017);names.append('D_FINANCEIRO_2017')
    w=np.column_stack(cols).astype(float)
    fs,epfs,_=ols_hc1(treat,np.column_stack([w,z]))
    rf,eprf,_=ols_hc1(y,np.column_stack([w,z]))
    iv,epiv,coviv=iv_hc1(y,treat,w,z)
    backend='numpy_2SLS_HC1_conferido_por_residualizacao'
    if importlib.util.find_spec('linearmodels') is not None:
        from linearmodels.iv import IV2SLS
        official=IV2SLS(y,w,treat,z).fit(cov_type='robust',debiased=True)
        if not np.allclose(official.params.values,iv,rtol=1e-7,atol=1e-8):raise ValueError('Divergencia IV')
        if not np.allclose(official.cov.values,coviv,rtol=1e-6,atol=1e-8):raise ValueError('Divergencia cov IV')
        iv,epiv=official.params.values,official.std_errors.values
        backend='linearmodels.IV2SLS_robust_debiased'
    n,k=len(d),w.shape[1]+1
    crit=stats.t.ppf(.975,n-k);wald=(fs[-1]/epfs[-1])**2
    if not np.isclose(iv[-1],rf[-1]/fs[-1],rtol=1e-7,atol=1e-8):raise ValueError('Razao RF/FS divergente')
    row={'segmento':seg,'cenario':case,'baseline_IDEB':baseline,'controle_historico_2017':history,
        'amostra':sample,'n':n,'n_instrumento_1':int(z.sum()),'primeiro_estagio':fs[-1],
        'ep_primeiro_estagio':epfs[-1],'wald_chi2_1':wald,'p_instrumento_chi2':stats.chi2.sf(wald,1),
        'forma_reduzida':rf[-1],'ep_forma_reduzida':eprf[-1],
        'p_forma_reduzida_t':2*stats.t.sf(abs(rf[-1]/eprf[-1]),n-k),
        'coef_2sls':iv[-1],'ep_2sls':epiv[-1],'p_2sls_t':2*stats.t.sf(abs(iv[-1]/epiv[-1]),n-k),
        'ic95_inf_2sls':iv[-1]-crit*epiv[-1],'ic95_sup_2sls':iv[-1]+crit*epiv[-1],
        'sha256_escolas':hashlib.sha256('\n'.join(sorted(d.CO_ENTIDADE)).encode()).hexdigest(),
        'backend':backend}
    details=[]
    for stage,b,ep,pnames in [('primeiro_estagio',fs,epfs,names+['corte_estrito_2017']),
                            ('forma_reduzida',rf,eprf,names+['corte_estrito_2017']),
                            ('2sls',iv,epiv,names+['D_FINANCEIRO_2018'])]:
        for pname,value,se in zip(pnames,b,ep):
            details.append({'segmento':seg,'cenario':case,'estimacao':stage,'parametro':pname,
                            'coef':value,'ep_HC1':se,'p_t':2*stats.t.sf(abs(value/se),n-k)})
    return row,details,d


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dados',type=Path,help='Pasta dos quatro CSVs originais para reconstruir as bases')
    args=parser.parse_args()
    if args.dados is not None:prepare(args.dados)
    out=ROOT/'resultados';out.mkdir(exist_ok=True)
    results=[];details=[];history_rows=[];availability=[]
    for seg in ['AI','AF']:
        data=pd.read_csv(ROOT/f'dados/base_candidata_{seg.lower()}.csv',dtype={'CO_ENTIDADE':'string'})
        unique(data,['CO_ENTIDADE'],seg)
        if not data.ANO.eq(2017).all() or data.BF_NUMERADOR_2017.isna().any():raise ValueError('Base incorreta')
        for case,baseline,history,sample in CASES:
            r,detail,d=estimate(data,seg,case,baseline,history,sample)
            results.append(r);details.extend(detail)
            for treatment,g in d.groupby('D_FINANCEIRO_2018'):
                history_rows.append({'segmento':seg,'cenario':case,'registro_financeiro_2018':int(treatment),
                    'n':len(g),'tambem_registro_2017':int(g.D_FINANCEIRO_2017.sum()),
                    'proporcao_com_registro_2017':float(g.D_FINANCEIRO_2017.mean())})
        # Disponibilidade de 2017 na amostra que exige apenas baseline de 2015.
        full15=select(data,seg,'disponivel_2015')
        for treatment,g in full15.groupby('D_FINANCEIRO_2018'):
            availability.append({'segmento':seg,'registro_financeiro_2018':int(treatment),'n_com_IDEB_2015_2019':len(g),
                'com_IDEB_2017':int(g[f'IDEB_{seg}_2017'].notna().sum()),
                'proporcao_com_IDEB_2017':float(g[f'IDEB_{seg}_2017'].notna().mean())})
    res=pd.DataFrame(results)
    res.to_csv(out/'comparacao_controles_completa.csv',index=False,encoding='utf-8-sig')
    res[res.amostra.eq('comum_2015_2017')].to_csv(out/'comparacao_amostra_comum.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(details).to_csv(out/'coeficientes_todos_estagios.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(history_rows).to_csv(out/'historico_financeiro_por_amostra.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(availability).to_csv(out/'disponibilidade_IDEB2017.csv',index=False,encoding='utf-8-sig')
    for seg,g in res[res.amostra.eq('comum_2015_2017')].groupby('segmento'):
        if g.sha256_escolas.nunique()!=1:raise ValueError('Comparacao nao usa amostra comum')
    fields=['segmento','cenario','n','n_instrumento_1','primeiro_estagio','wald_chi2_1',
            'forma_reduzida','coef_2sls','ep_2sls','p_2sls_t','ic95_inf_2sls','ic95_sup_2sls']
    text=res[fields].to_string(index=False)
    (out/'output_completo.txt').write_text(text+'\n',encoding='utf-8')
    print(text)
    print('BACKEND',res.backend.unique().tolist())


if __name__=='__main__':main()
