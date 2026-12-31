"""BF/Censo 2017 -> registro financeiro PNME 2018 -> IDEB 2019.

Mantem todas as linhas BF e exclui ausencias apos o filtro de series.
Sem argumentos, estima a partir das bases prontas em dados/.
Para reconstruir da fonte, use --dados CAMINHO_DOS_CSVS.
Nao instala bibliotecas nem altera os originais.
"""
from pathlib import Path
import argparse
import hashlib
import json
import importlib.util
import numpy as np
import pandas as pd
from scipy import stats
from calculo_iv import ols_hc1, iv_hc1

ROOT = Path(__file__).resolve().parent
MONTHS = ['JANAIRO','FEVEREIRO','MARCO','ABRIL','MAIO','JUNHO','JULHO','AGOSTO','SETEMBRO','OUTUBRO','NOVEMBRO','DEZEMBRO']
KEY = ['CO_ENTIDADE','ANO']


def read(path, sep=','):
    d = pd.read_csv(path, sep=sep, encoding='utf-8-sig',
                    dtype={'CO_ENTIDADE':'string','INEP_ESCOLA':'string'})
    d = d.loc[:,~d.columns.str.startswith('Unnamed:')].rename(
        columns={'NU_ANO_CENSO':'ANO','INEP_ESCOLA':'CO_ENTIDADE'})
    d['CO_ENTIDADE'] = d.CO_ENTIDADE.str.strip().str.replace(r'\.0$','',regex=True).str.zfill(8)
    return d


def require_unique(d, keys, name):
    if d.duplicated(keys).any():
        raise ValueError(f'{name}: chave duplicada {keys}')


def prepare(folder):
    names = ['2017_a_2019_pbf.csv','censo_escolar_2015_2019.csv',
             'escolas_pnme_dedup_co_escola_ano.csv','ideb_2015_2017_2019_wide.csv']
    sources = [folder/name for name in names]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    raw = read(sources[0], ';')
    raw = raw.loc[raw.ANO.eq(2017)].copy()
    excess = int(raw.duplicated().sum())
    raw_count = len(raw)
    # As linhas BF nao sao deduplicadas. Todas as ocorrencias entram na soma.
    ef = raw.SERIE.str.contains('ensino fundamental',case=False,na=False)
    ef &= ~raw.SERIE.str.contains('não informada',case=False,na=False)
    accepted = raw.loc[ef].copy()
    accepted['MAX_MENSAL_LINHA'] = accepted[MONTHS].max(axis=1)
    agg = raw.groupby(KEY).size().rename('BF_LINHAS_BRUTAS').to_frame()
    agg['BF_NUMERADOR_2017'] = accepted.groupby(KEY).MAX_MENSAL_LINHA.sum(min_count=1)
    agg['BF_LINHAS_ACEITAS'] = accepted.groupby(KEY).size()
    agg = agg.reset_index()
    censo = read(sources[1])
    require_unique(censo, KEY, 'Censo')
    censo = censo.loc[censo.ANO.eq(2017)].copy()
    censo = censo.rename(columns={c:c+'_2017' for c in ['QT_MAT_FUND','urbana','dep_estadual','dep_municipal']})
    d = censo.merge(agg,on=KEY,how='left',validate='one_to_one')
    d['situacao_BF'] = np.select([d.BF_LINHAS_BRUTAS.isna(),d.BF_NUMERADOR_2017.isna(),d.BF_NUMERADOR_2017.eq(0)],
        ['sem_registro_bruto','sem_serie_aceita','zero_registrado_EF'], default='positivo_registrado_EF')
    d['razao_fora_0_1'] = d.BF_NUMERADOR_2017.notna() & (
        d.BF_NUMERADOR_2017.lt(0) | d.BF_NUMERADOR_2017.gt(d.QT_MAT_FUND_2017))
    d['pct_BF_2017'] = d.BF_NUMERADOR_2017/d.QT_MAT_FUND_2017
    pnme = read(sources[2], ';')
    require_unique(pnme,KEY,'PNME financeiro')
    if not pnme.vl_total.gt(0).all():
        raise ValueError('Listagem financeira contem valor nao positivo')
    for year in [2017,2018]:
        d[f'D_FINANCEIRO_{year}'] = d.CO_ENTIDADE.isin(pnme.loc[pnme.ANO.eq(year),'CO_ENTIDADE']).astype(int)
    ideb = read(sources[3])
    require_unique(ideb,KEY,'IDEB')
    wide = ideb.pivot(index='CO_ENTIDADE',columns='ANO',values=['IDEB_AI','IDEB_AF'])
    wide.columns = [f'{v}_{int(year)}' for v,year in wide.columns]
    d = d.merge(wide.reset_index(),on='CO_ENTIDADE',how='left',validate='one_to_one')
    data_dir = ROOT/'dados'
    data_dir.mkdir(exist_ok=True)
    flows = []
    for seg in ['AI','AF']:
        required = [f'IDEB_{seg}_2017',f'IDEB_{seg}_2019','QT_MAT_FUND_2017',
                    'urbana_2017','dep_estadual_2017','dep_municipal_2017']
        observed = d[required].notna().all(axis=1) & d.QT_MAT_FUND_2017.gt(0)
        before = d.loc[observed]
        matched = before.loc[before.BF_NUMERADOR_2017.notna()]
        use = matched.loc[~matched.razao_fora_0_1].copy()
        use['corte_estrito_2017'] = (use.BF_NUMERADOR_2017>.5*use.QT_MAT_FUND_2017).astype(int)
        use['corte_inclusivo_2017'] = (use.BF_NUMERADOR_2017>=.5*use.QT_MAT_FUND_2017).astype(int)
        require_unique(use,['CO_ENTIDADE'],seg)
        use.to_csv(data_dir/f'base_analitica_{seg.lower()}.csv',index=False,encoding='utf-8-sig')
        flows.append({'segmento':seg,'escolas_Censo_2017':len(d),'com_IDEB_2017_2019_e_controles':len(before),
            'sem_registro_BF':int(before.situacao_BF.eq('sem_registro_bruto').sum()),
            'sem_serie_aceita':int(before.situacao_BF.eq('sem_serie_aceita').sum()),
            'com_numerador_observado':len(matched),'excluidas_razao_fora_0_1':int(matched.razao_fora_0_1.sum()),
            'n_final_comum_M1_M4':len(use),'zeros_observados_preservados':int(use.BF_NUMERADOR_2017.eq(0).sum()),
            'n_mais_50':int(use.corte_estrito_2017.sum()),'n_exatos_50':int((use.corte_inclusivo_2017-use.corte_estrito_2017).sum())})
    provenance={'ano_BF_Censo':2017,'ano_registro_financeiro_PNME':2018,'ano_desfecho':2019,
        'ano_controle_IDEB':2017,'linhas_BF_2017':raw_count,'linhas_identicas_excedentes_2017':excess,
        'linhas_identicas':'Mantidas integralmente; somadas como na rotina anterior. Hipotese de agregacao.',
        'numerador':'Soma dos maximos mensais por linha das series aceitas. Nao e contagem comprovada de pessoas unicas.',
        'filtro_series':'Expressao ensino fundamental; exclui nao informada.',
        'ausencias':'Nao imputadas como zero. Escolas sem numerador observado sao excluidas da estimacao.',
        'zeros':'Zeros registrados nas series aceitas sao preservados.',
        'razoes_invalidas':'Fora de 0 a 1 excluidas e contadas; nao truncadas automaticamente.',
        'amostra':'Censo de 2017 e IDEB do segmento em 2017 e 2019; controles completos. Mesmas escolas em M1-M4.',
        'elegibilidade':'Nao se aplica novo filtro de 25 matriculas. Este exercicio isola a especificacao global defasada.',
        'fontes':[{'arquivo':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in sources],
        'fluxo':flows}
    (ROOT/'construcao_e_proveniencia.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(flows).to_csv(ROOT/'fluxo_amostral.csv',index=False,encoding='utf-8-sig')
    print('AMOSTRAS',json.dumps(flows,ensure_ascii=False))


def fit(d, seg, model, rule):
    y = d[f'IDEB_{seg}_2019'].to_numpy(float)
    treatment = d.D_FINANCEIRO_2018.to_numpy(float)
    z = d['corte_estrito_2017' if rule=='gt' else 'corte_inclusivo_2017'].to_numpy(float)
    columns, names = [np.ones(len(d))], ['Intercept']
    if model in ['M2','M3','M4']:
        columns.append(d[f'IDEB_{seg}_2017']); names.append(f'IDEB_{seg}_2017')
    if model in ['M3','M4']:
        columns.append(d.QT_MAT_FUND_2017/1000); names.append('matriculas_mil_2017')
    if model=='M4':
        for c in ['urbana_2017','dep_estadual_2017','dep_municipal_2017']:
            columns.append(d[c]); names.append(c)
    w = np.column_stack(columns).astype(float)
    fs, epfs, _ = ols_hc1(treatment,np.column_stack([w,z]))
    rf, eprf, _ = ols_hc1(y,np.column_stack([w,z]))
    iv, epiv, coviv = iv_hc1(y,treatment,w,z)
    backend = 'numpy_2SLS_HC1_conferido_por_residualizacao'
    if importlib.util.find_spec('linearmodels') is not None:
        from linearmodels.iv import IV2SLS
        official = IV2SLS(y,w,treatment,z).fit(cov_type='robust',debiased=True)
        if not np.allclose(official.params.values,iv,rtol=1e-7,atol=1e-8):
            raise ValueError('Coeficientes divergentes de linearmodels')
        if not np.allclose(official.cov.values,coviv,rtol=1e-6,atol=1e-8):
            raise ValueError('Covariancia divergente de linearmodels')
        iv,epiv=official.params.values,official.std_errors.values
        backend='linearmodels.IV2SLS_robust_debiased'
    n,k=len(d),w.shape[1]+1
    crit=stats.t.ppf(.975,n-k)
    if not np.isclose(iv[-1],rf[-1]/fs[-1],rtol=1e-7,atol=1e-8):
        raise ValueError('Conferencia forma reduzida/primeiro estagio falhou')
    wald=(fs[-1]/epfs[-1])**2
    result={'segmento':seg,'modelo':model,'regra':rule,'n':n,'n_instrumento_1':int(z.sum()),
        'n_exatos_50':int((d.corte_inclusivo_2017-d.corte_estrito_2017).sum()),
        'primeiro_estagio':fs[-1],'ep_primeiro_estagio':epfs[-1],
        'wald_chi2_1':wald,'p_instrumento_chi2':stats.chi2.sf(wald,1),
        'forma_reduzida':rf[-1],'ep_forma_reduzida':eprf[-1],
        'p_forma_reduzida_t':2*stats.t.sf(abs(rf[-1]/eprf[-1]),n-k),
        'coef_2sls':iv[-1],'ep_2sls':epiv[-1],'p_2sls_t':2*stats.t.sf(abs(iv[-1]/epiv[-1]),n-k),
        'ic95_inf_2sls':iv[-1]-crit*epiv[-1],'ic95_sup_2sls':iv[-1]+crit*epiv[-1],
        'backend':backend,'coeficiente_confere_razao_RF_FS':True}
    detail=[]
    for stage,b,ep,pnames in [('primeiro_estagio',fs,epfs,names+['corte_2017']),
                            ('forma_reduzida',rf,eprf,names+['corte_2017']),
                            ('2sls',iv,epiv,names+['D_FINANCEIRO_2018'])]:
        for pname,v,se in zip(pnames,b,ep):
            detail.append({'segmento':seg,'modelo':model,'regra':rule,'estimacao':stage,
                           'parametro':pname,'coef':v,'ep_HC1':se,'p_t':2*stats.t.sf(abs(v/se),n-k)})
    return result,detail


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dados',type=Path,help='Pasta dos quatro CSVs originais; reconstrucao opcional')
    args=parser.parse_args()
    if args.dados is not None:
        prepare(args.dados)
    results,details=[],[]
    for seg in ['AI','AF']:
        d=pd.read_csv(ROOT/f'dados/base_analitica_{seg.lower()}.csv',dtype={'CO_ENTIDADE':'string'})
        require_unique(d,['CO_ENTIDADE'],seg)
        if not d.ANO.eq(2017).all() or d.BF_NUMERADOR_2017.isna().any():
            raise ValueError('Ano BF/Censo ou disponibilidade do numerador incorretos')
        for rule in ['gt','ge']:
            for model in ['M1','M2','M3','M4']:
                r,detail=fit(d,seg,model,rule)
                results.append(r); details.extend(detail)
    out=ROOT/'resultados'
    out.mkdir(exist_ok=True)
    res=pd.DataFrame(results)
    res.to_csv(out/'estimacoes_completas.csv',index=False,encoding='utf-8-sig')
    res[res.modelo.eq('M4')].to_csv(out/'resumo_M4.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(details).to_csv(out/'coeficientes_todos_estagios.csv',index=False,encoding='utf-8-sig')
    fields=['segmento','regra','modelo','n','n_instrumento_1','primeiro_estagio','wald_chi2_1',
            'forma_reduzida','coef_2sls','ep_2sls','p_2sls_t','ic95_inf_2sls','ic95_sup_2sls']
    text=res[fields].to_string(index=False)
    (out/'output_completo.txt').write_text(text+'\n',encoding='utf-8')
    print(text)
    print('BACKEND',res.backend.unique().tolist())


if __name__=='__main__':
    main()
