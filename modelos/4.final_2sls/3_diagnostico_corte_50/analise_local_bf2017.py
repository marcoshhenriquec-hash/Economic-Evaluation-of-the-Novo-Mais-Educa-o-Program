"""Graficos e diagnosticos locais do corte BF 2017 para PNME financeiro 2018.

Usa as mesmas bases da rodada global defasada, sem retirar linhas BF
identicas nem imputar zero a ausencias. Referencia: >50%, janela de 10 p.p.
Sensibilidades: janelas de 5 e 15 p.p.; corte >=50%; controles de M4.
Nao estima novo 2SLS local, nao seleciona largura otima e nao corrige vies RDD.
"""
from pathlib import Path
import hashlib
import json
import textwrap
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
REFERENCE_H_PP = 10
WINDOWS_PP = [5, 10, 15]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
                     'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9})


def wls_hc1(y, x, weights):
    n,k=x.shape
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(weights).all():
        raise ValueError('Dados nao finitos na regressao')
    if (weights<=0).any() or n<=k or np.linalg.matrix_rank(x)!=k:
        raise ValueError('Pesos, N ou posto inadequados')
    a=x*np.sqrt(weights[:,None])
    q,r=np.linalg.qr(a,mode='reduced')
    b=np.linalg.solve(r,q.T@(y*np.sqrt(weights)))
    u=y-x@b
    ri=np.linalg.solve(r,np.eye(k))
    bread=ri@ri.T
    scores=x*(weights*u)[:,None]
    cov=bread@(scores.T@scores)@bread*n/(n-k)
    # Conferencia independente dos coeficientes por minimos quadrados ponderados.
    other=np.linalg.lstsq(a,y*np.sqrt(weights),rcond=None)[0]
    if not np.allclose(b,other,rtol=1e-7,atol=1e-9):
        raise ValueError('Divergencia nos coeficientes WLS')
    return b,cov


def local_sample(data,h_pp,rule):
    # Distancia exata em inteiros evita ambiguidades numericas nos limites.
    delta=2*data.BF_NUMERADOR_2017-data.QT_MAT_FUND_2017
    keep=delta.abs()*100 < 2*h_pp*data.QT_MAT_FUND_2017
    d=data.loc[keep].copy()
    d['delta_inteiro']=delta.loc[keep].astype('int64')
    d['x']=d.delta_inteiro/(2*d.QT_MAT_FUND_2017)
    d['Z']=(d.delta_inteiro>0 if rule=='gt' else d.delta_inteiro>=0).astype(int)
    d['peso']=1-d.x.abs()/(h_pp/100)
    return d


def design(d,seg,model):
    z=d.Z.to_numpy(float);x=d.x.to_numpy(float)
    vectors=[np.ones(len(d)),z,x,z*x]
    names=['Intercept','corte','distancia','corte_x_distancia']
    omitted=[]
    if model=='M4':
        controls=[(f'IDEB_{seg}_2017',d[f'IDEB_{seg}_2017']),
                  ('matriculas_mil_2017',d.QT_MAT_FUND_2017/1000),
                  ('urbana_2017',d.urbana_2017),('dep_estadual_2017',d.dep_estadual_2017),
                  ('dep_municipal_2017',d.dep_municipal_2017)]
        for name,values in controls:
            new=np.column_stack(vectors+[np.asarray(values,dtype=float)])
            if np.linalg.matrix_rank(new)>len(vectors):
                vectors.append(np.asarray(values,dtype=float));names.append(name)
            else:
                omitted.append(name)
    return np.column_stack(vectors).astype(float),names,omitted


def fit(data,seg,h_pp,rule,model,outcome,exclude_exact=False):
    d=local_sample(data,h_pp,rule)
    if exclude_exact:
        d=d.loc[d.delta_inteiro.ne(0)].copy()
    x,names,omitted=design(d,seg,model)
    y=d[outcome].to_numpy(float)
    b,cov=wls_hc1(y,x,d.peso.to_numpy(float))
    se=np.sqrt(np.maximum(np.diag(cov),0))
    jump=b[1];ep=se[1];wald=(jump/ep)**2
    dleft=d.loc[d.Z.eq(0)];dright=d.loc[d.Z.eq(1)]
    result={'segmento':seg,'janela_pp':h_pp,'regra':rule,'modelo':model,'dependente':outcome,
        'excluir_exatos':exclude_exact,
        'n':len(d),'n_abaixo_50':int(d.delta_inteiro.lt(0).sum()),
        'n_exatos_50':int(d.delta_inteiro.eq(0).sum()),'n_acima_50':int(d.delta_inteiro.gt(0).sum()),
        'n_Z0':len(dleft),'n_Z1':len(dright),
        'suportes_distintos_abaixo':int(d.loc[d.delta_inteiro.lt(0),'x'].nunique()),
        'suportes_distintos_acima':int(d.loc[d.delta_inteiro.gt(0),'x'].nunique()),
        'salto_acima_menos_abaixo':jump,'ep_HC1':ep,'ic95_inf_convencional':jump-1.96*ep,
        'ic95_sup_convencional':jump+1.96*ep,'wald_chi2_1':wald,'p_wald_bruto':stats.chi2.sf(wald,1),
        'media_bruta_Z0':float(dleft[outcome].mean()),'media_bruta_Z1':float(dright[outcome].mean()),
        'controles_redundantes_omitidos':','.join(omitted),
        'sha256_escolas':hashlib.sha256('\n'.join(sorted(d.CO_ENTIDADE)).encode()).hexdigest()}
    params=[{'segmento':seg,'janela_pp':h_pp,'regra':rule,'modelo':model,'dependente':outcome,
             'excluir_exatos':exclude_exact,'parametro':name,'coef':coef,'ep_HC1':err} for name,coef,err in zip(names,b,se)]
    return result,params,d,b,cov


def plot_outcome(data_by_seg,outcome_kind,outdir):
    is_treatment=outcome_kind=='participacao'
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.7),sharex=True,sharey=is_treatment)
    bin_rows=[]
    for ax,seg,title in zip(axes,['AI','AF'],['Anos iniciais','Anos finais']):
        dep='D_FINANCEIRO_2018' if is_treatment else f'IDEB_{seg}_2019'
        row,_,d,b,cov=fit(data_by_seg[seg],seg,REFERENCE_H_PP,'gt','M0',dep)
        h=REFERENCE_H_PP/100
        for z,lo,hi,color in [(0,-h,0,'#23658c'),(1,0,h,'#b45a32')]:
            side=d.loc[d.Z.eq(z)].copy()
            side['faixa']=pd.cut(side.x,np.linspace(lo,hi,6),include_lowest=True,right=True)
            bins=side.groupby('faixa',observed=True).agg(x=('x','mean'),y=(dep,'mean'),n=(dep,'size')).reset_index()
            ax.scatter(bins.x+.5,bins.y,s=25+3*np.sqrt(bins.n),facecolor=color,
                       edgecolor='white',linewidth=.5,zorder=4,label='Médias por faixa' if z==0 else None)
            for _,point in bins.iterrows():
                bin_rows.append({'segmento':seg,'dependente':dep,'Z':z,'faixa':str(point.faixa),
                                 'proporcao_BF_media':point.x+.5,'media_desfecho':point.y,'n':int(point.n)})
            grid=np.linspace(lo,hi,150)
            xx=np.column_stack([np.ones(len(grid)),np.full(len(grid),z),grid,z*grid])
            prediction=xx@b
            ep=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',xx,cov,xx),0))
            ax.plot(grid+.5,prediction,color=color,lw=1.8,label='Ajustes por lado' if z==0 else None)
            ax.fill_between(grid+.5,prediction-1.96*ep,prediction+1.96*ep,color=color,alpha=.14,
                            label='IC95% pontual HC1' if z==0 else None)
        ax.axvline(.5,color='#333333',ls='--',lw=1)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xticks(np.linspace(.4,.6,5))
        if is_treatment:
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_title(f'{title}\nN = {row["n"]:,}'.replace(',','.'))
        ax.set_xlabel('Proporção BF de referência em 2017')
        ax.grid(axis='y',color='#dddddd',alpha=.65,linewidth=.6)
        ax.text(.02,.97,f'Abaixo: {row["n_abaixo_50"]}  |  Exatos: {row["n_exatos_50"]}  |  Acima: {row["n_acima_50"]}',
                transform=ax.transAxes,ha='left',va='top',fontsize=8,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
    axes[0].set_ylabel('Proporção com registro financeiro PNME em 2018' if is_treatment else 'IDEB de 2019')
    if not is_treatment:
        axes[1].set_ylabel('IDEB de 2019')
    fig.suptitle('Registro financeiro do PNME perto do corte de 50%' if is_treatment else
                 'IDEB de 2019 perto do corte de 50% de beneficiários',fontsize=13,y=.98)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.165),ncol=3,frameon=False,fontsize=8)
    note=('Nota: BF/Censo 2017, linhas recebidas mantidas e ausências excluídas. Mesmas amostras da estimação global. '
          'Corte estrito >50%; exatos pertencem a Z=0. Janela aberta de ±10 p.p., pesos triangulares '
          'e tendências lineares separadas sem controles adicionais. Pontos em faixas de 2 p.p. '
          'Bandas convencionais, sem correção de viés de RDD.')
    if not is_treatment:
        note+=' Escalas verticais próprias em cada painel.'
    fig.text(.035,.025,textwrap.fill(note,145),ha='left',va='bottom',fontsize=8)
    fig.tight_layout(rect=[0,.22,1,.92])
    fig.savefig(outdir/f'grafico_{outcome_kind}_local_bf2017.png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    return bin_rows


def plot_counts(data_by_seg,outdir):
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.1),sharex=True,sharey=True)
    rows=[]
    edges=np.linspace(.35,.65,31)
    for ax,seg,title in zip(axes,['AI','AF'],['Anos iniciais','Anos finais']):
        d=local_sample(data_by_seg[seg],15,'gt')
        values=d.BF_NUMERADOR_2017/d.QT_MAT_FUND_2017
        counts,_=np.histogram(values,bins=edges)
        colors=['#23658c' if c<.5 else '#b45a32' for c in (edges[:-1]+edges[1:])/2]
        ax.bar((edges[:-1]+edges[1:])/2,counts,width=.0095,color=colors,edgecolor='white',linewidth=.4)
        ax.axvline(.5,color='#333333',ls='--',lw=1)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_title(title)
        ax.set_xlabel('Proporção BF de referência em 2017')
        ax.grid(axis='y',alpha=.2)
        for left,right,n in zip(edges[:-1],edges[1:],counts):
            rows.append({'segmento':seg,'limite_inferior':left,'limite_superior':right,'n':int(n)})
    axes[0].set_ylabel('Número de escolas')
    fig.suptitle('Escolas próximas do corte de 50%',fontsize=13)
    note=('Nota: intervalos de 1 p.p.; janela aberta de 35% a 65%, mesmas bases analíticas. '
          'Os casos exatamente em 50% entram no intervalo iniciado em 50% neste histograma, '
          'mas pertencem a Z=0 nas regressões de referência. As contagens exatas são informadas na tabela. '
          'Este gráfico descreve o suporte; não constitui teste formal de densidade ou manipulação.')
    fig.text(.035,.025,textwrap.fill(note,145),ha='left',va='bottom',fontsize=8)
    fig.tight_layout(rect=[0,.16,1,.92])
    fig.savefig(outdir/'grafico_contagens_local_bf2017.png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    return rows


def main():
    out=ROOT/'resultados'
    out.mkdir(exist_ok=True)
    data={};rows=[];details=[];files=[]
    for seg in ['AI','AF']:
        path=ROOT/f'dados/base_analitica_{seg.lower()}.csv'
        d=pd.read_csv(path,dtype={'CO_ENTIDADE':'string'})
        if d.CO_ENTIDADE.duplicated().any() or not d.ANO.eq(2017).all():
            raise ValueError('Chave ou ano da base analitica incorretos')
        if d.BF_NUMERADOR_2017.isna().any() or not d.pct_BF_2017.between(0,1).all():
            raise ValueError('Numerador ausente ou proporcao invalida')
        data[seg]=d
        files.append({'arquivo':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'n':len(d)})
        for rule in ['gt','ge']:
            for h in WINDOWS_PP:
                for model in ['M0','M4']:
                    for dep in ['D_FINANCEIRO_2018',f'IDEB_{seg}_2019']:
                        row,params,*_=fit(d,seg,h,rule,model,dep)
                        rows.append(row);details.extend(params)
        # Diagnostico motivado pela diferenca entre > e >=: sem exatos na janela de referencia.
        for model in ['M0','M4']:
            for dep in ['D_FINANCEIRO_2018',f'IDEB_{seg}_2019']:
                row,params,*_=fit(d,seg,REFERENCE_H_PP,'gt',model,dep,exclude_exact=True)
                rows.append(row);details.extend(params)
    res=pd.DataFrame(rows)
    res.to_csv(out/'diagnosticos_locais_completos.csv',index=False,encoding='utf-8-sig')
    ref=res[res.regra.eq('gt')&res.modelo.eq('M0')&~res.excluir_exatos]
    ref.to_csv(out/'resumo_janelas_sem_controles.csv',index=False,encoding='utf-8-sig')
    res[res.regra.eq('gt')&res.janela_pp.eq(REFERENCE_H_PP)&~res.excluir_exatos].to_csv(
        out/'resumo_referencia_10pp.csv',index=False,encoding='utf-8-sig')
    res[res.janela_pp.eq(REFERENCE_H_PP)].to_csv(
        out/'sensibilidade_regra_e_exatos_10pp.csv',index=False,encoding='utf-8-sig')
    count_cols=['segmento','janela_pp','n','n_abaixo_50','n_exatos_50','n_acima_50',
                'suportes_distintos_abaixo','suportes_distintos_acima','sha256_escolas']
    ref[count_cols].drop_duplicates().to_csv(out/'contagens_por_janela.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(details).to_csv(out/'coeficientes_completos.csv',index=False,encoding='utf-8-sig')
    bins=[]
    for kind in ['participacao','ideb']:
        bins.extend(plot_outcome(data,kind,out))
    pd.DataFrame(bins).to_csv(out/'medias_dos_graficos.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(plot_counts(data,out)).to_csv(out/'histograma_contagens.csv',index=False,encoding='utf-8-sig')
    meta={'data':'2026-10-29','h_referencia_pp':REFERENCE_H_PP,'janelas_pp':WINDOWS_PP,
        'amostra':'Mesmas escolas das bases globais defasadas; IDEB 2017 e 2019 observados.',
        'construcao':'Linhas BF recebidas mantidas, ausencias excluidas e zeros observados preservados.',
        'salto':'Z=1 menos Z=0. Para >50%, valores exatos em 50% pertencem a Z=0.',
        'janela':'Aberta; fronteiras excluidas pois os pesos triangulares seriam zero.',
        'pesos':'Triangulares: 1-abs(distancia)/(h_pp/100).',
        'M0':'Constante, Z, distancia e Z*distancia.',
        'M4':'M0 mais IDEB do segmento em 2017 e controles Censo 2017, com redundancias omitidas registradas.',
        'covariancia':'HC1 ponderada, ajuste n/(n-k). p Wald chi2(1) e IC convencionais +/-1.96EP.',
        'sensibilidade_exatos':'Oito ajustes adicionais sem exatos em 50%, na janela de referencia, motivados pela sensibilidade entre > e >=.',
        'limites':'Diagnosticos exploratorios, p brutos, sem correcao de vies RDD, sem selecao otima de janela e sem novo 2SLS local.',
        'fontes_analiticas':files,'regressoes':len(res)}
    (ROOT/'especificacao_local.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    fields=['segmento','janela_pp','modelo','dependente','excluir_exatos','n','n_abaixo_50','n_exatos_50','n_acima_50',
            'salto_acima_menos_abaixo','ep_HC1','wald_chi2_1','p_wald_bruto']
    text=res[res.regra.eq('gt')][fields].to_string(index=False)
    (out/'output_completo.txt').write_text(text+'\n',encoding='utf-8')
    print(text)
    print('Regressoes concluidas:',len(res))


if __name__=='__main__':
    main()
