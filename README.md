# Programa Novo Mais Educação e desempenho escolar

TCC em Ciências Econômicas, UFSC, 2026. Análise exploratória, com dados administrativos, da relação entre o repasse do Programa Novo Mais Educação (PNME) e o IDEB das escolas públicas.

*Undergraduate thesis: PNME transfers and school performance (IDEB) in Brazilian public schools, using Python and two-stage least squares (2SLS).*

## Resultado
As estimativas são negativas, mas não sustentam afirmar que o PNME reduziu o IDEB.

| 2SLS, com controles | Anos iniciais | Anos finais |
|---|---|---|
| Escolas | 30.042 | 18.226 |
| Coeficiente (pontos do IDEB de 2019) | −1,409 | −0,597 |
| Intervalo de 95% | −2,551 a −0,267 | −1,041 a −0,154 |
| Wald do instrumento | 11,52 | 36,74 |

**Limites:** o instrumento pode refletir vulnerabilidade social por outros caminhos; o repasse não comprova a execução das atividades; e os testes perto do corte de 50% não validam uma regressão descontínua fuzzy.

## Dados
| Fonte | Uso |
|---|---|
| Sistema Presença | proporção de beneficiários do Bolsa Família em 2017 |
| Registros financeiros do PNME | escolas com repasse positivo em 2018 |
| Censo Escolar | matrículas, localização e rede |
| IDEB | desempenho em 2019 e anos anteriores |

Os dados não estão no repositório.

## Método
Variáveis instrumentais (2SLS). O instrumento indica mais de 50% de beneficiários do Bolsa Família em 2017. Controles: IDEB de 2017, matrículas, localização e rede. Erros-padrão robustos HC1.

## Código
- **`ETL/`**: carrega o Censo, prepara o IDEB e converte o PDF de repasses em CSV
- **`merges/`**: padroniza o código INEP, verifica duplicatas e cruza as fontes
- **`EDA/`**: inspeção das bases
- **`modelos/`**: modelo final em `4.final_2sls`; as outras pastas têm estratégias testadas antes, como pareamento com diferenças em diferenças

## Ferramentas
Python, pandas, linearmodels, Matplotlib
