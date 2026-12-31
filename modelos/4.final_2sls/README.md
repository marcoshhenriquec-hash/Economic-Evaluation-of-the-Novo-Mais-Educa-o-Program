# Modelo final: 2SLS

Código que gera as tabelas de resultados do TCC.

| Pasta | O que faz | No TCC |
|---|---|---|
| `1_modelo_principal` | primeiro estágio, forma reduzida e 2SLS (M1 a M4) | Tabelas 3 e 4 |
| `2_sensibilidade_ideb_historico` | troca o IDEB de controle e acrescenta o repasse de 2017 | Tabela 5 |
| `3_diagnostico_corte_50` | ajustes locais perto do corte de 50% | Figuras 3 a 5 e Tabela 6 |

## Como rodar
Requer Python com numpy, pandas, scipy, matplotlib e linearmodels.

1. As bases por escola não estão no repositório. Cada script lê a pasta `dados/` ao lado dele.
2. Nas pastas 1 e 2, `--dados PASTA` reconstrói as bases a partir dos quatro CSVs de origem.
3. Rode, por exemplo, `python rodar_defasagem.py`. As saídas vão para `resultados/`.
