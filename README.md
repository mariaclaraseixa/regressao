# Previsão do preço de veículos usados com regressão

Trabalho da disciplina do Prof. Pablo Andretta Jaskowiak (UFSC, Centro Tecnológico de Joinville).

**Autores:** Maria Clara Seixa Scheffel e Miguel Bochi Barros

Comparação de quatro métodos de regressão (Ridge, k-NN, Random Forest e Histogram Gradient Boosting) com busca em grade e validação cruzada de 5 partições, contra um baseline que prevê a mediana.

## Resultados no conjunto de teste

| Modelo | MAE (US$) | RMSE (US$) | MdAPE | R² |
|---|---|---|---|---|
| Baseline (mediana) | 11.819 | 19.186 | 52,0% | −0,05 |
| Ridge | 9.094 | 15.655 | 40,6% | 0,30 |
| k-NN | 6.681 | 13.208 | 25,9% | 0,50 |
| **Random Forest** | **5.117** | 10.986 | **19,4%** | 0,66 |
| HistGB | 5.346 | **10.340** | 21,9% | **0,69** |

## Estrutura

```
├── regressao.py        # script completo (limpeza, EDA, modelos, gráficos)
├── requirements.txt
├── data/
│   ├── train.csv
│   └── test.csv
├── figs/               # gráficos gerados pelo script
└── resultados.json     # métricas e números usados no relatório
```

## Como rodar

```bash
pip install -r requirements.txt
python regressao.py
```

Leva cerca de 4 minutos. O script recria `figs/` e `resultados.json`.

