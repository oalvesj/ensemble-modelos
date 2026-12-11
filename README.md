# Ensemble de Modelos - Classificacao e Regressao

Aplicacao das principais tecnicas de ensemble learning (Bagging, Boosting, Voting e Stacking) em dois problemas distintos: um de classificacao binaria e um de regressao. Feito em Python com scikit-learn, seguindo a estrutura de EDA, pre-processamento e treino/validacao separados.

## Estrutura do projeto

- `01_eda_classificacao.ipynb` - analise exploratoria do dataset de satisfacao de passageiros
- `02_eda_regressao.ipynb` - analise exploratoria do dataset de corridas de taxi
- `03_preprocessamento.ipynb` - limpeza e preparacao dos dois datasets, gera `airline_clean.csv` e `taxi_clean.csv`
- `04_ensemble_classificacao.ipynb` - treino e validacao dos ensembles para classificacao
- `05_ensemble_regressao.ipynb` - treino e validacao dos ensembles para regressao

## Desafio 1 - Classificacao: Airline Passenger Satisfaction

Previsao de satisfacao do passageiro (satisfeito x neutro/insatisfeito) a partir de dados pessoais, operacionais e de servico. O dataset tem cerca de 104 mil registros e esta razoavelmente balanceado; por ser grande, o treino usa uma amostra de 20.000 linhas para viabilizar a execucao.

Resultados (acuracia no conjunto de teste):

| Modelo | Acuracia | F1 | AUC |
| --- | --- | --- | --- |
| Stacking (RF + GB -> LogReg) | 0,951 | 0,943 | 0,990 |
| Random Forest | 0,949 | 0,941 | 0,990 |
| Bagging (Decision Tree) | 0,946 | 0,937 | 0,989 |
| Gradient Boosting | 0,939 | 0,929 | 0,987 |
| Voting (soft) | 0,926 | 0,912 | 0,981 |
| AdaBoost | 0,918 | 0,905 | 0,973 |

O Stacking combinando Random Forest e Gradient Boosting com um meta-modelo logistico foi o melhor. As variaveis de servico (online boarding, entretenimento a bordo, conforto do assento e wifi) foram as mais determinantes.

## Desafio 2 - Regressao: Taxi Price Prediction

Previsao do valor final da corrida (Trip_Price) a partir de distancia, duracao, condicoes de trafego, clima e tarifas. O dataset tem 1000 corridas com valores ausentes e outliers de proposito; linhas sem o alvo sao removidas e os demais nulos imputados (mediana nas numericas, moda nas categoricas).

Resultados (conjunto de teste):

| Modelo | R2 | MAE | RMSE |
| --- | --- | --- | --- |
| Stacking (RF + GB -> Ridge) | 0,952 | 5,16 | 10,56 |
| Random Forest | 0,944 | 6,23 | 11,43 |
| Bagging (Decision Tree) | 0,944 | 6,34 | 11,44 |
| Gradient Boosting | 0,941 | 5,32 | 11,70 |
| Voting | 0,936 | 5,98 | 12,27 |
| AdaBoost | 0,886 | 11,69 | 16,32 |
| Regressao Linear (base) | 0,877 | 9,91 | 16,99 |

Novamente o Stacking foi o melhor. Como o preco depende diretamente de tarifa base, taxa por km e por minuto, distancia e duracao, os modelos baseados em arvores capturam bem a estrutura, e a regressao linear simples fica bem abaixo.

## Conclusao

Em ambos os problemas os metodos de ensemble superaram os modelos isolados, e o Stacking (que combina bagging e boosting via um meta-modelo) foi o melhor nos dois casos. Isso mostra na pratica o valor de combinar modelos: cada tecnica captura padroes diferentes, e a combinacao reduz erro e aumenta a robustez.

## Tecnologias

- Python 3
- Pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- Jupyter Notebook

## Como rodar

1. Instale as dependencias:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

2. Execute os notebooks na ordem: primeiro os de EDA (01 e 02), depois o de pre-processamento (03, que gera os CSVs limpos) e por fim os de treino (04 e 05). Os arquivos `train.csv` e `taxi_trip_pricing.csv` precisam estar na mesma pasta.
