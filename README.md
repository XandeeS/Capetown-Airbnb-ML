# Cape Town Airbnb Listings — Análise e Machine Learning

Projeto de Aprendizagem Automática focado na previsão de sucesso de anúncios da plataforma Airbnb em Cape Town (26 877 registos) e na segmentação de perfis de alojamento através de técnicas não supervisionadas.

---

## Estrutura do Projeto

```text
├── raw/
│   └── ct.csv                  # Dataset bruto de anúncios Airbnb (Cape Town)
├── notebooks/
│   └── main.ipynb              # Pré-processamento, modelação supervisionada, PCA e K-Means
├── docs/
│   └── Relatorio_AA.docx       # Relatório técnico do projeto (Partes 1 e 2)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Metodologia e Principais Resultados

- **Pré-processamento:** Tratamento de valores em falta (imputação agrupada por `bedrooms`), *One-Hot Encoding* em `room_type`, cálculo dos limiares da variável alvo (`target = 1` para `review_scores_rating` $\ge Q_3$ e `number_of_reviews` $\ge Q_2$), escalonamento com `MinMaxScaler` e balanceamento com `SMOTE` apenas no conjunto de treino para evitar *data leakage*.
- **Modelos Supervisionados (Classificação):** Comparação entre Regressão Logística, KNN, Nearest Centroid e Decision Tree. Devido ao desequilíbrio de classes no conjunto de teste, a **Decision Tree** obteve o melhor equilíbrio global (**F1-Score: 0.102**, Accuracy: 0.739), enquanto **Nearest Centroid** (recall: 0.898) e **Regressão Logística** (recall: 0.753) identificaram mais casos positivos à custa de mais falsos positivos.
- **PCA e Clustering (K-Means):** Redução para 6 componentes principais (~81% da variância explicada) e agrupamento com $k = 2$ (Silhouette Score $\approx 0.87$), separando **Alojamento Convencional** (>98% dos anúncios: apartamentos inteiros e quartos privados) de **Alojamento Atípico** (quartos de hotel e partilhados).

---

## Como Executar

1. Clonar o repositório:
   ```bash
   git clone [https://github.com/XandeeS/capetown-airbnb-ml.git](https://github.com/XandeeS/capetown-airbnb-ml.git)
   cd capetown-airbnb-ml
   ```

2. Instalar as dependências:
   ```bash
   pip install -r requirements.txt
   ```

3. Abrir o notebook:
   ```bash
   jupyter notebook notebooks/main.ipynb
   ```
