# Trabalho Final de MLOps — Previsão de aprovação de empréstimo (Loan Prediction)

Classificação binária: dados do solicitante e do empréstimo, o modelo prevê se o pedido será **negado** ou **aprovado**.
O projeto roda 12 experimentos, escolhe **um** modelo e o publica num app **Streamlit** que recebe um caso novo, mostra a previsão e **grava cada previsão** em arquivo.

## Estrutura

```
dados/emprestimos.csv            a base usada (614 pedidos x 13 colunas), usada inteira
notebooks/experimentos.ipynb     limpeza, 12 experimentos, tabela, escolha e publicação do modelo
notebooks/tabela_experimentos.csv  a tabela de experimentos (gerada pelo notebook)
notebooks/figuras/               gráficos gerados pelo notebook
modelos/modelo.joblib            Pipeline do scikit-learn (pré-processamento + modelo) salvo com joblib
modelos/metadados.json           colunas, opções de cada campo, métricas e nº do experimento publicado
app.py                           aplicativo Streamlit
registros/previsoes.csv          criado pelo app: uma linha por previsão feita
capturas/                        capturas de tela do app rodando
requirements.txt
Slides.pdf                       apresentação (7 slides)
```

## Como rodar

```bash
pip install -r requirements.txt

# 1) (opcional) refazer os experimentos e o modelo publicado
cd notebooks && jupyter nbconvert --to notebook --execute --inplace experimentos.ipynb && cd ..

# 2) abrir o aplicativo
streamlit run app.py
```

O modelo já treinado vem incluído, então dá para ir direto ao passo 2. As versões em `requirements.txt` são as mesmas com que o `modelo.joblib` foi salvo (um arquivo joblib deve ser aberto com a mesma versão do scikit-learn).

## A base

*Loan Prediction* (Analytics Vidhya, também no Kaggle): 614 pedidos de empréstimo imobiliário, 13 colunas, usada **inteira**. Tamanho parecido com o do Titanic, mas com números, categorias e valores ausentes.
Cópia obtida de <https://github.com/shrikant-temburwar/Loan-Prediction-Dataset>. Não está na lista de bases proibidas do enunciado.

| Coluna | Significado |
|---|---|
| `Loan_ID` | código do pedido (removido) |
| `Gender`, `Married`, `Dependents` | gênero, casado(a), nº de dependentes (0, 1, 2, 3+) |
| `Education`, `Self_Employed` | escolaridade; trabalha por conta própria? |
| `ApplicantIncome`, `CoapplicantIncome` | renda mensal do solicitante e do co-solicitante |
| `LoanAmount`, `Loan_Amount_Term` | valor do empréstimo (milhares) e prazo (meses) |
| `Credit_History` | histórico de crédito dentro das regras? (1 = sim, 0 = não) |
| `Property_Area` | área do imóvel: Urban, Semiurban ou Rural |
| `Loan_Status` (alvo) | empréstimo aprovado (Y) ou negado (N); 31,3% negados |

### Mudar a configuração

No início do notebook (seção 1) há um bloco com `COLUNAS`, `TAMANHO_TESTE` e `SEED`. Apague colunas da lista para simplificar, rode o notebook de novo e o modelo, os metadados e o formulário do app se ajustam sozinhos (o app monta os campos a partir de `modelos/metadados.json`).

## Pré-processamento

| Decisão | Motivo |
|---|---|
| Remover `Loan_ID` | identificador único, sem poder de previsão |
| Valores ausentes (149 células em 7 colunas) | preenchidos **dentro do Pipeline**, só com dados do treino: mediana (números) e valor mais frequente (categorias) |
| `Credit_History` 1/0 → Yes/No | é sim/não, tratado como categoria |
| Alvo `N` (negado) → 1 | classe de interesse e minoritária (31%); F1, recall e precisão são dela |
| Duplicadas | 0 IDs repetidos e 0 linhas totalmente iguais |
| Categorias → one-hot; números → padronização (dentro do Pipeline) | modelos só leem números; escalas muito diferentes (renda até 81.000, prazo até 480) |

## Experimentos

Mesmo conjunto de teste para todos (30% da base, estratificado, semente 42: 185 pedidos, 58 negados).
Métrica principal: **F1 da classe Negado** (a acurácia engana: 69% dos pedidos são aprovados).

| Nº | O que mudou | F1 | AUC | Recall | Precisão | Acurácia |
|---|---|---|---|---|---|---|
| 1 | Linha de base: Regressão Logística | 0,614 | 0,770 | 0,466 | 0,900 | 0,816 |
| 2 | Algoritmo: Árvore de Decisão (profundidade 5) | 0,517 | 0,629 | 0,397 | 0,742 | 0,768 |
| 3 | Algoritmo: Random Forest | 0,598 | 0,749 | 0,448 | 0,897 | 0,811 |
| 4 | Algoritmo: Gradient Boosting | 0,520 | 0,743 | 0,448 | 0,619 | 0,741 |
| 5 | **Dados:** sem a coluna mais importante (`Credit_History`) | 0,114 | 0,535 | 0,069 | 0,333 | 0,665 |
| 6 | **Dados:** metade das linhas de treino | 0,584 | 0,759 | 0,448 | 0,839 | 0,800 |
| 7 | **Dados:** classes balanceadas por subamostragem | 0,579 | 0,774 | 0,534 | 0,633 | 0,757 |
| 8 | Hiperparâmetros: Gradient Boosting com busca aleatória | 0,490 | 0,712 | 0,414 | 0,600 | 0,730 |
| 9 | Peso das classes: Regressão Logística `class_weight='balanced'` | 0,579 | 0,766 | 0,569 | 0,589 | 0,741 |
| 10 | **Parâmetro:** Random Forest com 10 árvores (era 300) | 0,562 | 0,768 | 0,466 | 0,711 | 0,773 |
| 11 | **Parâmetro:** Random Forest com folha mínima de 1 linha (era 3) | 0,577 | 0,764 | 0,483 | 0,718 | 0,778 |
| 12 | **Parâmetro:** Regressão Logística com C = 0,01 (regularização forte; era 1,0) | 0,034 | 0,766 | 0,017 | 1,000 | 0,692 |

Os experimentos 5, 6 e 7 mudam os **dados** (o algoritmo é sempre a Regressão Logística); 2, 3 e 4 mudam o **algoritmo**; 8 a 12 mudam **parâmetros** (nº de árvores e tamanho da folha da Random Forest, regularização `C` da Regressão Logística, busca aleatória no Gradient Boosting, peso das classes). É o tipo de mudança que o professor pede: trocar um parâmetro e explicar qual ficou melhor e por quê.
A tabela completa, com observações e tempos, está em `notebooks/tabela_experimentos.csv` e no notebook.

## Experimento publicado: nº 9

Regressão Logística com `class_weight='balanced'`. Encontra 57% dos pedidos que seriam negados (33 de 58; a linha de base encontrava 47%, 27 de 58), ao custo de menor precisão (90% → 59%), F1 (0,614 → 0,579) e acurácia (82% → 74%): os alarmes falsos sobem de 3 para 23. O experimento 7 tem recall parecido, mas descarta 161 das 429 linhas de treino; o 9 usa todos os dados.
No notebook, basta mudar `EXPERIMENTO_PUBLICADO` e rodar a seção 11 para publicar outro experimento (por exemplo o 1, de maior F1); o app se adapta sozinho.

**Atenção ao ruído:** com só 185 pedidos no teste, o intervalo de confiança de 95% do F1 é de cerca de ±0,12 (bootstrap no notebook). As diferenças de F1 entre os experimentos 1, 3, 6, 7 e 9 não são conclusivas. O que se sustenta: remover `Credit_History` derruba o F1 de 0,61 para 0,11, e o recall dos experimentos 7 e 9 supera o da base.

## O aplicativo

* **Nova previsão:** formulário com os 11 dados do pedido (a barra lateral tem botões de exemplo, alto e baixo risco, para a demonstração) → previsão (provável negação / provável aprovação), probabilidade e nº do experimento.
* **Registro de previsões:** tabela com tudo que foi previsto, com botão para baixar o CSV.
* **Sobre o modelo:** experimento, métricas no teste e gráficos.
* **Base de dados:** a tabela original como vem no arquivo (equivale a `head(20)`; o controle deslizante vai até 100 linhas), com nº de linhas e colunas, valores ausentes, `describe` e distribuição do alvo.

Cada previsão acrescenta uma linha a `registros/previsoes.csv` com: `data_hora` (fuso de Fortaleza), `experimento`, todas as colunas de entrada, `previsao` e `probabilidade_negado`.
Se o modelo publicado mudar de colunas, o app guarda o arquivo antigo como `previsoes_antigo_<data>.csv` e começa um novo.

> No Streamlit Community Cloud o disco é temporário: o registro some quando o app reinicia. Rodando localmente, o arquivo fica na pasta `registros/`.
