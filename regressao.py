"""
Projeto de Regressão - Previsão do preço de revenda de veículos usados.

Uso: python regressao.py
Lê data/train.csv e data/test.csv, gera os gráficos em figs/ e as métricas em resultados.json.
"""

# ======================================================================
# IMPORTS
# ======================================================================
import json, os, warnings
import numpy as np                    # contas numéricas (log, exp, raiz...)
import pandas as pd                   # leitura e manipulação das tabelas
import matplotlib; matplotlib.use("Agg")  # "Agg" = gera imagens sem abrir janela
import matplotlib.pyplot as plt       # gráficos

from sklearn.model_selection import KFold, GridSearchCV            # validação cruzada e busca em grade
from sklearn.pipeline import Pipeline                              # encadeia etapas (pré-proc. + modelo)
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.impute import SimpleImputer                           # preenche valores faltantes
from sklearn.dummy import DummyRegressor                           # baseline (prevê sempre a mediana/média)
from sklearn.linear_model import Ridge                             # regressão linear com regularização L2
from sklearn.neighbors import KNeighborsRegressor                  # k vizinhos mais próximos
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance              # importância dos atributos

warnings.filterwarnings("ignore")     # esconde avisos que só poluem a saída
SEED = 42                             # semente fixa -> resultados reproduzíveis
os.makedirs("figs", exist_ok=True)    # cria a pasta dos gráficos se não existir
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})


# ======================================================================
# 1. LIMPEZA DOS DADOS
# ======================================================================
def limpar(df):
    """Recebe a tabela crua e devolve uma cópia com as colunas convertidas e padronizadas."""
    df = df.copy()  # não altera a tabela original

    # Débitos: "-" significa sem débito -> vira 0. O resto vira número.
    df["Debitos"] = pd.to_numeric(df["Débitos"].replace("-", "0"), errors="coerce")

    # Volume_motor vem como "2.0 Turbo". Separa em duas informações:
    #   Turbo = 1 se tiver a palavra "Turbo", 0 se não
    #   Volume_motor = só o número (2.0)
    df["Turbo"] = df["Volume_motor"].astype(str).str.contains("Turbo").astype(int)
    df["Volume_motor"] = pd.to_numeric(df["Volume_motor"].astype(str).str.replace(" Turbo", ""), errors="coerce")

    # Km vem como "186005 km" -> tira o " km" e converte para número
    df["Km"] = pd.to_numeric(df["Km"].astype(str).str.replace(" km", ""), errors="coerce")

    # Combustível está escrito de 10 jeitos ("GASOLINA", "Gasol.", "gasolina"...).
    # Passa tudo para minúsculo e agrupa pelo começo da palavra.
    comb = df["Combustivel"].str.lower().str.strip()
    df["Combustivel"] = np.select(
        [comb.str.startswith("gasol"), comb.str.startswith("dies"), comb.str.startswith("h"), comb.str.startswith("gás")],
        ["Gasolina", "Diesel", "Hibrido", "GNV"],
        "Outro")  # valor padrão se não cair em nenhum caso

    # Idade do carro é mais interpretável que o ano de fabricação
    df["Idade"] = 2023 - df["Ano"]

    # Data da última lavagem -> número de dias até 01/01/2023
    df["Lavagem_dias"] = (pd.Timestamp("2023-01-01") - pd.to_datetime(df["Data_ultima_lavagem"], errors="coerce")).dt.days

    # Sim/Não -> 1/0
    df["Adesivos_personalizados"] = df["Adesivos_personalizados"].map({"Sim": 1, "Não": 0})
    return df


tr = limpar(pd.read_csv("data/train.csv"))   # tr = treino
te = limpar(pd.read_csv("data/test.csv"))    # te = teste
info = {"n_train_bruto": len(tr), "n_test_bruto": len(te)}  # dicionário com números para o relatório


# ======================================================================
# 2. FILTRAGEM DAS LINHAS
# ======================================================================
# Sem preço não dá para treinar nem avaliar -> remove. IDs repetidos -> mantém só um.
tr = tr.dropna(subset=["Preco"]).drop_duplicates(subset="ID")
te = te.dropna(subset=["Preco"]).drop_duplicates(subset="ID")

# Carros que aparecem no treino E no teste são removidos do teste.
# Se ficassem, o modelo seria avaliado em carros que já viu (vazamento de dados).
te = te[~te["ID"].isin(tr["ID"])]

# Outliers de preço: abaixo de US$ 500 ou acima de US$ 300 mil são quase certamente erros de cadastro
lim = (500, 300_000)
info["out_train"] = int((~tr.Preco.between(*lim)).sum())  # quantos foram removidos (vai para o relatório)
info["out_test"] = int((~te.Preco.between(*lim)).sum())
tr = tr[tr.Preco.between(*lim)]
te = te[te.Preco.between(*lim)]
info.update(n_train=len(tr), n_test=len(te))

# Lista de TODOS os atributos candidatos, separados por tipo.
# Faixa_Preco NÃO entra: é o próprio preço dividido em faixas (vazamento do alvo).
# ID também não entra: é só um identificador.
NUM_ALL = ["Idade", "Volume_motor", "Turbo", "Km", "Cilindros", "Airbags", "Debitos", "Rodas",
           "Numero_proprietarios", "Historico_troca_oleo", "Codigo_concessionaria", "Lavagem_dias",
           "Adesivos_personalizados"]
CAT_ALL = ["Fabricante", "Modelo", "Categoria", "Couro", "Combustivel", "Tipo_cambio", "Tração",
           "Portas", "Cor", "Radio_AM_FM", "Classificacao_Veiculo"]

# Atributos removidos: administrativos ou sem relação plausível com o preço, e associação ~0.
# Validado na CV com Random Forest (MAE): todos = 5747 | filtro eta2<0.01 = 5773 | sem estes = 5477
IRREL = ["Codigo_concessionaria", "Adesivos_personalizados", "Lavagem_dias", "Numero_proprietarios",
         "Historico_troca_oleo", "Radio_AM_FM"]


# ======================================================================
# 3. ANÁLISE EXPLORATÓRIA (EDA)
# ======================================================================
# O preço é muito assimétrico (muitos carros baratos, poucos muito caros).
# O log deixa a distribuição mais simétrica, o que ajuda os modelos.
y_log = np.log(tr.Preco)
fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
ax[0].hist(tr.Preco, bins=60, color="#4C72B0"); ax[0].set_title("Preço (US$)")
ax[1].hist(y_log, bins=60, color="#DD8452"); ax[1].set_title("log(Preço)")
plt.tight_layout(); plt.savefig("figs/dist_preco.pdf"); plt.close()

# Associação de cada atributo com log(preço), em escala de 0 a 1:
assoc = {}
for c in NUM_ALL:
    # Numéricos: |correlação de Spearman|. Mede se um sobe quando o outro sobe (mesmo sem ser reta).
    assoc[c] = abs(tr[c].corr(y_log, method="spearman"))
for c in CAT_ALL:
    # Categóricos: eta² = variância ENTRE categorias / variância TOTAL.
    # Responde: "quanto da variação do preço é explicada só por saber a categoria?"
    g = pd.DataFrame({"c": tr[c], "y": y_log}).dropna()
    m = g.groupby("c").y.transform("mean")                 # média do preço de cada categoria
    assoc[c] = ((m - g.y.mean()) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum()
assoc = pd.Series(assoc).sort_values()

# Gráfico de barras: vermelho = atributos removidos, azul = mantidos
fig, ax = plt.subplots(figsize=(3.5, 3.6))
cols = ["#C44E52" if c in IRREL else "#4C72B0" for c in assoc.index]
ax.barh(assoc.index, assoc.values, color=cols)
ax.set_xlabel(r"|Spearman| (num.) ou $\eta^2$ (cat.)"); plt.tight_layout()
plt.savefig("figs/associacao.pdf"); plt.close()

# Números extras citados no relatório
info["assoc"] = assoc.round(4).to_dict()
num_corr = tr[NUM_ALL].corr(method="spearman")
info["corr_vol_cil"] = round(num_corr.loc["Volume_motor", "Cilindros"], 3)  # redundância volume x cilindros
info["n_modelos"] = int(tr.Modelo.nunique()); info["n_fabric"] = int(tr.Fabricante.nunique())
info["km_na"] = round(tr.Km.isna().mean(), 3)  # fração de Km faltando

# Atributos finais usados nos modelos
NUM = [c for c in NUM_ALL if c not in IRREL]
CAT = [c for c in CAT_ALL if c not in IRREL]
info.update(removidos=IRREL, num=NUM, cat=CAT, subsets_mae_rf={"todos": 5747, "filtro_eta": 5773, "selecionado": 5477})


# ======================================================================
# 4. MODELOS
# ======================================================================
def prep(scale):
    """Monta o pré-processamento das colunas.
    scale=True padroniza (média 0, desvio 1): necessário para Ridge e KNN, que dependem da escala.
    Árvores (RF, HistGB) não precisam."""
    # Numéricos: preenche faltantes com a mediana (+ padroniza se scale=True)
    num = Pipeline([("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else []))

    # Categóricos com poucos valores (Cor, Câmbio...) -> one-hot: uma coluna 0/1 por categoria.
    # min_frequency=5: categorias com menos de 5 carros são agrupadas em "outras".
    # handle_unknown="ignore": categoria nova no teste não quebra o código.
    low = [c for c in CAT if c not in ("Modelo", "Fabricante")]
    oh = OneHotEncoder(handle_unknown="ignore", min_frequency=5)

    # Modelo (992 valores) e Fabricante (59): one-hot criaria ~1000 colunas.
    # Target encoding troca cada categoria pelo preço médio dela, calculado com
    # validação cruzada interna (para o carro não "ver" o próprio preço).
    hi = [c for c in CAT if c in ("Modelo", "Fabricante")]
    te_ = Pipeline([("te", TargetEncoder(random_state=SEED))] + ([("sc", StandardScaler())] if scale else []))

    # Aplica cada transformação ao seu grupo de colunas e junta tudo lado a lado
    return ColumnTransformer([("num", num, NUM), ("oh", oh, low), ("hi", te_, hi)])


def modelo(est, scale):
    """Junta pré-processamento + estimador num Pipeline e faz o modelo aprender log(preço).
    TransformedTargetRegressor aplica log no alvo antes de treinar e exp na previsão,
    então as previsões saem de volta em dólares."""
    return TransformedTargetRegressor(Pipeline([("p", prep(scale)), ("m", est)]), func=np.log, inverse_func=np.exp)


# Os 4 modelos e a grade de hiperparâmetros de cada um.
# O prefixo "regressor__m__" diz ao GridSearch onde está o parâmetro:
#   regressor = dentro do TransformedTargetRegressor, m = etapa "m" do Pipeline (o modelo).
cands = {
    # alpha = força da regularização (maior = coeficientes menores, modelo mais simples)
    "Ridge": (modelo(Ridge(), True), {"regressor__m__alpha": [0.01, 0.1, 1, 10, 100]}),
    # n_neighbors = quantos vizinhos; weights = todos iguais ou vizinho mais perto pesa mais
    "KNN": (modelo(KNeighborsRegressor(), True),
            {"regressor__m__n_neighbors": [3, 5, 10, 20], "regressor__m__weights": ["uniform", "distance"]}),
    # n_estimators = nº de árvores; max_features = fração de atributos sorteada em cada divisão;
    # min_samples_leaf = mínimo de carros em cada folha (maior = árvore menos detalhada)
    "RandomForest": (modelo(RandomForestRegressor(random_state=SEED, n_jobs=-1), False),
                     {"regressor__m__n_estimators": [300], "regressor__m__max_features": [0.3, 0.6, 1.0],
                      "regressor__m__min_samples_leaf": [1, 3]}),
    # learning_rate = tamanho do passo de cada árvore nova; max_iter = nº de árvores;
    # max_leaf_nodes = tamanho máximo de cada árvore
    "HistGB": (modelo(HistGradientBoostingRegressor(random_state=SEED), False),
               {"regressor__m__learning_rate": [0.03, 0.1], "regressor__m__max_iter": [300, 600],
                "regressor__m__max_leaf_nodes": [15, 31, 63]}),
}

Xtr, ytr = tr[NUM + CAT], tr.Preco.values   # X = atributos, y = preço
Xte, yte = te[NUM + CAT], te.Preco.values

# Validação cruzada de 5 partições: divide o treino em 5, treina em 4 e valida na 5ª, 5 vezes.
# shuffle=True embaralha antes de dividir.
cv = KFold(5, shuffle=True, random_state=SEED)


def mets(y, p):
    """Calcula as métricas comparando preço real (y) e previsto (p)."""
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),        # raiz do erro quadrático: pune muito erros grandes
        "MAE": float(mean_absolute_error(y, p)),                  # erro médio absoluto, em US$
        "MdAPE": float(np.median(np.abs(y - p) / y) * 100),       # erro percentual mediano (%)
        "R2": float(r2_score(y, p)),                              # fração da variância explicada (1 = perfeito)
    }


res, preds, cvres = {}, {}, {}   # res = métricas no teste | preds = previsões | cvres = resultados da CV

# BASELINE: "chute" constante. Qualquer modelo útil precisa ser melhor que isso.
for nome, est in {"Baseline (mediana)": DummyRegressor(strategy="median"),
                  "Baseline (média)": DummyRegressor(strategy="mean")}.items():
    est.fit(Xtr, ytr); preds[nome] = est.predict(Xte); res[nome] = mets(yte, preds[nome])

best = {}  # melhor versão de cada modelo
for nome, (est, grid) in cands.items():
    # GridSearchCV testa TODAS as combinações da grade, cada uma com CV de 5 partições.
    # Calcula 3 métricas, mas escolhe a melhor combinação pelo MAE (refit=...).
    # As métricas são "neg_" porque o sklearn sempre maximiza; por isso os sinais de menos abaixo.
    gs = GridSearchCV(est, grid, cv=cv, scoring=["neg_mean_absolute_error", "r2", "neg_root_mean_squared_error"],
                      refit="neg_mean_absolute_error", n_jobs=-1)
    gs.fit(Xtr, ytr)  # no fim, re-treina a melhor combinação com o treino inteiro

    i = gs.best_index_; r = gs.cv_results_   # i = posição da melhor combinação
    cvres[nome] = {
        "MAE_cv": -r["mean_test_neg_mean_absolute_error"][i],     # MAE médio nas 5 partições
        "MAE_cv_sd": r["std_test_neg_mean_absolute_error"][i],    # desvio padrão entre partições
        "R2_cv": r["mean_test_r2"][i],
        "params": {k.split("__")[-1]: v for k, v in gs.best_params_.items()},  # melhores hiperparâmetros
        "fold_mae": [-r[f"split{k}_test_neg_mean_absolute_error"][i] for k in range(5)],  # MAE de cada partição
    }
    best[nome] = gs.best_estimator_
    # Avaliação final no TESTE (usado só aqui, nunca na escolha de hiperparâmetros)
    preds[nome] = gs.predict(Xte); res[nome] = mets(yte, preds[nome])
    print(nome, cvres[nome]["params"], res[nome])


# ======================================================================
# 5. GRÁFICOS DE RESULTADO E SAÍDA
# ======================================================================
# Boxplot: distribuição do MAE nas 5 partições de cada modelo + linha do baseline
fig, ax = plt.subplots(figsize=(3.5, 2.3))
nomes = list(cands)
ax.boxplot([cvres[n]["fold_mae"] for n in nomes], tick_labels=[{"RandomForest": "RF"}.get(n, n) for n in nomes])
ax.axhline(res["Baseline (mediana)"]["MAE"], ls="--", c="#C44E52", lw=1, label="Baseline (mediana, teste)")
ax.set_ylabel("MAE na validação (US$)"); ax.legend(fontsize=7); plt.tight_layout()
plt.savefig("figs/cv_mae.pdf"); plt.close()

# Melhor modelo = menor MAE na validação cruzada (não no teste, para não "escolher olhando a prova")
melhor = min(nomes, key=lambda n: cvres[n]["MAE_cv"])
p = preds[melhor]

fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
# Esquerda: previsto x real em escala log. Pontos sobre a linha vermelha = previsão perfeita.
ax[0].scatter(yte, p, s=3, alpha=.3); m_ = max(yte.max(), p.max())
ax[0].plot([500, m_], [500, m_], "r--", lw=.8); ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel("Preço real (US$)"); ax[0].set_ylabel("Previsto (US$)"); ax[0].set_title(f"{melhor} - teste")
# Direita: divide os carros em 5 faixas de preço (quintis) e mostra o erro percentual mediano de cada uma
bins = pd.qcut(yte, 5)
err = pd.Series(np.abs(yte - p) / yte * 100).groupby(bins, observed=True).median()
ax[1].bar([f"Q{i+1}" for i in range(5)], err.values, color="#55A868")
ax[1].set_ylabel("Erro percentual mediano (%)"); ax[1].set_xlabel("Quintil de preço real")
plt.tight_layout(); plt.savefig("figs/pred_melhor.pdf"); plt.close()
info["erro_quintil"] = err.round(1).tolist()

# Importância por permutação: embaralha UMA coluna por vez no teste e mede quanto o MAE piora.
# Se piora muito, o modelo depende muito daquele atributo. Repete 5 vezes e tira a média.
pi = permutation_importance(best[melhor], Xte, yte, n_repeats=5, random_state=SEED,
                            scoring="neg_mean_absolute_error", n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=NUM + CAT).sort_values()
fig, ax = plt.subplots(figsize=(3.5, 2.8)); ax.barh(imp.index, imp.values, color="#8172B2")
ax.set_xlabel("Aumento do MAE ao permutar (US$)"); plt.tight_layout(); plt.savefig("figs/importancia.pdf"); plt.close()
info["importancia"] = imp.round(0).to_dict()

# Salva tudo num JSON (os números do relatório saem daqui)
json.dump({"info": info, "teste": res, "cv": cvres, "melhor": melhor}, open("resultados.json", "w"),
          indent=2, ensure_ascii=False, default=str)
print(json.dumps({"info": info, "melhor": melhor}, indent=1, ensure_ascii=False, default=str))
