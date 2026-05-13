# Semaine 4 — Statistiques & Analyse Exploratoire des Données (EDA)
### Programme Analyse de données & Intelligence Artificielle
  
> **Prérequis :** Semaines 1-3 — Python, NumPy, Pandas  
> **Outils :** Python 3.10+, NumPy, Pandas, Matplotlib, Seaborn, SciPy  

---

## Table des matières

1. [Introduction — Pourquoi les statistiques sont le fondement du ML ?](#1-introduction)
2. [Les distributions de probabilité](#2-distributions)
3. [Mesures de tendance centrale](#3-tendance-centrale)
4. [Mesures de dispersion](#4-dispersion)
5. [Asymétrie et aplatissement (Skewness & Kurtosis)](#5-forme-de-distribution)
6. [Corrélation et covariance](#6-corrélation)
7. [Tests statistiques d'hypothèse](#7-tests-statistiques)
8. [L'Analyse Exploratoire des Données (EDA)](#8-eda)
9. [Mini-projet EDA noté](#9-mini-projet)
10. [Synthèse — Du statisticien au Data Scientist](#10-synthèse)

---

## 1. Introduction — Pourquoi les statistiques sont le fondement du ML ?

### 1.1 La question centrale

Imaginez que vous recevez ce dataset :

```
Revenus mensuels (FCFA) de 10 ménages à Douala :
[85000, 92000, 78000, 105000, 88000, 91000, 76000, 450000, 83000, 89000]
```

**Sans statistiques**, vous pourriez calculer la moyenne : **123 700 FCFA**.  
**Avec les statistiques**, vous réalisez immédiatement que le ménage à 450 000 FCFA est un outlier qui **déforme complètement** la moyenne. La médiane réelle est **88 500 FCFA**.

Cette distinction naïve/éclairée est exactement ce qui sépare quelqu'un qui *utilise* les données de quelqu'un qui les *comprend*.

### 1.2 Le pont entre statistiques et Machine Learning

Chaque algorithme de ML repose sur des fondements statistiques directs. Ce tableau est essentiel à comprendre :

| Concept statistique | Utilisation en ML |
|---------------------|-------------------|
| Distribution normale | Hypothèse de nombreux algos (régression linéaire, LDA) |
| Variance/Écart-type | Normalisation des features (StandardScaler) |
| Corrélation | Sélection de features, détection de multicollinéarité |
| Percentiles/IQR | Détection d'outliers avant entraînement |
| Tests d'hypothèse | Valider la significativité des résultats d'un modèle |
| Distribution de Poisson | Modélisation d'événements rares (fraude, pannes) |
| Loi binomiale | Régression logistique, classification binaire |
| Théorème central limite | Justification des intervalles de confiance |

### 1.3 La pipeline standard : Statistiques → EDA → ML

```
Données brutes
     ↓
Statistiques descriptives  ← comprendre la forme et les valeurs
     ↓
EDA (Analyse Exploratoire)  ← découvrir les patterns et relations
     ↓
Feature Engineering         ← transformer grâce aux insights EDA
     ↓
Modèle ML                   ← entraîner avec des données propres et comprises
     ↓
Évaluation statistique      ← interpréter les métriques (p-value, IC)
```

> **Règle d'or :** Un modèle ML ne peut pas compenser une mauvaise compréhension des données. Les erreurs statistiques au début de la pipeline se propagent et s'amplifient jusqu'au modèle final.

---

## 2. Les distributions de probabilité

### 2.1 Qu'est-ce qu'une distribution ?

Une **distribution de probabilité** décrit comment les valeurs d'une variable se répartissent. C'est la "forme" de vos données. Avant de choisir un algorithme ML, vous devez connaître la distribution de chaque variable.

### 2.2 La distribution normale (Gaussienne)

C'est la distribution la plus importante en statistiques et en ML.

**Définition :** Une variable X suit une loi normale N(μ, σ²) si sa densité de probabilité est :

```
f(x) = (1 / (σ √(2π))) × exp(-½ × ((x-μ)/σ)²)
```

Où :
- **μ (mu)** = moyenne = centre de la distribution
- **σ (sigma)** = écart-type = "largeur" de la courbe
- **σ²** = variance

**La règle empirique des 3 sigmas** — fondamentale pour détecter les outliers :

```
μ ± 1σ  → contient ~68% des données
μ ± 2σ  → contient ~95% des données
μ ± 3σ  → contient ~99.7% des données

Au-delà de μ ± 3σ : valeur aberrante (outlier)
```

**Code — Visualiser la loi normale :**
xs
```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

np.random.seed(42)

# Simuler des tailles d'adultes camerounais (en cm)
tailles = np.random.normal(loc=170, scale=8, size=1000)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogramme + courbe théorique
axes[0].hist(tailles, bins=40, density=True, alpha=0.7,
             color='steelblue', edgecolor='white', label='Données')
x = np.linspace(tailles.min(), tailles.max(), 200)

axes[0].plot(x, stats.norm.pdf(x, tailles.mean(), tailles.std()),
             'r-', linewidth=2, label='Courbe théorique N(170, 8)')

# Zones des sigmas
mu, sigma = tailles.mean(), tailles.std()
for k, alpha, color in [(1, 0.3, 'green'), (2, 0.2, 'orange'), (3, 0.1, 'red')]:
    axes[0].axvspan(mu - k*sigma, mu + k*sigma, alpha=alpha,
                    color=color, label=f'μ ± {k}σ ({68 if k==1 else 95 if k==2 else 99.7}%)')

axes[0].set_title('Distribution normale — Tailles adultes', fontsize=13)
axes[0].legend(fontsize=9)

# Q-Q Plot pour vérifier la normalité
stats.probplot(tailles, dist="norm", plot=axes[1])
axes[1].set_title('Q-Q Plot — Les points sur la diagonale = normalité', fontsize=12)

plt.tight_layout()
plt.show()

print(f"Moyenne  : {mu:.1f} cm")
print(f"Écart-type : {sigma:.1f} cm")
print(f"Dans μ±1σ : {np.sum(np.abs(tailles - mu) <= sigma) / len(tailles) * 100:.1f}%")
print(f"Dans μ±2σ : {np.sum(np.abs(tailles - mu) <= 2*sigma) / len(tailles) * 100:.1f}%")
print(f"Dans μ±3σ : {np.sum(np.abs(tailles - mu) <= 3*sigma) / len(tailles) * 100:.1f}%")
```

**Pourquoi c'est crucial en ML :**
- La régression linéaire suppose que les **résidus** (erreurs) suivent une loi normale
- StandardScaler (normalisation) est optimal sur des données normalement distribuées
- Le Théorème Central Limite garantit que les **moyennes** d'échantillons convergent vers une normale, peu importe la distribution originale

### 2.3 La distribution de Poisson

Modélise le **nombre d'événements rares** survenant dans une période fixée.

**Paramètre :** λ (lambda) = nombre moyen d'événements par période

**Formule :**
```
P(X = k) = (λ^k × e^(-λ)) / k!
```

**Exemples concrets en Data Science :**
- Nombre de fraudes par jour dans un système mobile money
- Nombre de pannes d'un serveur par mois
- Nombre de commandes par heure sur un e-commerce
- Nombre d'accidents de la route par semaine sur un axe routier

```python
 from scipy.stats import poisson
import matplotlib.pyplot as plt
import numpy as npi

# Cas : une boutique reçoit en moyenne 3 clients par heure (λ=3)
lambda_val = 3
k = np.arange(0, 15)

prob = poisson.pmf(k, lambda_val)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribution pour λ=3
axes[0].bar(k, prob, color='coral', edgecolor='white', alpha=0.8)
axes[0].set_title(f'Distribution de Poisson (λ={lambda_val})\nNombre de clients/heure', fontsize=12)
axes[0].set_xlabel('Nombre de clients')
axes[0].set_ylabel('Probabilité')

# Comparaison de différents λ
for lam, color in [(1,'blue'), (3,'coral'), (7,'green'), (15,'purple')]:
    probs = poisson.pmf(np.arange(0, 30), lam)
    axes[1].plot(np.arange(0, 30), probs, 'o-', label=f'λ={lam}',
                 color=color, markersize=4)

axes[1].set_title('Poisson pour différentes valeurs de λ', fontsize=12)
axes[1].set_xlabel('k (nombre d\'événements)')
axes[1].legend()
plt.tight_layout()
plt.show()
]
# Application : quelle est la proba d'avoir exactement 5 clients en 1h ?
p_5_clients = poisson.pmf(5, lambda_val)
p_plus_5 = 1 - poisson.cdf(4, lambda_val)
print(f"P(X=5 clients) = {p_5_clients:.4f} ({p_5_clients*100:.2f}%)")
print(f"P(X>5 clients) = {p_plus_5:.4f} ({p_plus_5*100:.2f}%)")
```

### 2.4 La distribution binomiale

Modélise le **nombre de succès** sur n essais indépendants, chacun ayant une probabilité de succès p.

**Paramètres :** n (nb d'essais), p (probabilité de succès)

**Formule :**
```
P(X = k) = C(n,k) × p^k × (1-p)^(n-k)
```

**Exemples concrets :**
- Sur 100 emails envoyés, combien seront ouverts ? (p = taux d'ouverture)
- Sur 50 demandes de crédit, combien seront accordées ?
- Sur 200 tests PCR, combien seront positifs si le taux d'infection est 15% ?

```python
from scipy.stats import binom

# Cas : campagne emailing, 200 emails, taux d'ouverture = 25%
n, p = 200, 0.25
k = np.arange(0, 80)

prob = binom.pmf(k, n, p)

plt.figure(figsize=(12, 5))
plt.bar(k, prob, color='steelblue', edgecolor='white', alpha=0.8, width=0.8)
plt.axvline(n*p, color='red', linestyle='--', linewidth=2,
            label=f'Moyenne = n×p = {n*p}')
plt.axvline(n*p - np.sqrt(n*p*(1-p)), color='orange', linestyle=':',
            label=f'μ ± σ = {n*p:.0f} ± {np.sqrt(n*p*(1-p)):.1f}')
plt.axvline(n*p + np.sqrt(n*p*(1-p)), color='orange', linestyle=':')
plt.title('Distribution Binomiale B(200, 0.25)\nNombre d\'emails ouverts sur 200', fontsize=13)
plt.xlabel('Nombre d\'emails ouverts')
plt.ylabel('Probabilité')
plt.legend()
plt.tight_layout()
plt.show()

# Calculs utiles
print(f"Espérance (nb moyen d'ouvertures) : {n*p}")
print(f"Écart-type : {np.sqrt(n*p*(1-p)):.2f}")
print(f"P(au moins 60 ouvertures) = {1 - binom.cdf(59, n, p):.4f}")
```

**Lien avec la régression logistique :**  
La régression logistique modélise précisément une variable binomiale. Quand vous prédisez la probabilité qu'un client achète (1) ou non (0), vous estimez le paramètre p de la loi binomiale.

### 2.5 Autres distributions importantes

| Distribution | Usage ML | Paramètres |
|---|---|---|
| **Uniforme** | Initialisation des poids dans les réseaux de neurones | a (min), b (max) |
| **Exponentielle** | Modéliser le temps entre deux événements (durée session) | λ (taux) |
| **Log-normale** | Prix, revenus, durées (toujours positifs, asymétriques) | μ, σ du log |
| **Bêta** | Probabilités, taux de conversion (valeurs entre 0 et 1) | α, β |
| **Chi-carré** | Tests d'indépendance entre variables catégorielles | k (degrés de liberté) |

---

## 3. Mesures de tendance centrale

### 3.1 La moyenne arithmétique

```
x̄ = (x₁ + x₂ + ... + xₙ) / n = Σxᵢ / n
```

**Propriétés :**
- Sensible aux outliers (un seul extrême change tout)
- Optimale quand la distribution est symétrique et sans outliers
- Équivaut au **centre de gravité** de la distribution

**Code :**

```python
import numpy as np
import pandas as pd

revenus = np.array([85000, 92000, 78000, 105000, 88000,
                    91000, 76000, 450000, 83000, 89000])

moyenne = np.mean(revenus)
print(f"Moyenne : {moyenne:,.0f} FCFA")
# → 123 700 FCFA — clairement biaisée par le 450 000
```

**Quand l'utiliser en ML :**
- Imputation des valeurs manquantes sur distributions symétriques
- Calcul de la perte MSE (Mean Squared Error)
- Normalisation Z-score : `z = (x - μ) / σ`

### 3.2 La médiane

La valeur du **milieu** une fois les données triées. 50% des valeurs sont en dessous, 50% au-dessus.

**Calcul :**
- n impair : valeur à la position (n+1)/2
- n pair : moyenne des valeurs aux positions n/2 et n/2+1

```python
mediane = np.median(revenus)
print(f"Médiane : {mediane:,.0f} FCFA")
# → 88 500 FCFA — représente bien le groupe central

print(f"\nImpact de l'outlier :")
print(f"Avec  450 000 : moyenne={np.mean(revenus):,.0f}, médiane={np.median(revenus):,.0f}")
revenus_sans = revenus[revenus < 400000]
print(f"Sans  450 000 : moyenne={np.mean(revenus_sans):,.0f}, médiane={np.median(revenus_sans):,.0f}")
```

**Quand utiliser la médiane plutôt que la moyenne :**

| Situation | Préférer |
|-----------|---------|
| Distribution asymétrique (revenus, prix immobilier) | Médiane |
| Présence d'outliers confirmés | Médiane |
| Distribution symétrique, normale | Moyenne |
| Calcul de métriques ML (MAE vs MSE) | Médiane → MAE (robuste) |

**Lien ML :** La régression par médiane (quantile regression) est plus robuste que la régression OLS (moindres carrés) quand les données sont asymétriques.

### 3.3 Le mode

La valeur la **plus fréquente** dans un dataset.

```python
from scipy import stats as sc_stats
import pandas as pd

# Données catégorielles : produits vendus
produits = ['Riz', 'Huile', 'Riz', 'Tomate', 'Riz', 'Huile', 'Riz', 'Sucre']
serie = pd.Series(produits)

print(f"Mode : {serie.mode()[0]}")
print(f"Fréquences :\n{serie.value_counts()}")

# Pour données numériques continues — utiliser des bins
notes = np.array([12, 15, 14, 17, 15, 12, 18, 15, 13, 11, 15, 16])
mode_result = sc_stats.mode(notes)
print(f"\nMode des notes : {mode_result.mode} (apparaît {mode_result.count} fois)")
```

**Quand utiliser le mode :**
- Imputation de variables catégorielles (`vendeur`, `ville`, `catégorie`)
- Identifier le produit/service le plus populaire
- Trouver la classe dominante dans un problème de classification déséquilibré

### 3.4 Comparaison visuelle : Moyenne vs Médiane vs Mode

```python
import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Cas 1 : Distribution symétrique → les 3 mesures coïncident
data_sym = np.random.normal(50, 10, 1000)
for ax, data, title in zip(
    axes,
    [data_sym,
     np.concatenate([np.random.normal(30, 5, 800), np.random.normal(70, 5, 200)]),
     np.random.exponential(scale=20, size=1000)],
    ['Symétrique\n(Moyenne ≈ Médiane ≈ Mode)',
     'Bimodale\n(Mode ≠ Médiane ≠ Moyenne)',
     'Asymétrique à droite\n(revenus, prix)']
):
    ax.hist(data, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='white')
    ax.axvline(np.mean(data), color='red', linewidth=2, label=f'Moy={np.mean(data):.1f}')
    ax.axvline(np.median(data), color='green', linewidth=2, linestyle='--',
               label=f'Med={np.median(data):.1f}')
    ax.set_title(title, fontsize=11, pad=10)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.show()
```

---

## 4. Mesures de dispersion

### 4.1 La variance et l'écart-type

**Variance** : mesure l'écart quadratique moyen par rapport à la moyenne.

```
σ² = Σ(xᵢ - x̄)² / n        (variance population)
s² = Σ(xᵢ - x̄)² / (n-1)    (variance échantillon, correction de Bessel)
```

**Écart-type** = racine carrée de la variance :
```
σ = √(σ²)
```

L'écart-type a l'avantage d'être **dans la même unité** que les données.

```python
data = np.array([45000, 52000, 48000, 61000, 55000, 47000, 58000, 51000])

variance_pop = np.var(data)           # ddof=0 par défaut (population)
variance_ech = np.var(data, ddof=1)   # ddof=1 (échantillon — le plus courant)
ecart_type  =z np.std(data, ddof=1)

print(f"Variance population  : {variance_pop:,.0f}")
print(f"Variance échantillon : {variance_ech:,.0f}")
print(f"Écart-type           : {ecart_type:,.0f} FCFA")
print(f"\nInterprétation : les salaires s'écartent en moyenne de {ecart_type:,.0f} FCFA de la moyenne")
print(f"Plage typique : [{data.mean()-ecart_type:,.0f}, {data.mean()+ecart_type:,.0f}] FCFA (μ ± σ)")
```

**Pourquoi diviser par n-1 (correction de Bessel) ?**  
Quand on calcule la variance d'un *échantillon*, on utilise la moyenne de l'échantillon (x̄) plutôt que la vraie moyenne de la population (μ). Cela sous-estime légèrement la variance. Diviser par (n-1) au lieu de n corrige ce biais. En pratique : utilisez toujours `ddof=1` sauf si vous travaillez sur la totalité de la population.

**Lien ML essentiel :**

```python
from sklearn.preprocessing import StandardScaler
import numpy as np

# StandardScaler applique z = (x - μ) / σ
# Cela centre (μ=0) et normalise (σ=1) vos features
# C'est exactement la variance/écart-type qui permettent cette transformation
X = np.array([[45000], [52000], [48000], [61000], [55000]]).astype(float)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Features normalisées (z-scores) :")
print(X_scaled.flatten().round(3))
print(f"Moyenne après : {X_scaled.mean():.6f}")
print(f"Std après     : {X_scaled.std():.6f}")
```

### 4.2 Les percentiles et quartiles

**Percentile** : la valeur en dessous de laquelle se trouvent p% des données.

```
P25 = Q1  (1er quartile)  : 25% des données sont en dessous
P50 = Q2  (médiane)       : 50% des données sont en dessous
P75 = Q3  (3ème quartile) : 75% des données sont en dessous
```

**IQR (Interquartile Range) = Q3 - Q1** 

C'est la mesure de dispersion la plus robuste aux outliers.

```python
data = np.array([23000, 28000, 31000, 35000, 38000, 42000,
                 45000, 51000, 58000, 67000, 89000, 250000])

Q1  = np.percentile(data, 25)
Q2  = np.percentile(data, 50)
Q3  = np.percentile(data, 75)
IQR = Q3 - Q1

borne_inf = Q1 - 1.5 * IQR
borne_sup = Q3 + 1.5 * IQR

print(f"Q1  = {Q1:,.0f}")
print(f"Q2  = {Q2:,.0f} (médiane)")
print(f"Q3  = {Q3:,.0f}")
print(f"IQR = {IQR:,.0f}")
print(f"\nBorne inférieure : {borne_inf:,.0f}")
print(f"Borne supérieure : {borne_sup:,.0f}")

outliers = data[(data < borne_inf) | (data > borne_sup)]
print(f"\nOutliers détectés : {outliers}")
```

**Visualisation — Le boxplot :**

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Boxplot annoté
bp = axes[0].boxplot(data, patch_artist=True,
                      boxprops=dict(facecolor='lightblue'),
                      medianprops=dict(color='red', linewidth=2))

# Annotations
axes[0].annotate('Q3', xy=(1, Q3), xytext=(1.15, Q3),
                  fontsize=10, color='navy')
axes[0].annotate('Q1', xy=(1, Q1), xytext=(1.15, Q1),
                  fontsize=10, color='navy')
axes[0].annotate('Médiane', xy=(1, Q2), xytext=(1.15, Q2),
                  fontsize=10, color='red')
axes[0].set_title('Boxplot — Anatomie complète', fontsize=12)

# Comparaison de distributions
axes[1].boxplot([
    np.random.normal(50, 5, 200),   # Peu de dispersion
    np.random.normal(50, 15, 200),  # Dispersion moyenne
    np.random.normal(50, 30, 200),  # Grande dispersion
    np.concatenate([np.random.normal(30, 5, 150),
                    np.random.normal(70, 5, 50)])  # Bimodale
], labels=['σ=5', 'σ=15', 'σ=30', 'Bimodale'],
   patch_artist=True)
axes[1].set_title('Comparaison de dispersions', fontsize=12)

plt.tight_layout()
plt.show()
```

### 4.3 Le coefficient de variation (CV)

Permet de **comparer la dispersion de variables d'unités différentes**.

```
CV = (σ / |μ|) × 100    (en %)
```

```python
# Comparer la variabilité de deux produits
# Produit A : petite ville (prix stables)
# Produit B : grande ville (prix volatils)

prix_A = np.array([500, 510, 495, 505, 498, 502, 507, 496])
prix_B = np.array([1200, 1350, 1050, 1400, 1100, 1300, 1150, 1250])

cv_A = (np.std(prix_A, ddof=1) / np.mean(prix_A)) * 100
cv_B = (np.std(prix_B, ddof=1) / np.mean(prix_B)) * 100

print(f"Produit A — Moyenne : {np.mean(prix_A):.0f}, Std : {np.std(prix_A,ddof=1):.1f}, CV : {cv_A:.1f}%")
print(f"Produit B — Moyenne : {np.mean(prix_B):.0f}, Std : {np.std(prix_B,ddof=1):.1f}, CV : {cv_B:.1f}%")
print(f"\nLe Produit {'B' if cv_B > cv_A else 'A'} est plus variable relativement à sa moyenne.")
```

---

## 5. Forme de distribution — Asymétrie et Aplatissement

### 5.1 L'asymétrie (Skewness)

Mesure si la distribution est **symétrique** ou **penchée** d'un côté.

```
Skewness = E[(X-μ)³] / σ³

Interprétation :
• Skewness ≈ 0   : distribution symétrique
• Skewness > 0   : queue à droite (asymétrie positive) — ex: revenus
• Skewness < 0   : queue à gauche (asymétrie négative) — ex: âge au décès
• |Skewness| > 1 : très asymétrique → problème pour certains algos ML
```

**Relation entre moyenne, médiane et mode selon l'asymétrie :**

```
Asymétrie positive (queue droite) : Mode < Médiane < Moyenne
Symétrique                        : Mode ≈ Médiane ≈ Moyenne
Asymétrie négative (queue gauche) : Moyenne < Médiane < Mode
```

```python
from scipy.stats import skew, kurtosis

# Données asymétriques typiques en data science
revenus_log = np.random.lognormal(mean=11, sigma=0.8, size=1000)
notes = np.random.normal(14, 2.5, 1000).clip(0, 20)
ages_deces = 100 - np.random.exponential(scale=15, size=1000).clip(0, 70)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, data, title in zip(
    axes,
    [revenus_log, notes, ages_deces],
    ['Revenus (log-normale)\nAsymétrie positive',
     'Notes examen\nAsymétrie ~ 0 (normale)',
     'Âge au décès (simulé)\nAsymétrie négative']
):
    ax.hist(data, bins=50, density=True, alpha=0.7,
            color='steelblue', edgecolor='white')
    ax.axvline(np.mean(data), color='red', lw=2, label=f'Moy={np.mean(data):.1f}')
    ax.axvline(np.median(data), color='green', lw=2, linestyle='--',
               label=f'Med={np.median(data):.1f}')
    s = skew(data)
    ax.set_title(f'{title}\nSkewness = {s:.2f}', fontsize=11)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.show()

# Impact sur ML : transformer pour normaliser
print("Traitement de l'asymétrie positive (revenus) :")
print(f"Avant transformation — Skewness : {skew(revenus_log):.3f}")
print(f"Log transform       — Skewness : {skew(np.log(revenus_log)):.3f}")
print(f"Sqrt transform      — Skewness : {skew(np.sqrt(revenus_log)):.3f}")
```

**Impact sur le ML :**
- Les arbres de décision et forêts aléatoires sont **robustes** à l'asymétrie
- La régression linéaire suppose la normalité des résidus → **transformer** les features très asymétriques (log, sqrt, Box-Cox)
- Les réseaux de neurones sont sensibles à l'échelle mais peu à la forme → normaliser

### 5.2 L'aplatissement (Kurtosis)

Mesure l'importance des **queues** de la distribution par rapport à une normale.

```
Kurtosis = E[(X-μ)⁴] / σ⁴

Kurtosis d'excès = Kurtosis - 3

• Kurtosis excès ≈ 0  : distribution mésokurtique (normale)
• Kurtosis excès > 0  : distribution leptokurtique (queues épaisses → outliers fréquents)
• Kurtosis excès < 0  : distribution platykurtique (queues fines → peu d'extrêmes)
```

```python
from scipy.stats import kurtosis, norm, t, uniform

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x = np.linspace(-5, 5, 1000)

# Comparaison sur le même graphique
distributions = [
    (norm.pdf(x, 0, 1),      'Normale (K=0)', 'blue'),
    (t.pdf(x, df=3),          'Student t df=3 (K>0, queues épaisses)', 'red'),
    (uniform.pdf(x, -3, 6),   'Uniforme (K<0, queues fines)', 'green'),
]

for pdf, label, kcolor in distributions:
    axes[0].plot(x, pdf, linewidth=2, label=label, color=color)

axes[0].set_title('Kurtosis — Comparaison des queues', fontsize=12)
axes[0].legend(fontsize=9)
axes[0].set_ylim(0, 0.6)

# Kurtosis d'une distribution de revenus
revenus = np.random.lognormal(11, 0.8, 1000)
axes[1].hist(revenus, bins=50, density=True, alpha=0.7, color='coral')
k = kurtosis(revenus)   # kurtosis excès (Fisher)
axes[1].set_title(f'Revenus — Kurtosis excès = {k:.2f}\n(queues épaisses → outliers fréquents)', fontsize=11)

plt.tight_layout()
plt.show()

print("Tableau de référence Kurtosis excès (scipy.stats.kurtosis) :")
print(f"  Normale     : {kurtosis(np.random.normal(0,1,10000)):.2f} (≈0)")
print(f"  Revenus     : {kurtosis(revenus):.2f}  (queues épaisses)")
print(f"  Uniforme    : {kurtosis(np.random.uniform(0,1,10000)):.2f} (queues fines)")
```

---

## 6. Corrélation et covariance

### 6.1 La covariance

Mesure si deux variables **varient ensemble** et dans quel sens.

```
Cov(X, Y) = Σ(xᵢ - x̄)(yᵢ - ȳ) / (n-1)

• Cov > 0 : X et Y augmentent ensemble
• Cov < 0 : X augmente quand Y diminue
• Cov = 0 : aucune relation linéaire
```

**Problème :** la covariance dépend des unités. Impossible de comparer `Cov(prix, quantite)` à `Cov(age, salaire)`.

### 6.2 Le coefficient de corrélation de Pearson

Normalise la covariance pour obtenir une valeur **sans unité** entre -1 et +1.

```
r = Cov(X, Y) / (σX × σY)

• r = +1 : corrélation positive parfaite
• r = -1 : corrélation négative parfaite
• r ≈  0 : aucune corrélation linéaire
• |r| > 0.7 : corrélation forte
• |r| ∈ [0.4, 0.7] : corrélation modérée
• |r| < 0.4 : corrélation faible
```

**Attyention — Corrélation ≠ Causalité !**  
Deux variables peuvent être fortement corrélées sans que l'une cause l'autre (corrélation fallacieuse / spurious correlation).

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

np.random.seed(42)

# Dataset : 100 ventes de produits alimentaires
n = 100
df = pd.DataFrame({
    'prix':           np.random.lognormal(7, 0.5, n),
    'quantite':       np.random.randint(10, 200, n),
    'temperature_C':  np.random.uniform(20, 35, n),
    'jour_semaine':   np.random.randint(1, 8, n),
    'promotions':     np.random.randint(0, 5, n),
})

# La variable dépendante (à prédire)
df['ventes'] = (
    0.7 * df['quantite']
    + 0.5 * df['promotions'] * 1000
    - 0.3 * df['prix']
    + 2 * df['temperature_C']
    + np.random.normal(0, 500, n)
)

# ── Matrice de corrélation ──────────────────────────────────────────────
corr_matrix = df.corr()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Heatmap complète
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    annot=True, fmt='.2f',
    cmap='RdYlGn',       # Rouge → Jaune → Vert
    center=0,
    vmin=-1, vmax=1,
    mask=mask,           # Triangle supérieur masqué (redondant)
    square=True,
    linewidths=0.5,
    ax=axes[0]
)
axes[0].set_title('Matrice de corrélation de Pearson\n(triangle inférieur)', fontsize=12)

# Corrélations avec la variable cible seulement
corr_target = corr_matrix['ventes'].drop('ventes').sort_values(key=abs, ascending=False)
colors = ['green' if v > 0 else 'red' for v in corr_target.values]
axes[1].barh(corr_target.index, corr_target.values, color=colors, alpha=0.8)
axes[1].axvline(0, color='black', linewidth=0.8)
axes[1].axvline(0.4, color='green', linestyle='--', alpha=0.5, label='Seuil 0.4')
axes[1].axvline(-0.4, color='red', linestyle='--', alpha=0.5)
axes[1].set_title('Corrélations avec "ventes"\n(variable cible)', fontsize=12)
axes[1].legend()

plt.tight_layout()
plt.show()

print("Corrélations avec 'ventes' :")
print(corr_target.round(3).to_string())
```

### 6.3 Corrélation de Spearman

Mesure les **relations monotones** (pas nécessairement linéaires) en travaillant sur les **rangs** plutôt que les valeurs brutes.

**Quand l'utiliser :**
- Variables ordinales (`faible < moyen < élevé`)
- Relations non-linéaires
- Présence d'outliers (moins sensible que Pearson)
- Données ne suivant pas une loi normale

```python
from scipy.stats import pearsonr, spearmanr

# Relation non-linéaire : score de satisfaction vs attente (en minutes)
attente = np.array([1, 2, 3, 5, 8, 12, 15, 20, 25, 30, 45, 60])
satisfaction = np.array([9.5, 9.2, 8.8, 8.0, 7.0, 5.5, 4.5, 3.5, 3.0, 2.5, 2.0, 1.5])

r_pearson, p_pearson = pearsonr(attente, satisfaction)
r_spearman, p_spearman = spearmanr(attente, satisfaction)

print(f"Pearson  r = {r_pearson:.3f}  (p={p_pearson:.4f})")
print(f"Spearman ρ = {r_spearman:.3f}  (p={p_spearman:.4f})")

# Spearman plus élevé car la relation est monotone décroissante mais pas linéaire

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(attente, satisfaction, s=80, color='steelblue')
axes[0].set_xlabel('Attente (minutes)')
axes[0].set_ylabel('Satisfaction (0-10)')
axes[0].set_title(f'Relation non-linéaire\nPearson={r_pearson:.3f}, Spearman={r_spearman:.3f}')

# Anscombe's Quartet — même corrélation, formes totalement différentes
# Illustre l'importance de VISUALISER avant de conclure
quartet_x = {
    'I':  [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5],
    'II': [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5],
}
quartet_y = {
    'I':  [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
    'II': [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
}

for key, color in [('I', 'blue'), ('II', 'red')]:
    r, _ = pearsonr(quartet_x[key], quartet_y[key])
    axes[1].scatter(quartet_x[key], quartet_y[key], s=80, color=color,
                    alpha=0.7, label=f'Série {key} (r={r:.2f})')

axes[1].set_title("Anscombe's Quartet\n(même r, formes très différentes)", fontsize=11)
axes[1].legend()

plt.tight_layout()
plt.show()
```

### 6.4 La multicollinéarité — problème critique en ML

En régression linéaire, si deux features sont très corrélées entre elles, le modèle devient instable (les coefficients explosent).

```python
# Détection de la multicollinéarité avec la matrice de corrélation
from itertools import combinations

def detecter_multicolinearite(df_features, seuil=0.85):
    """Identifie les paires de variables trop corrélées."""
    corr = df_features.corr()
    problemes = []
    for c1, c2 in combinations(corr.columns, 2):
        r = corr.loc[c1, c2]
        if abs(r) > seuil:
            problemes.append((c1, c2, round(r, 3)))
    return problemes

# Exemple : revenu, revenu_annuel, revenu_mensuel sont colinéaires
df_multi = pd.DataFrame({
    'age':            np.random.randint(20, 60, 100),
    'revenu_mensuel': np.random.normal(500000, 100000, 100),
    'revenu_annuel':  None,  # à remplir
    'experience':     None,  # fortement liée à l'âge
    'score_credit':   np.random.randint(300, 850, 100),
})
df_multi['revenu_annuel'] = df_multi['revenu_mensuel'] * 12 + np.random.normal(0, 50000, 100)
df_multi['experience'] = df_multi['age'] - 22 + np.random.randint(-2, 3, 100)

problemes = detecter_multicolinearite(df_multi.dropna())
print("Paires multicolinéaires détectées :")
for c1, c2, r in problemes:
    print(f"  {c1} ↔ {c2} : r = {r}")
print("\nAction : conserver UNE des variables de chaque paire")
```

---

## 7. Tests statistiques d'hypothèse

### 7.1 Le cadre des tests statistiques

Un test statistique permet de **décider, à partir d'un échantillon**, si une hypothèse sur la population est vraisemblable.

**Vocabulaire essentiel :**

| Terme | Définition |
|-------|-----------|
| H₀ (hypothèse nulle) | L'hypothèse "par défaut" qu'on cherche à réfuter |
| H₁ (hypothèse alternative) | Ce qu'on veut démontrer |
| p-value | Probabilité d'obtenir un résultat aussi extrême si H₀ est vraie |
| α (seuil) | Seuil de décision, généralement 0.05 (5%) |
| Erreur type I | Rejeter H₀ alors qu'elle est vraie (faux positif) |
| Erreur type II | Ne pas rejeter H₀ alors qu'elle est fausse (faux négatif) |

**Règle de décision :**
```
Si p-value < α (0.05) : on REJETTE H₀ → résultat statistiquement significatif
Si p-value ≥ α (0.05) : on NE PEUT PAS rejeter H₀
```

> ** p-value < 0.05 ne veut pas dire que H₁ est vraie.** Cela signifie seulement que les données sont difficilement explicables si H₀ était vraie.

### 7.2 Test t de Student — comparer deux moyennes

Répond à : "Les moyennes de deux groupes sont-elles significativement différentes ?"

```python
from scipy.stats import ttest_ind, ttest_rel, ttest_1samp
import numpy as np

# Cas 1 : Comparer les performances de deux groupes d'étudiants
# H₀ : les deux groupes ont la même moyenne
# H₁ : les moyennes sont différentes

np.random.seed(42)
groupe_A = np.random.normal(loc=13.5, scale=2.5, size=30)  # Sans tutorat
groupe_B = np.random.normal(loc=14.8, scale=2.3, size=30)  # Avec tutorat

t_stat, p_val = ttest_ind(groupe_A, groupe_B, equal_var=True)

print("=== Test t de Student (deux échantillons indépendants) ===")
print(f"Moyenne groupe A : {groupe_A.mean():.2f}")
print(f"Moyenne groupe B : {groupe_B.mean():.2f}")
print(f"Différence       : {groupe_B.mean() - groupe_A.mean():.2f}")
print(f"t-statistique    : {t_stat:.3f}")
print(f"p-value          : {p_val:.4f}")
print()
alpha = 0.05
if p_val < alpha:
    print(f"✓ p={p_val:.4f} < α={alpha} → On REJETTE H₀")
    print("  Le tutorat a un effet statistiquement significatif sur les notes.")
else:
    print(f"✗ p={p_val:.4f} ≥ α={alpha} → On ne peut pas rejeter H₀")
    print("  Pas de différence significative détectée.")
```

### 7.3 Test du Chi-carré — indépendance entre variables catégorielles

Répond à : "Ces deux variables catégorielles sont-elles liées ?"

```python
from scipy.stats import chi2_contingency
import pandas as pd
import numpy as np

# H₀ : Le statut de paiement est indépendant de la ville du client
# H₁ : Le statut de paiement dépend de la ville

tableau = pd.DataFrame({
    'Douala':   [120, 30, 15],
    'Yaoundé':  [95, 45, 20],
    'Bafoussam':[60, 25, 8],
}, index=['Payé', 'En retard', 'Impayé'])

print("Tableau de contingence observé :")
print(tableau)

chi2, p_val, ddl, expected = chi2_contingency(tableau)

print(f"\nChi² = {chi2:.3f}")
print(f"Degrés de liberté = {ddl}")
print(f"p-value = {p_val:.4f}")

if p_val < 0.05:
    print("\n✓ Résultat significatif → La ville influence le statut de paiement")
    print("  → Cette variable 'ville' a un pouvoir prédictif pour un modèle de scoring crédit")
else:
    print("\n✗ Pas de relation significative détectée")

# Tableau des fréquences attendues (sous H₀)
expected_df = pd.DataFrame(expected, columns=tableau.columns, index=tableau.index)
print("\nFréquences attendues sous H₀ :")
print(expected_df.round(1))
```

### 7.4 Test de Shapiro-Wilk — vérifier la normalité

Répond à : "Cette variable suit-elle une loi normale ?"

```python
from scipy.stats import shapiro, normaltest

# H₀ : les données suivent une loi normale
# H₁ : les données ne suivent pas une loi normale

# Données 1 : notes d'examen (potentiellement normales)
notes = np.random.normal(14, 2, 50)

# Données 2 : revenus (typiquement log-normaux)
revenus = np.random.lognormal(11, 0.8, 50)

for nom, data in [('Notes (normale)', notes), ('Revenus (log-normale)', revenus)]:
    stat, p = shapiro(data)
    print(f"{nom}")
    print(f"  Statistique W = {stat:.4f}, p-value = {p:.4f}")
    if p > 0.05:
        print(f"  ✓ Données normalement distribuées (p={p:.3f} > 0.05)")
    else:
        print(f"  ✗ Données NON normalement distribuées (p={p:.3f} < 0.05)")
        print(f"  → Envisager une transformation log ou sqrt avant certains algos ML")
    print()
```

**Lien ML :** Avant d'utiliser un modèle supposant la normalité (LDA, OLS), vérifiez avec Shapiro-Wilk. Si rejeté → transformer (log, sqrt, Box-Cox) ou choisir un algorithme non-paramétrique.

---

## 8. L'Analyse Exploratoire des Données (EDA)

### 8.1 Qu'est-ce que l'EDA ?

L'EDA est une **philosophie d'analyse** introduite par John Tukey (1977). Son principe : **avant de modéliser, comprendre**. L'EDA répond à des questions comme :

- Quelles sont les distributions de mes variables ?
- Y a-t-il des outliers ? Des valeurs manquantes ? Des doublons ?
- Quelles variables sont corrélées entre elles ?
- Y a-t-il des groupes naturels dans les données ?
- Quelles features semblent les plus informatives pour prédire ma cible ?

### 8.2 Le pipeline EDA systématique

```
Étape 1 : Comprendre le contexte métier
          → Qui a collecté ces données ? Pourquoi ? Comment ?

Étape 2 : Exploration structurelle
          → shape, info(), dtypes, describe()

Étape 3 : Qualité des données
          → NaN, doublons, types incohérents, valeurs impossibles

Étape 4 : Analyse univariée
          → Distribution de chaque variable séparément

Étape 5 : Analyse bivariée
          → Relations entre paires de variables

Étape 6 : Analyse multivariée
          → Patterns impliquant 3+ variables simultanément

Étape 7 : Feature Engineering préliminaire
          → Créer de nouvelles variables révélées par l'EDA

Étape 8 : Rapport et hypothèses
          → Documenter les insights, formuler des hypothèses
```

### 8.3 Étape 1-3 : Exploration structurelle et qualité

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro, skew, kurtosis

# Dataset simulé : scoring crédit simplifié (contexte Afrique)
np.random.seed(42)
n = 500

df = pd.DataFrame({
    'age':              np.random.randint(18, 65, n),
    'revenu_mensuel':   np.random.lognormal(12.5, 0.6, n).astype(int),
    'anciennete_emploi':np.random.randint(0, 30, n),
    'nb_dependants':    np.random.randint(0, 8, n),
    'montant_credit':   np.random.lognormal(14, 0.5, n).astype(int),
    'duree_credit_mois':np.random.choice([12, 24, 36, 48, 60], n),
    'historique_retard':np.random.randint(0, 5, n),
    'type_emploi':      np.random.choice(['Salarié','Indépendant','Fonctionnaire','Informel'], n,
                                          p=[0.35, 0.30, 0.20, 0.15]),
    'region':           np.random.choice(['Littoral','Centre','Ouest','Sud','Adamaoua'], n),
})

# Variable cible : défaut de paiement (0=bon payeur, 1=défaut)
df['defaut'] = (
    (df['historique_retard'] > 2).astype(int) * 0.5 +
    (df['revenu_mensuel'] < 150000).astype(int) * 0.3 +
    (df['nb_dependants'] > 4).astype(int) * 0.2 +
    np.random.uniform(0, 1, n) * 0.3
) > 0.5
df['defaut'] = df['defaut'].astype(int)

# Introduire des problèmes réalistes
df.loc[np.random.choice(df.index, 25), 'revenu_mensuel'] = np.nan
df.loc[np.random.choice(df.index, 10), 'age'] = 0   # valeurs impossibles
df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)

print("=" * 60)
print("ÉTAPE 1 — RAPPORT D'AUDIT INITIAL")
print("=" * 60)
print(f"\nDimensions    : {df.shape[0]} lignes × {df.shape[1]} colonnes")
print(f"Variables cible  : 'defaut' (binaire 0/1)")
print(f"Taux de défaut   : {df['defaut'].mean():.1%}")

print("\n--- Types et valeurs manquantes ---")
audit = pd.DataFrame({
    'dtype':   df.dtypes,
    'non_null': df.count(),
    'null_count': df.isnull().sum(),
    'null_pct': (df.isnull().sum() / len(df) * 100).round(1),
    'unique': df.nunique(),
})
print(audit)

print(f"\nNombre de doublons exacts : {df.duplicated().sum()}")
print(f"Valeurs impossibles (age=0) : {(df['age']==0).sum()}")
```

### 8.4 Étape 4 : Analyse univariée

```python
# ── Variables numériques ─────────────────────────────────────────────────────
df_clean = df.copy()
df_clean = df_clean[df_clean['age'] > 0]       # Supprimer valeurs impossibles
df_clean = df_clean.drop_duplicates()
df_clean['revenu_mensuel'].fillna(df_clean['revenu_mensuel'].median(), inplace=True)

num_cols = ['age', 'revenu_mensuel', 'anciennete_emploi',
            'nb_dependants', 'montant_credit', 'historique_retard']

fig, axes = plt.subplots(3, 2, figsize=(14, 12))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    data = df_clean[col]
    s = skew(data)
    k = kurtosis(data)
    _, p_norm = shapiro(data.sample(min(50, len(data)), random_state=0))

    axes[i].hist(data, bins=40, alpha=0.7, color='steelblue',
                  edgecolor='white', density=True)
    axes[i].axvline(data.mean(), color='red', lw=2, label=f'μ={data.mean():.0f}')
    axes[i].axvline(data.median(), color='green', lw=2, linestyle='--',
                     label=f'Med={data.median():.0f}')

    normality = "✓ Normale" if p_norm > 0.05 else "✗ Non-normale"
    axes[i].set_title(f'{col}\nSkew={s:.2f} | Kurt={k:.2f} | {normality}', fontsize=10)
    axes[i].legend(fontsize=8)

plt.suptitle('Analyse univariée — Variables numériques', fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

# Rapport statistique résumé
print("\n=== RAPPORT STATISTIQUE RÉSUMÉ ===")
for col in num_cols:
    data = df_clean[col]
    s = skew(data)
    _, p = shapiro(data.sample(min(50, len(data)), random_state=0))
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    n_outliers = ((data < Q1-1.5*IQR) | (data > Q3+1.5*IQR)).sum()
    print(f"\n{col}:")
    print(f"  Moy={data.mean():.1f}, Med={data.median():.1f}, Std={data.std():.1f}")
    print(f"  Skewness={s:.2f} {'(⚠ asymétrique)' if abs(s)>1 else '(ok)'}")
    print(f"  Normalité (Shapiro) : {'✓ OK' if p>0.05 else '✗ Non-normale'} (p={p:.3f})")
    print(f"  Outliers IQR : {n_outliers} valeurs")
```

```python
# ── Variables catégorielles ──────────────────────────────────────────────────
cat_cols = ['type_emploi', 'region', 'duree_credit_mois']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, col in zip(axes, cat_cols):
    counts = df_clean[col].value_counts()
    pcts = counts / len(df_clean) * 100

    bars = ax.bar(counts.index.astype(str), counts.values,
                   color=sns.color_palette('Set2', len(counts)),
                   edgecolor='white')

    # Annotations pourcentages
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)

    ax.set_title(f'{col}\n({df_clean[col].nunique()} catégories)', fontsize=11)
    ax.set_xlabel('')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')

plt.suptitle('Analyse univariée — Variables catégorielles', fontsize=14)
plt.tight_layout()
plt.show()
```

### 8.5 Étape 5 : Analyse bivariée

```python
# ── Numérique vs Numérique : scatter + corrélation ────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

pairs = [
    ('age', 'revenu_mensuel'),
    ('revenu_mensuel', 'montant_credit'),
    ('anciennete_emploi', 'revenu_mensuel'),
    ('historique_retard', 'revenu_mensuel'),
    ('age', 'anciennete_emploi'),
    ('montant_credit', 'duree_credit_mois'),
]

for ax, (x, y) in zip(axes, pairs):
    r = df_clean[[x, y]].corr().iloc[0,1]
    color = 'steelblue' if abs(r) < 0.4 else 'coral' if abs(r) < 0.7 else 'darkred'
    ax.scatter(df_clean[x], df_clean[y], alpha=0.4, s=20, color=color)
    # Ligne de régression
    z = np.polyfit(df_clean[x].fillna(df_clean[x].median()),
                    df_clean[y].fillna(df_clean[y].median()), 1)
    p_line = np.poly1d(z)
    x_line = np.linspace(df_clean[x].min(), df_clean[x].max(), 100)
    ax.plot(x_line, p_line(x_line), 'r-', linewidth=2, alpha=0.8)
    ax.set_xlabel(x, fontsize=9)
    ax.set_ylabel(y, fontsize=9)
    force = "forte" if abs(r)>0.7 else "modérée" if abs(r)>0.4 else "faible"
    ax.set_title(f'{x} vs {y}\nr = {r:.3f} ({force})', fontsize=10)

plt.suptitle('Analyse bivariée — Paires de variables numériques', fontsize=14, y=1.01)
plt.tight_layout()
plt.show()
```

```python
# ── Numérique vs Cible (binaire) : Boxplot + Violin ───────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    # Boxplot par groupe (défaut=0 vs défaut=1)
    groups = [df_clean.loc[df_clean['defaut']==0, col].dropna(),
              df_clean.loc[df_clean['defaut']==1, col].dropna()]

    bp = axes[i].boxplot(groups, patch_artist=True, labels=['Bon payeur (0)', 'Défaut (1)'])
    bp['boxes'][0].set_facecolor('lightgreen')
    bp['boxes'][1].set_facecolor('lightcoral')

    # Test de significativité (t-test)
    from scipy.stats import ttest_ind
    t_stat, p_val = ttest_ind(groups[0], groups[1])
    sig = "★ Significatif" if p_val < 0.05 else "Non significatif"

    axes[i].set_title(f'{col}\np={p_val:.4f} | {sig}', fontsize=10)
    axes[i].set_ylabel(col, fontsize=9)

plt.suptitle('Analyse bivariée — Variables numériques vs Cible "défaut"',
             fontsize=13, y=1.01)
plt.tight_layout()
plt.show()
```

```python
# ── Catégorielle vs Cible : Taux de défaut par catégorie ──────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, col in zip(axes, ['type_emploi', 'region', 'duree_credit_mois']):
    taux_defaut = df_clean.groupby(col)['defaut'].agg(['mean', 'count'])
    taux_defaut = taux_defaut.sort_values('mean', ascending=False)

    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(taux_defaut)))
    bars = ax.bar(taux_defaut.index.astype(str),
                   taux_defaut['mean'] * 100,
                   color=colors, edgecolor='white')

    ax.axhline(df_clean['defaut'].mean() * 100, color='navy',
                linestyle='--', linewidth=2, label=f"Taux global={df_clean['defaut'].mean()*100:.1f}%")

    for bar, (_, row) in zip(bars, taux_defaut.iterrows()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'n={row["count"]:.0f}', ha='center', fontsize=8)

    ax.set_title(f'Taux de défaut par {col}', fontsize=11)
    ax.set_ylabel('Taux de défaut (%)')
    ax.legend(fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')

plt.suptitle('Variables catégorielles vs Cible — Pouvoir discriminant', fontsize=13)
plt.tight_layout()
plt.show()
```

### 8.6 Étape 6 : Analyse multivariée

```python
# ── Pairplot complet (Seaborn) ────────────────────────────────────────────────
subset = df_clean[['age', 'revenu_mensuel', 'montant_credit',
                    'historique_retard', 'defaut']].sample(200, random_state=42)

g = sns.pairplot(
    subset,
    hue='defaut',
    palette={0: 'steelblue', 1: 'coral'},
    plot_kws={'alpha': 0.5, 's': 20},
    diag_kind='hist',
    height=2.5
)
g.fig.suptitle('Pairplot — Relations entre toutes les variables (hue=défaut)',
               y=1.02, fontsize=14)
plt.show()
```

```python
# ── Heatmap de corrélation avancée ────────────────────────────────────────────
plt.figure(figsize=(12, 10))

# Inclure la variable cible
corr = df_clean[num_cols + ['defaut']].corr()

# Masque triangle supérieur
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0,
    vmin=-1, vmax=1,
    square=True,
    linewidths=0.5,
    cbar_kws={'shrink': 0.8, 'label': 'Corrélation de Pearson'}
)
plt.title('Matrice de corrélation complète\n(inclut la variable cible "défaut")',
          fontsize=13, pad=15)
plt.tight_layout()
plt.show()

# Résumé : features les plus corrélées avec la cible
print("=== IMPORTANCE DES FEATURES (corrélation avec 'défaut') ===")
importance = corr['defaut'].drop('defaut').abs().sort_values(ascending=False)
for feat, val in importance.items():
    force = "★★★" if val>0.4 else "★★" if val>0.2 else "★"
    print(f"  {force} {feat:<25} : |r| = {val:.3f}")
```

```python
# ── Analyse segmentée : revenu × type_emploi × défaut ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Violin plot : distribution du revenu par type_emploi et défaut
data_violin = df_clean[df_clean['revenu_mensuel'] < 2000000]

sns.violinplot(
    data=data_violin,
    x='type_emploi',
    y='revenu_mensuel',
    hue='defaut',
    split=True,
    palette={0: 'lightgreen', 1: 'lightcoral'},
    ax=axes[0]
)
axes[0].set_title('Distribution des revenus par type d\'emploi\n(vert=bon payeur, rouge=défaut)',
                   fontsize=11)
axes[0].set_ylabel('Revenu mensuel (FCFA)')
axes[0].tick_params(axis='x', rotation=30)

# Bubble chart : ancienneté vs revenu, taille = montant crédit, couleur = défaut
sample = df_clean.sample(100, random_state=0).copy()
sample['revenu_mensuel'] = sample['revenu_mensuel'].fillna(sample['revenu_mensuel'].median())

scatter = axes[1].scatter(
    sample['anciennete_emploi'],
    sample['revenu_mensuel'],
    s=sample['montant_credit'] / 5000,
    c=sample['defaut'],
    cmap='RdYlGn_r',
    alpha=0.7,
    edgecolors='white',
    linewidth=0.5
)
plt.colorbar(scatter, ax=axes[1], label='Défaut (0=non, 1=oui)')
axes[1].set_xlabel('Ancienneté emploi (années)')
axes[1].set_ylabel('Revenu mensuel (FCFA)')
axes[1].set_title('Ancienneté vs Revenu\n(taille = montant crédit, couleur = défaut)',
                   fontsize=11)

plt.suptitle('Analyse multivariée — Scoring crédit', fontsize=14, y=1.01)
plt.tight_layout()
plt.show()
```

### 8.7 Étape 7 : Feature Engineering guidé par l'EDA

L'EDA vous indique quelles nouvelles variables créer.

```python
# ── Feature Engineering basé sur les insights EDA ────────────────────────────
df_fe = df_clean.copy()

# Insight 1 : Le ratio montant_credit / revenu est plus informative
#             que les deux variables séparément
df_fe['ratio_endettement'] = df_fe['montant_credit'] / (df_fe['revenu_mensuel'] + 1)

# Insight 2 : Le revenu par dependant peut signaler une contrainte réelle
df_fe['revenu_par_dep'] = df_fe['revenu_mensuel'] / (df_fe['nb_dependants'] + 1)

# Insight 3 : Score de risque composite (avant modèle formel)
df_fe['score_risque'] = (
    (df_fe['historique_retard'] / 4) * 0.40 +
    (df_fe['ratio_endettement'] / df_fe['ratio_endettement'].quantile(0.95)) * 0.35 +
    (1 - df_fe['anciennete_emploi'] / 30) * 0.25
).clip(0, 1)

# Insight 4 : Tranche d'âge
df_fe['tranche_age'] = pd.cut(
    df_fe['age'],
    bins=[0, 25, 35, 45, 65],
    labels=['18-25', '26-35', '36-45', '46+']
)

# Valider les nouvelles features
nouvelles_cols = ['ratio_endettement', 'revenu_par_dep', 'score_risque']
corr_nouvelles = df_fe[nouvelles_cols + ['defaut']].corr()['defaut'].drop('defaut')

print("=== NOUVELLES FEATURES — Corrélation avec 'défaut' ===")
for col, r in corr_nouvelles.abs().sort_values(ascending=False).items():
    print(f"  {col:<25} : |r| = {r:.3f}")

print("\nComparaison avec les features originales :")
print(f"  historique_retard      : |r| = {df_fe[['historique_retard','defaut']].corr().iloc[0,1]:.3f}")
print(f"  ratio_endettement (new): |r| = {corr_nouvelles['ratio_endettement']:.3f}")
```

### 8.8 Étape 8 : Rapport final et hypothèses

```python
# ── Rapport EDA structuré ─────────────────────────────────────────────────────

rapport = """
╔══════════════════════════════════════════════════════════════════════╗
║              RAPPORT EDA — SCORING CRÉDIT SIMPLIFIÉ                 ║
╚══════════════════════════════════════════════════════════════════════╝

 RÉSUMÉ DES DONNÉES
  • Dataset : {n_lignes} observations × {n_cols} variables
  • Variable cible : 'defaut' — taux de défaut global : {taux:.1f}%
  • Valeurs manquantes : revenu_mensuel ({nan_rev}%)
  • Doublons supprimés : {dup} lignes

 PROBLÈMES IDENTIFIÉS ET CORRIGÉS
  ✓ Valeurs impossibles : age=0 supprimées
  ✓ Doublons exacts supprimés
  ✓ revenu_mensuel imputé par la médiane

 DISTRIBUTIONS
  • revenu_mensuel : fortement asymétrique à droite (skew={skew_rev:.2f})
    → Recommandation : transformer en log(revenu) avant régression
  • age, ancienneté : distributions quasi-normales → OK
  • historique_retard : distribution discrète [0-4]

 CORRELATIONS CLÉS (avec la cible 'défaut')
  ★★★ historique_retard  : plus forte corrélation positive (+)
  ★★  revenu_mensuel     : corrélation négative (revenus élevés = moins de défauts)
  ★★  ratio_endettement  : feature engineerée, meilleure que les originales
  ★   nb_dependants      : faible mais significatif

 FEATURES CATÉGORIELLES
  • type_emploi : secteur Informel a le taux de défaut le PLUS ÉLEVÉ
  • region : faibles différences inter-régionales (p > 0.05)
  → Recommandation : encoder type_emploi (OHE ou target encoding)
  → Recommandation : potentiellement droppper 'region' (peu discriminante)

 HYPOTHÈSES POUR LA MODÉLISATION
  1. Un modèle basé sur [historique_retard, revenu_mensuel, ratio_endettement,
     type_emploi] devrait capturer l'essentiel du signal
  2. Le revenu doit être transformé (log) ou normalisé (StandardScaler)
  3. Les outliers de revenu_mensuel (>1.5M) doivent être plafonnés
     ou traités séparément
  4. La classe 'Informel' mérite d'être un feature binaire explicite

 PROCHAINES ÉTAPES
  → Semaine 5 : Régression logistique et arbres de décision sur ce dataset
  → Feature selection formelle (information mutuelle, RFE)
  → Validation croisée stratifiée (dataset déséquilibré : {taux:.0f}% positifs)
"""

print(rapport.format(
    n_lignes=len(df_clean),
    n_cols=df_clean.shape[1],
    taux=df_clean['defaut'].mean()*100,
    nan_rev=round(df['revenu_mensuel'].isnull().sum()/len(df)*100, 1),
    dup=df.duplicated().sum(),
    skew_rev=round(skew(df_clean['revenu_mensuel'].dropna()), 2),
))
```

---

## 9. Mini-projet EDA noté

> **Livrable :** Notebook Jupyter complet avec cellules Markdown documentées  
> **Barème :** 20 points  
> **À remettre :** Fin de la semaine (sur GitHub dans `semaine-4/EDA_VOTRE_NOM.ipynb`)

### 9.1 Sujet : Analyse des prix alimentaires au Cameroun

Utilisez le dataset généré ci-dessous (ou un dataset CSV réel de l'INS si disponible).

```python
# Génération du dataset pour le mini-projet
import pandas as pd
import numpy as np

np.random.seed(2024)
n = 600

produits_info = {
    'Riz (1kg)':        (480, 80),
    'Huile (1L)':       (1150, 200),
    'Tomate (kg)':      (280, 120),
    'Plantain (kg)':    (320, 90),
    'Poulet (kg)':      (2400, 400),
    'Igname (kg)':      (450, 100),
    'Poisson fumé (kg)':(3600, 600),
    'Arachide (kg)':    (650, 120),
    'Manioc (kg)':      (180, 50),
    'Sucre (1kg)':      (580, 60),
}

marches = {
    'Mokolo':         'Douala',
    'Sandaga':        'Douala',
    'New-Bell':       'Douala',
    'Mfoundi':        'Yaoundé',
    'Mvog-Mbi':       'Yaoundé',
    'Marché Central': 'Yaoundé',
    'Marché Biyem':   'Yaoundé',
    'Grand Marché':   'Bafoussam',
}

data = []
for _ in range(n):
    prod = np.random.choice(list(produits_info.keys()))
    marche = np.random.choice(list(marches.keys()))
    ville = marches[marche]
    mu, sigma = produits_info[prod]
    mois = np.random.choice(['Jan','Fév','Mar','Avr','Mai','Jun'], p=[0.2,0.2,0.2,0.15,0.15,0.1])
    # Variation saisonnière
    coeff_saisonnier = 1.1 if mois in ['Avr','Mai'] else 0.95 if mois in ['Jan','Fév'] else 1.0
    prix = max(50, int(np.random.normal(mu * coeff_saisonnier, sigma)))
    qty  = np.random.randint(1, 100)
    collecteur = np.random.choice(['Enquêteur_A','Enquêteur_B','Enquêteur_C'])
    data.append({
        'mois':mois,'marche':marche,'ville':ville,'produit':prod,
        'prix_fcfa':prix,'quantite':qty,'total':prix*qty,'collecteur':collecteur
    })

df_projet = pd.DataFrame(data)

# Problèmes à découvrir par l'étudiant
df_projet.loc[np.random.choice(df_projet.index,20),'prix_fcfa'] = np.nan
df_projet.loc[np.random.choice(df_projet.index,5),'prix_fcfa']  = df_projet['prix_fcfa'] * 10
df_projet = pd.concat([df_projet, df_projet.sample(15,random_state=7)], ignore_index=True)

# Sauvegarder
df_projet.to_csv('prix_alimentaires_cameroun.csv', index=False, encoding='utf-8')
print(f"Dataset sauvegardé : {df_projet.shape}")
print(df_projet.head())
```

### 9.2 Tâches à réaliser (20 points)

| # | Tâche | Points |
|---|-------|--------|
| 1 | Audit complet : shape, types, NaN, doublons, valeurs impossibles | 3 pts |
| 2 | Nettoyage justifié : traitement NaN, outliers, doublons | 3 pts |
| 3 | Analyse univariée de toutes les variables (distributions, skew, stats) | 3 pts |
| 4 | Analyse bivariée : corrélations, boxplots par marché/ville | 3 pts |
| 5 | Analyse multivariée : pairplot, heatmap, segmentation | 3 pts |
| 6 | 3 features engineerées avec justification (ratio, agrégation, tranche) | 3 pts |
| 7 | Rapport EDA final avec 5 hypothèses formulées pour la modélisation ML | 2 pts |

### 9.3 Critères d'excellence

- Code propre, fonctions réutilisables, pas de répétitions
- Cellules Markdown claires avec interprétation de chaque graphique
- Connexion explicite entre les insights EDA et les préconisations ML
- Utilisation de tests statistiques pour valider les observations visuelles
- Graphiques soignés (titres, axes nommés, légendes)

---

## 10. Synthèse — Du statisticien au Data Scientist

### 10.1 Tableau récapitulatif : statistiques → ML

| Ce que vous savez maintenant | Où ça sert en ML |
|------------------------------|-----------------|
| **Distribution normale** | Justification StandardScaler, régression linéaire, LDA |
| **Poisson / Binomiale** | Régression logistique, comptage d'événements rares |
| **Moyenne vs Médiane** | MSE vs MAE, choix de la métrique de régression |
| **Écart-type / Variance** | StandardScaler, PCA (maximiser variance expliquée) |
| **Percentiles / IQR** | Détection d'outliers avant entraînement, clipping |
| **Skewness** | Décision de transformer (log, sqrt) les features |
| **Corrélation de Pearson** | Feature selection, détection multicollinéarité |
| **Corrélation de Spearman** | Features ordinales, relations non-linéaires |
| **Test t de Student** | Valider si un modèle A est meilleur que B |
| **Test du Chi-carré** | Sélection de features catégorielles |
| **Shapiro-Wilk** | Vérifier les hypothèses avant régression linéaire |
| **EDA complète** | Comprendre les données avant tout modèle |

### 10.2 Les 7 réflexes statistiques du Data Scientist

```
1. TOUJOURS visualiser avant de calculer
   → Un graphique révèle ce que les chiffres cachent

2. TOUJOURS reporter moyenne ET médiane
   → La différence révèle l'asymétrie et les outliers

3. TOUJOURS vérifier la distribution avant de normaliser
   → StandardScaler ≠ MinMaxScaler ≠ Log transform

4. TOUJOURS tester la significativité des différences
   → Une différence visuellement visible peut ne pas être significative

5. TOUJOURS détecter la multicollinéarité avant la régression
   → r > 0.85 entre deux features = problème certain

6. TOUJOURS documenter les insights de l'EDA
   → L'EDA non documentée sera refaite par le prochain analyste

7. TOUJOURS relier l'EDA aux décisions de preprocessing
   → Chaque observation doit se traduire en action concrète
```



---

## Références et ressources complémentaires

**Livres fondamentaux :**
- Agresti, A. & Franklin, C. — *Statistics: The Art and Science of Learning from Data* (2018)
- Wes McKinney — *Python for Data Analysis* (2022) — Chapitres 13-14
- Jake VanderPlas — *Python Data Science Handbook* (gratuit en ligne) — Chapitre 4

**Cours en ligne :**
- Khan Academy Statistics (gratuit, excellent pour les fondamentaux)
- StatQuest with Josh Starmer (YouTube) — vulgarisation exceptionnelle
- Kaggle Learn — Data Visualization & Intro to Machine Learning

**Documentation officielle :**
- SciPy Stats : docs.scipy.org/doc/scipy/reference/stats.html
- Seaborn Gallery : seaborn.pydata.org/examples/index.html
- Pandas User Guide : pandas.pydata.org/docs/user_guide/index.html

**Pour aller plus loin (Semaine 5+) :**
- Bishop — *Pattern Recognition and Machine Learning* (Chapitres 1-2)
- Hastie, Tibshirani — *The Elements of Statistical Learning* (gratuit en ligne)

---

*Semaine 4 · Analyse de données & IA · NDJANA MENGUE JERRY DAVIS*

