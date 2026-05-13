
---

# Semaine 3 : Visualisation de Données & Data Storytelling
## Phase 1 · Data Engineering & Analytics | Niveau Débutant

---

### Objectifs Pédagogiques de la Semaine

À la fin de cette semaine, vous serez capable de :
1. ✅ Créer vos premiers graphiques avec Matplotlib (lignes, barres, nuages de points)
2. ✅ Comprendre ce qu'est une "figure" et un "axe"
3. ✅ Utiliser Seaborn pour faire de beaux graphiques statistiques sans effort
4. ✅ Choisir le bon type de graphique selon les données
5. ✅ Raconter une histoire simple avec vos données

---

## Partie I : Cours Magistral — Apprendre à visualiser, pas à pas

###  Introduction : Pourquoi visualiser des données ?

Imaginons que vous ayez ce tableau de chiffres :
| Jour | Visiteurs | Ventes |
|------|-----------|--------|
| Lun  | 1200      | 45     |
| Mar  | 980       | 38     |
| Mer  | 1500      | 62     |
| Jeu  | 1100      | 41     |
| Ven  | 1800      | 78     |

**Question :** En regardant ce tableau, voyez-vous immédiatement la tendance ?

---

### Chapitre 1 : Matplotlib — Vos premiers pas 

Matplotlib est la **bibliothèque de base** pour faire des graphiques en Python. Pensez-y comme une boîte à outils pour dessiner.

#### 1.1 Le minimum pour démarrer

```python
# Étape 1 : Importer la bibliothèque
import matplotlib.pyplot as plt

# Étape 2 : Préparer les données
x = [1, 2, 3, 4, 5]          # Les valeurs sur l'axe horizontal
y = [2, 4, 6, 8, 10]         # Les valeurs sur l'axe vertical

# Étape 3 : Créer le graphique
plt.plot(x, y)

# Étape 4 : L'afficher
plt.show()
```

**Ce que vous devez comprendre :**
- `plt.plot()` = "Dessine une ligne qui relie les points (x, y)"
- `plt.show()` = "Montre le dessin à l'écran"

---

#### 1.2 Personnaliser son graphique : les bases

Un graphique brut n'est pas très parlant. Ajoutons des informations :

```python
import matplotlib.pyplot as plt

mois = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai']
temperature = [12, 14, 18, 22, 26]

# Création du graphique avec des options
plt.plot(mois, temperature, 
         color='red',           # Couleur de la ligne
         marker='o',            # Ajoute des ronds sur chaque point
         linestyle='--',        # Ligne en pointillés
         linewidth=2)           # Épaisseur du trait

# Ajout des labels (TRÈS IMPORTANT)
plt.title('Évolution des températures - Printemps 2026')
plt.xlabel('Mois')
plt.ylabel('Température (°C)')

# Afficher une grille pour mieux lire
plt.grid(True, alpha=0.3)

plt.show()
```

**Vocabulaire à retenir :**
| Terme | Signification |
|-------|---------------|
| `title` | Le titre du graphique |
| `xlabel` | Légende de l'axe horizontal |
| `ylabel` | Légende de l'axe vertical |
| `grid` | Quadrillage en arrière-plan |

---

#### 1.3 Les différents types de graphiques de base

Tous se créent de la même façon, seule la fonction change :

```python
import matplotlib.pyplot as plt

# Données d'exemple
categories = ['Pommes', 'Bananes', 'Oranges', 'Fraises']
quantites = [23, 17, 35, 29]
x = [1, 2, 3, 4, 5]
y = [2, 4, 1, 8, 7]

# 1. GRAPHIQUE EN BARRES (comparer des catégories)
plt.figure(figsize=(10, 4))  # Taille de l'image (largeur, hauteur)

plt.subplot(1, 3, 1)         # Crée 1 ligne, 3 colonnes, position 1
plt.bar(categories, quantites, color='skyblue')
plt.title('Graphique en barres')

# 2. NUAGE DE POINTS (voir la relation entre 2 variables)
plt.subplot(1, 3, 2)         # Position 2
plt.scatter(x, y, color='green', s=100)  # s = taille des points
plt.title('Nuage de points')

# 3. CAMEMBERT (montrer des proportions)
plt.subplot(1, 3, 3)         # Position 3
plt.pie(quantites, labels=categories, autopct='%1.1f%%')
plt.title('Camembert')

plt.tight_layout()  # Évite que les titres se chevauchent
plt.show()
```

---

#### 1.4 Le concept FONDAMENTAL : Figure et Axes (approche orientée objet)

Jusqu'ici, nous avons utilisé `plt.plot()` directement. C'est pratique pour débuter, mais **dès que vous voulez faire des graphiques complexes, cette méthode devient limitée.**

**Voici la "bonne" façon de travailler avec Matplotlib :**

```python
import matplotlib.pyplot as plt
import numpy as np

# === LA MÉTHODE PROFESSIONNELLE ===
# Au lieu d'utiliser plt.plot() directement, on crée d'abord une "toile" (fig)
# et un "cadre de dessin" (ax)

fig, ax = plt.subplots(figsize=(8, 5))

# Maintenant, on dessine SUR l'axe "ax"
x = np.linspace(0, 10, 100)
ax.plot(x, np.sin(x), label='Sinus', color='purple')
ax.plot(x, np.cos(x), label='Cosinus', color='orange')

# On personnalise VIA l'axe "ax" (notez le ax.set_ au lieu de plt.)
ax.set_title('Fonctions trigonométriques')
ax.set_xlabel('Angle (radians)')
ax.set_ylabel('Valeur')
ax.legend()           # Affiche la légende (label=...)
ax.grid(True, alpha=0.3)

plt.show()
```

**Pourquoi cette méthode est meilleure ?**
Parce qu'elle permet de contrôler **plusieurs graphiques en même temps** :

```python
# Créer 2 graphiques côte à côte
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Premier graphique
ax1.bar(['A', 'B', 'C'], [10, 20, 15])
ax1.set_title('Graphique 1')

# Deuxième graphique
ax2.scatter([1, 2, 3, 4], [1, 4, 2, 3])
ax2.set_title('Graphique 2')

plt.show()
```

> ** À RETENIR :** `fig` = la feuille de papier, `ax` = la zone où l'on dessine. On peut avoir plusieurs `ax` sur une même `fig`.

---

### Chapitre 2 : Seaborn — La bibliothèque qui rend les graphiques beaux (1h)

Seaborn est construit **par-dessus Matplotlib**. Il simplifie énormément la création de graphiques statistiques.

**Avantage principal :** Seaborn travaille directement avec des DataFrames Pandas.

#### 2.1 Premier graphique avec Seaborn

```python
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

# Seaborn fournit des jeux de données d'exemple
df = sns.load_dataset('tips')
print(df.head())  # Regardons à quoi ressemblent les données

# total_bill = addition totale
# tip = pourboire
# sex = sexe du client
# day = jour de la semaine
```

```python
# Création d'un graphique en une ligne
sns.scatterplot(data=df, x='total_bill', y='tip')
plt.title('Relation entre addition et pourboire')
plt.show()
```

**Observation :** Pas besoin de séparer x et y dans deux listes différentes, on dit juste à Seaborn quelles colonnes utiliser.

---

#### 2.2 Ajouter une dimension avec la couleur

```python
# La couleur change selon le jour de la semaine
sns.scatterplot(data=df, 
                x='total_bill', 
                y='tip', 
                hue='day',        # hue = couleur différente selon la valeur
                style='sex',      # style = forme différente (rond/croix)
                size='size')      # size = taille différente

plt.title('Pourboires : analyse multidimensionnelle')
plt.show()
```

**Ce que vous venez de faire :** Un graphique qui montre **5 dimensions** en même temps !
- x = addition
- y = pourboire
- couleur = jour
- forme = sexe
- taille = nombre de personnes à table

---

#### 2.3 Les graphiques statistiques essentiels

**1. Histogramme :** Voir la distribution d'une variable

```python
sns.histplot(data=df, x='total_bill', bins=30, kde=True)
# bins = nombre de barres
# kde = ajoute une courbe de densité lissée
plt.title('Distribution des montants d\'additions')
plt.show()
```

**2. Boxplot :** Comparer des distributions entre catégories

```python
sns.boxplot(data=df, x='day', y='total_bill')
plt.title('Additions selon le jour de la semaine')
plt.show()
```

**Comment lire un boxplot :**
```
    ┬─── Valeur maximale (hors valeurs aberrantes)
    │
    ┼─── 75% des données sont en dessous (Q3)
    │
    ├─── Médiane (50% des données)
    │
    ┼─── 25% des données sont en dessous (Q1)
    │
    ┴─── Valeur minimale
    
    ○─── Valeur aberrante (outlier)
```

**3. Violinplot :** Même chose mais plus précis

```python
sns.violinplot(data=df, x='day', y='total_bill')
plt.title('Distribution complète par jour')
plt.show()
```

Le violon montre la **forme** de la distribution, pas juste les quartiles.

---

#### 2.4 Heatmap : Visualiser une matrice de corrélation

Très utile pour l'analyse de données :

```python
# Calculer les corrélations (uniquement sur les colonnes numériques)
correlation = df[['total_bill', 'tip', 'size']].corr()

# Afficher la heatmap
sns.heatmap(correlation, 
            annot=True,        # Affiche les valeurs dans les cases
            cmap='coolwarm',   # Bleu = corrélation négative, Rouge = positive
            vmin=-1, vmax=1)   # Échelle de -1 à +1

plt.title('Matrice de corrélation')
plt.show()
```

**Interprétation :**
- 1.0 = corrélation parfaite positive (quand l'un monte, l'autre monte)
- 0.0 = aucune corrélation
- -1.0 = corrélation parfaite négative (quand l'un monte, l'autre descend)

---

### Chapitre 3 : Plotly — L'interactivité pour explorer 

Plotly crée des graphiques **sur lesquels on peut cliquer, zoomer et survoler**.

```python
import plotly.express as px

# Mêmes données que précédemment
df = px.data.tips()

fig = px.scatter(df, 
                 x='total_bill', 
                 y='tip', 
                 color='day',
                 hover_data=['sex', 'time'],  # Infos au survol
                 title='Analyse interactive des pourboires')

fig.show()  # S'ouvre dans votre navigateur !
```

**Essayez :** Survolez un point avec la souris. Cliquez sur la légende pour filtrer.

---

### Chapitre 4 : Data Storytelling — L'art de faire passer un message 

Créer un graphique est technique. **Faire passer un message est un art.**

#### 4.1 La règle des 3 secondes

Un manager regarde un graphique en moyenne **3 secondes**. Si le message n'est pas clair immédiatement, vous avez échoué.

#### 4.2 Avant / Après : La transformation narrative

**Version "Brute" (mauvaise) :**
```python
# Graphique sans contexte, trop chargé
ventes = [100, 102, 98, 105, 107, 106]
mois = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Juin']
plt.plot(mois, ventes)
plt.title('Ventes')
plt.show()
```

**Version "Storytelling" (bonne) :**
```python
fig, ax = plt.subplots(figsize=(8, 4))

# Données
mois = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Juin']
ventes = [100, 102, 98, 105, 107, 106]

# Tracé avec mise en évidence
ax.plot(mois, ventes, color='gray', linewidth=1)  # Contexte en gris
ax.plot(mois[3:], ventes[3:], color='green', linewidth=3, marker='o')  # Focus sur Avril-Juin

# Annotation explicite
ax.annotate('Nouvelle stratégie\nmarketing', 
            xy=(3, 105),           # Flèche pointe ici (Avril)
            xytext=(2, 110),       # Texte placé ici
            arrowprops=dict(facecolor='green', shrink=0.05),
            fontsize=10,
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

ax.set_title(' Impact positif de la nouvelle campagne (Avril-Juin)', 
             fontweight='bold', color='darkgreen')
ax.set_ylabel('Ventes (en milliers €)')
ax.grid(False)  # Supprimer le bruit visuel
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.show()
```

**Différence :** Le deuxième graphique **raconte une histoire**. Il dit "Regardez ici, c'est important".

---

#### 4.3 Les erreurs à ne JAMAIS faire

| ❌ Erreur | ✅ Correction |
|----------|--------------|
| Camembert avec 15 parts | Utiliser un bar chart horizontal |
| Axe Y qui ne commence pas à 0 | Toujours commencer à 0 sauf raison valable |
| Trop de couleurs différentes | Maximum 3-4 couleurs |
| Titre générique ("Graphique ventes") | Titre qui explique ("Hausse de 15% au T2") |
| Légende illisible | La mettre à l'extérieur ou la supprimer si inutile |

---

###  Résumé de ce qu'il faut retenir (Fiche Mémo)

| Bibliothèque | Utilisation principale | Niveau |
|-------------|----------------------|--------| 1   
| **Matplotlib** | Tout personnaliser finement | Intermédiaire |
| **Seaborn** | Analyses statistiques rapides | Débutant |
| **Plotly** | Exploration interactive | Débutant |

**Checklist avant de montrer un graphique :**
- [ ] Le titre explique ce qu'on voit
- [ ] Les axes ont des labels
- [ ] Les unités sont précisées (€, %, kg...)
- [ ] Les couleurs ont un sens
- [ ] Le message principal saute aux yeux

---

## Partie II : Travaux Dirigés — Mise en pratique guidée

###  Fiche TD à compléter

#### Exercice 1 : Lecture de code 

Que fait ce code ? Complétez les commentaires :

```python
import matplotlib.pyplot as plt

# Données
pays = ['Sénégal', 'Mali', 'Guinée']
population = [17, 22, 13]  # en millions

# Question 1 : Que fait cette ligne ?
fig, ax = plt.subplots()
# Réponse : _______________________________________________

# Question 2 : Que va afficher cette ligne ?
ax.bar(pays, population, color=['green', 'yellow', 'red'])
# Réponse : _______________________________________________

# Question 3 : Quel est le rôle de ax.set_ylabel ?
ax.set_ylabel('Population (millions)')
# Réponse : _______________________________________________

ax.set_title('Population de trois pays ouest-africains')
plt.show()
```

---

#### Exercice 2 : Choix du bon graphique 

Associez chaque situation au graphique le plus adapté :

| Situation | Type de graphique |
|-----------|-------------------|
| 1. Évolution du CA sur 12 mois | A. Boxplot |
| 2. Comparer les salaires Hommes/Femmes | B. Line plot (courbe) |
| 3. Voir la répartition des âges des clients | C. Scatter plot |
| 4. Relation entre prix et superficie d'un logement | D. Histogramme |
| 5. Part de marché de 3 concurrents | E. Bar chart groupé |
| 6. Détecter des valeurs aberrantes dans les salaires | F. Camembert |

**Réponses :** 1-__ , 2-__ , 3-__ , 4-__ , 5-__ , 6-__

---

#### Exercice 3 : Corriger un mauvais graphique 

Voici un graphique qui présente plusieurs problèmes :

```python
# CODE À CORRIGER
import matplotlib.pyplot as plt

categories = ['Produit A', 'Produit B', 'Produit C', 'Produit D', 'Produit E', 
              'Produit F', 'Produit G', 'Produit H', 'Produit I', 'Produit J']
ventes = [150, 220, 180, 300, 250, 50, 45, 30, 25, 20]

plt.pie(ventes, labels=categories)
plt.title('Ventes')
plt.show()
```

**Questions :**
1. Quel est le problème principal de ce graphique ?
2. Proposez un meilleur type de graphique.
3. Réécrivez le code pour créer une version améliorée.

**Espace pour votre code corrigé :**
```python
# VOTRE CODE AMÉLIORÉ ICI







```

---

#### Exercice 4 : Créer son premier graphique Seaborn 

**Données :** Le dataset `mpg` de Seaborn (consommation des voitures)

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Charger les données
mpg = sns.load_dataset('mpg')
print(mpg.head())
print("\nColonnes disponibles :", mpg.columns.tolist())
```

**Questions :**
1. Créez un scatter plot avec `weight` en x et `mpg` en y. Que constatez-vous ?

2. Ajoutez `hue='origin'` pour colorer par origine (USA, Europe, Japon). Quelle origine produit les voitures les plus économes ?

3. Créez un boxplot comparant la consommation (`mpg`) selon le nombre de cylindres (`cylinders`).

**Votre code :**
```python
# Question 1


# Question 2


# Question 3

```

---

#### Exercice 5 : Analyse de graphiques trompeurs 

Observez ce graphique (description textuelle) :

> "Un graphique en barres montre les ventes du Produit X : 100 en 2024, 102 en 2025. L'axe Y commence à 95 et va jusqu'à 103. La barre de 2025 est deux fois plus haute que celle de 2024."

**Questions :**
1. Quelle est l'augmentation réelle en pourcentage ?
2. Pourquoi le graphique donne-t-il une impression trompeuse ?
3. Comment corriger ce graphique ?


---

## Partie III : Travaux Pratiques  — Mon premier mini-dashboard

### Objectif

Créer une application interactive simple qui affiche des données sur les pays africains.

### Étape 1 : Installation

Dans votre terminal :
```bash
pip install dash plotly pandas
```

### Étape 2 : Le code de base (Copiez-collez pour commencer)

Créez un fichier `mon_premier_dashboard.py` :

```python
# --- ÉTAPE 1 : IMPORTER LES BIBLIOTHÈQUES ---
import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import pandas as pd

# --- ÉTAPE 2 : CHARGER LES DONNÉES ---
# Gapminder contient des données sur les pays (PIB, espérance de vie, population)
df = px.data.gapminder()

# On garde uniquement les pays d'Afrique
df_afrique = df[df['continent'] == 'Africa']

# On récupère la liste des pays africains
liste_pays = sorted(df_afrique['country'].unique())

# --- ÉTAPE 3 : CRÉER L'APPLICATION ---
app = dash.Dash(__name__)

# --- ÉTAPE 4 : CONSTRUIRE L'INTERFACE (LAYOUT) ---
app.layout = html.Div([
    
    # Titre principal
    html.H1("🌍 Mon premier dashboard africain", 
            style={'textAlign': 'center', 'color': '#2c3e50'}),
    
    # Menu déroulant pour choisir un pays
    html.Label("Choisissez un pays :"),
    dcc.Dropdown(
        id='selection-pays',
        options=[{'label': pays, 'value': pays} for pays in liste_pays],
        value='Senegal'  # Valeur par défaut
    ),
    
    # Graphique 1 : Évolution de l'espérance de vie
    dcc.Graph(id='graphique-esperance-vie'),
    
    # Graphique 2 : Carte de l'Afrique
    dcc.Graph(id='carte-afrique')
])

# --- ÉTAPE 5 : AJOUTER L'INTERACTIVITÉ (CALLBACKS) ---

# Callback pour le graphique en courbe
@app.callback(
    Output('graphique-esperance-vie', 'figure'),
    Input('selection-pays', 'value')
)
def mettre_a_jour_courbe(pays_choisi):
    # Filtrer les données pour le pays choisi
    donnees_pays = df_afrique[df_afrique['country'] == pays_choisi]
    
    # Créer le graphique
    fig = px.line(donnees_pays, 
                  x='year', 
                  y='lifeExp',
                  title=f'Espérance de vie au {pays_choisi}')
    
    return fig

# Callback pour la carte
@app.callback(
    Output('carte-afrique', 'figure'),
    Input('selection-pays', 'value')  # Même input, mais on pourrait en ajouter
)
def mettre_a_jour_carte(pays_choisi):
    # On prend l'année la plus récente
    annee_recente = df_afrique['year'].max()
    donnees_annee = df_afrique[df_afrique['year'] == annee_recente]
    
    # Créer la carte
    fig = px.choropleth(donnees_annee,
                        locations='iso_alpha',
                        color='lifeExp',
                        hover_name='country',
                        title=f'Espérance de vie en Afrique ({annee_recente})',
                        color_continuous_scale='Viridis')
    
    # Zoomer sur l'Afrique
    fig.update_geos(scope='africa')
    
    return fig

# --- ÉTAPE 6 : LANCER L'APPLICATION ---
if __name__ == '__main__':
    app.run_server(debug=True)
```

### Étape 3 : Exécuter et tester 

```bash
python mon_premier_dashboard.py
```

Puis ouvrez votre navigateur à l'adresse : `http://127.0.0.1:8050`

### Étape 4 : Personnalisation 

**Tâche 1 :** Ajoutez un slider pour choisir l'année de la carte.
*Indice : Utilisez `dcc.Slider()` dans le layout et ajoutez un `Input('id-slider', 'value')` dans le callback de la carte.*

**Tâche 2 :** Ajoutez un troisième graphique (scatter plot) montrant la relation PIB / Espérance de vie.

**Tâche 3 :** Changez les couleurs et le style pour que ce soit "votre" dashboard.

### Étape 5 : Rédiger une mini-analyse 

Dans un fichier `analyse.md`, répondez en 5-10 lignes :

> "D'après votre dashboard, quelle tendance majeure observez-vous concernant l'espérance de vie en Afrique entre 1952 et 2007 ? Citez un pays comme exemple."

---

##  Livrables finaux (À rendre sur GitHub)

1. **Fichier `TD_visualisation.ipynb`** contenant les réponses aux exercices du TD
2. **Fichier `dashboard.py`** contenant votre dashboard fonctionnel
3. **Fichier `analyse.md`** contenant votre mini-analyse
4. **Capture d'écran** de votre dashboard (à mettre dans le README)

---

##  Ressources pour aller plus loin

- **Documentation Matplotlib :** [matplotlib.org/stable/tutorials/introductory/pyplot.html](https://matplotlib.org/stable/tutorials/introductory/pyplot.html)
- **Galerie Seaborn :** [seaborn.pydata.org/examples/index.html](https://seaborn.pydata.org/examples/index.html)
- **Couleurs nommées :** Taper `plt.colormaps()` dans Python

---

