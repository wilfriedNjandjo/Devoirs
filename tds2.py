import pandas as pd 
import numpy as np 
data = { 
'produit':   ['Riz (1kg)', 'Huile (1L)', 'Tomate (kg)', 'Poulet (kg)','Plantain (kg)', 'Pain (baguette)', 'Sucre (1kg)'], 
'marche':    ['Mokolo', 'Sandaga', 'Mokolo', 'Marché Central','Sandaga', 'Marché Central', 'Mokolo'], 
'prix_fcfa': [500, 1200, 250, 2500, 300, 200, 600], 
'stock_kg':  [500, 200, 150, 80, 350, None, 420], 
'bio':       [False, False, True, False, True, False, None], 
} 
df = pd.DataFrame(data) 

#Affichage  dimeension
print(df.ndim)

# Nombre ligne et de colonnes
 print(df.shape)

# infos()

 print(df.info())

# stock_kg et bio ont des valeurs vide 

# stat descriptive

 print(df.describe())

# moyen
i=df['prix_fcfa'].mean()

# median
m=df['prix_fcfa'].median()

print(df[['marche','produit']].value_counts())

# exercice1.2

# select la col
 print(df[['produit','prix_fcfa']].iloc[0:6])


#affichons tous les produits dont le prix son supperieur a 500fcfa
f=df[df['prix_fcfa']>500]
print(f)

# c) produit bio de chez mokolo
g = df[(df['marche']=="Mokolo") &(df['bio']==True) ]
print(g)

# utilisons query
o=df.query('stock_kg < 300 and prix_fcfa <600') 
# print("l element est :",o)

# exercice 3
ventes_sales = pd.DataFrame({ 
'date': ['2024-01-15', '2024-01-15', '2024-01-16', '2024-01-16', '2024-01-17', '2024-01-15', None, '2024-01-18'],       
'vendeur': ['Alice', 'BOB', 'alice', 'Bob', 'ALICE', 'Bob','Charlie', 'Charlie'], 
'produit':['Riz', 'Huile', 'Riz', 'Tomate', 'Riz', 'Huile','Sucre', 'Sucre'], 
'quantite':[10, 5, 8, 20, -3, 5, 15, 1500],   
'prix_unit':[500, 1200, 500, 250, 500, 1200, None, 600], 
'total':[5000, 6000, 4000, 5000, -1500, 6000, None, 900000], 
}) 

#donnons le nombre de valeur manquante NAN par colonne
print(ventes_sales.isnull().sum())

# donnpons le nombre de ligne qui sont des doublons
print(ventes_sales.duplicated())


#donnons les problemes qu on observent:
# Il y a des quantités qui sont negatives
# Il y a des valeurs qui manquent
# Il y a des totaux qui sont negatives

# Q2.2

print(ventes_sales['vendeur'].str.title())

# supprimons les lignes ayant des valeur manquante
ventes_sales.dropna(subset=['date'],inplace=True)

#supprimons les doublons exacts
ventes_sales.drop_duplicates(inplace = True)

#Imputer le prix_unit manquant par la médiane du prix_unit de ce produit (Sucre) 
d=ventes_sales['prix_unit'].median()
ventes_sales.fillna({'prix_unit':d},inplace=True)

# Corriger les quantités aberrantes : remplacer les valeurs négatives par 0 et les valeurs 
for x in ventes_sales.index:
    if ventes_sales.loc[x ,'quantite']<0 :
        df.loc[x, "quantite"] =0

for x in ventes_sales.index:
   if ventes_sales.loc[x ,'prix_unit']<0 :
        # df.loc[x, "prix_unit"] = d

#  Recalculer la colonne total = quantite × prix_unit (après corrections) 

ventes_sales['total']=ventes_sales['prix_unit']*ventes_sales['quantite']

# exercice 3
ventes = pd.DataFrame({ 
'vendeur': ['Alice','Bob','Alice','Bob','Alice','Charlie','Charlie'], 
'produit': ['Riz','Huile','Riz','Tomate','Riz','Sucre','Sucre'], 
'quantite':[10, 5, 8, 20, 10, 15, 12], 
'prix_unit':[500, 1200, 500, 250, 500, 600, 600], 
'total':   [5000, 6000, 4000, 5000, 5000, 9000, 7200], 
}) 

# Calculez le chiffre d'affaires total (sum de total) et la quantité totale vendue par vendeur. 
ventes['chiffre_affaire']=ventes.groupby('prix_unit')['total'].sum()
 print(ventes.groupby('prix_unit')['total'].sum())

#  Créez un pivot_table montrant le total des ventes par vendeur (lignes) et produit (colonnes). Remplissez les NaN par 0. 

pivot = ventes.pivot_table( 
    values='total',       
    index='vendeur',       
    columns='produit',    
    aggfunc='sum',         
    fill_value=0          
) 
print(pivot) 

#  Ajoutez une colonne 'ca_vendeur' au DataFrame ventes qui contient le CA total de chaque vendeur (utiliser transform). 
ventes['ca_vendeur']=ventes.groupby('vendeur')['total'].sum()
print(ventes.groupby('vendeur')['total'].sum())

# Q3.2 — Fusion de DataFrames 
vendeurs_info = pd.DataFrame({ 
'vendeur': ['Alice', 'Bob', 'Charlie', 'Diana'], 
'region':  ['Littoral', 'Centre', 'Centre', 'Ouest'], 
'anciennete_an': [3, 7, 1, 5], 
}) 
objectifs = pd.DataFrame({ 
'vendeur':['Alice', 'Bob', 'Charlie'], }) 

#  un LEFT JOIN entre ventes et vendeurs_info sur la colonne 'vendeur'. Pourquoi choisir LEFT JOIN ici ? 

left = pd.merge(vendeurs_info, ventes, how='left') 
print(left.shape)
