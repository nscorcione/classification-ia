# Algorithmes de classification : KNN, Naive Bayes, LDA et régression logistique

Projet du cours d'introduction à l'IA, fait en binôme à l'IPSA (avril 2026).

**Équipe :** Noa Scorcione, Adam Zerhouni.

## En deux mots

Nous avons codé nous-mêmes en Python quatre algorithmes de classification, en
partant des équations, puis nous les avons comparés sur trois jeux de données :
des SMS à trier entre spam et message normal, des patientes à risque de diabète,
et des tumeurs du sein bénignes ou malignes.

## Comment ça marche

**Préparer les données.** Pour les SMS, chaque message est transformé en vecteur
qui compte combien de fois il contient chacun des 8 713 mots du vocabulaire.
Pour les données médicales, les mesures sont normalisées (moyenne 0, écart-type 1)
pour pouvoir être comparées. Dans tous les cas, 80 % des données servent à
l'apprentissage et 20 % au test.

**Les quatre algorithmes :**

- **KNN (plus proches voisins)** : on cherche les k exemples d'entraînement les
  plus proches du nouvel exemple, avec la distance de Minkowski, et on prend la
  catégorie majoritaire. Il n'y a pas d'apprentissage, mais chaque prédiction
  demande de comparer l'exemple à toute la base.
- **Naive Bayes** : on modélise chaque variable (chaque mot, chaque mesure) par une
  loi normale dans chaque catégorie, en supposant les variables indépendantes. On
  choisit la catégorie la plus probable.
- **LDA** : même principe, mais avec une matrice de covariance qui tient compte
  des liens entre les variables (une seule matrice commune aux deux catégories).
- **Régression logistique** : on calcule une probabilité avec la fonction
  sigmoïde, et on apprend les poids par descente de gradient à pas fixe.

## Version technique

Les paramètres de Naive Bayes et de la LDA sont estimés par maximum a posteriori :
moyennes `μk`, variances `σ²` (ou covariance commune `Σ`) et probabilités a
priori `πk = Nk / N`. Le rapport détaille le calcul de chaque estimateur et
vérifie la concavité de la log-vraisemblance.

- Naive Bayes : `argmax_k  −½ Σp [ log σ²k,p + (xp − μk,p)² / σ²k,p ] + log πk`.
  Un biais de 1e-15 est ajouté aux variances pour éviter les divisions par zéro.
- LDA : `argmax_k  −½ (x − μk)ᵀ Σ⁻¹ (x − μk) + log πk`. Un terme 1e-3 est ajouté
  sur la diagonale de `Σ` pour qu'elle soit inversible.
- Régression logistique : `P(y = 1 | x) = σ(θ0 + θᵀx)`, et à chaque itération
  `θ ← θ − α ∇J(θ)`, avec `∇J = Xᵀ (σ(Xθ) − y)`. On utilise α = 0,01 et
  1 000 itérations.

## Résultats

**Partie I : détection de spams** (`IA_part_I.py`, 5 572 SMS)

| | KNN (k = 1, p = 3) | Naive Bayes | LDA |
|---|---|---|---|
| Précision | 95,8 % | 90,7 % | 98,5 % |
| Temps | 859 s | 0,8 s | 141 s |

Le script refait ensuite la comparaison sur la base **Pima Indians Diabetes**
(768 patientes, 8 mesures) : Naive Bayes 76,6 %, LDA 76,0 % et KNN entre 62 et
70 % selon k et p.

**Partie II : cancer du sein** (`IA_part_II.py`, 569 tumeurs, 30 mesures)

La régression logistique atteint **97,4 %**, contre 95,6 % pour la LDA.

## Ce que j'en retiens

- Il n'y a pas de meilleur algorithme dans l'absolu : la LDA gagne sur les SMS,
  mais perd face à Naive Bayes sur Pima, où il y a trop peu de données pour bien
  estimer une matrice de covariance.
- Le compromis précision / temps compte : le KNN est précis mais très lent, Naive
  Bayes est un peu moins précis mais quasi instantané.
- Un petit détail d'implémentation peut tout changer : le biais ajouté aux
  variances de Naive Bayes fait passer la précision de 86 % (sans biais, le modèle
  répond toujours « normal ») à 90,7 % (1e-15), voire 98,7 % avec 1e-3.

## Lancer le code

```
pip install -r requirements.txt
python IA_part_I.py
python IA_part_II.py
```

Les scripts sont découpés en cellules (`#%%`). Le KNN sur les SMS est long
(plusieurs minutes), on peut lancer les cellules séparément.

## Fichiers

- `IA_part_I.py` : KNN, Naive Bayes et LDA sur les SMS puis sur Pima.
- `IA_part_II.py` : régression logistique et comparaison avec la LDA.
- `data/SMSSpamCollection_processed.csv` : SMS Spam Collection (UCI), étiquettes
  converties en 0 / 1.
- `data/diabetes.csv` : Pima Indians Diabetes (Kaggle).
- `rapport.pdf` : le rapport complet, avec les démonstrations des estimateurs.

La détection de spams est aussi disponible en version interactive sur mon site :
https://nscorcione.github.io
