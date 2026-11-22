# Algorithmes de classification : KNN, Naive Bayes, LDA et régression logistique

Projet du cours d'introduction à l'IA, fait en binôme à l'IPSA.

**Équipe :** Noa Scorcione, Adam Zerhouni.

Nous avons codé nous-mêmes quatre algorithmes de classification en Python, à
partir des équations, puis nous les avons comparés sur trois jeux de données.

## Partie I : détection de spams (`IA_part_I.py`)

5 572 SMS à classer en spam ou non. Chaque message est transformé en vecteur qui
compte le nombre d'apparitions de chaque mot (`CountVectorizer`), puis on applique :

- **KNN** : on cherche les k messages les plus proches avec la distance de Minkowski ;
- **Naive Bayes** gaussien : chaque mot est traité indépendamment des autres ;
- **LDA** : même idée, mais en tenant compte des liens entre les mots (une seule
  matrice de covariance pour les deux classes).

| | KNN (k = 1, p = 3) | Naive Bayes | LDA |
|---|---|---|---|
| Précision | 95,8 % | 90,7 % | 98,5 % |
| Temps | 859 s | 0,8 s | 141 s |

La deuxième partie du script refait la comparaison sur la base **Pima Indians
Diabetes** (768 patientes, 8 mesures) : Naive Bayes 76,6 %, LDA 76,0 % et KNN
entre 62 et 70 % selon k et p. Avec si peu de données, la LDA perd son avantage.

## Partie II : cancer du sein (`IA_part_II.py`)

569 tumeurs décrites par 30 mesures (base fournie par scikit-learn). On entraîne
une **régression logistique** par descente de gradient à pas fixe
(α = 0,01, 1 000 itérations) : **97,4 %** de précision, contre 95,6 % pour la LDA.

## Lancer le projet

```
pip install -r requirements.txt
python IA_part_I.py
python IA_part_II.py
```

Les scripts sont découpés en cellules (`#%%`). Attention, le KNN sur les SMS est
long (plusieurs minutes), on peut lancer les cellules séparément.

## Fichiers

- `IA_part_I.py` : KNN, Naive Bayes et LDA sur les SMS puis sur Pima.
- `IA_part_II.py` : régression logistique et comparaison avec la LDA.
- `data/SMSSpamCollection_processed.csv` : SMS Spam Collection (UCI), étiquettes
  converties en 0 / 1.
- `data/diabetes.csv` : Pima Indians Diabetes (Kaggle).
- `rapport.pdf` : le rapport complet, avec les démonstrations des estimateurs.

La détection de spams est aussi disponible en version interactive sur mon site.
