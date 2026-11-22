#---------------------------------PROJECT: PART I---------------------#

import os
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dossier des données, à côté du script
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


df = pd.read_csv(os.path.join(DATA, "SMSSpamCollection_processed.csv"))
#Mail
X = df['message']
#Label
y = df['label']

#Création du tableau de contingence avec les mots des mails
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)
#Conversion en tableau Numpy
X = X.toarray()
y = y.values

#Séparation des données (entrînement et test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, train_size=0.8, random_state = 42)


# KNN
class KNN:
    def __init__(self, k=3):
        self.k = k
    
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
    
    #X_test à mettre en entrée
    def predict(self, X, p):
        y_pred = [self._predict(x, p) for x in X]
        return np.array(y_pred)
    
    #x à classifier en entrée
    def _predict(self, x, p):        
        #Calcule de la distance de Minkowski avec chaque élément de X_train
        d = np.linalg.norm(self.X_train - x, ord=p, axis=1)
        
        #On trie les distances par ordres croissants et on récupère les indices des distances
        indice_trie = np.argsort(d)
        
        #Création d'un dictionnaire pour compter les classes les plus proches
        dico = {}
        #Récupération des classes présentes
        classe = np.unique(self.y_train)
        #Initialisation du dictionaire pour les classes
        for i in classe:
            dico[i] = 0
        
        #On modifie le dictionnaire en ajoutant 1 à la classe des k plus proches éléments
        for i in indice_trie[:self.k]:
            y = self.y_train[i]
            dico[y] += 1
        
        #On récupère la valeur maximum du dictionnaire
        m = max(dico.values())
        
        #On renvoie la clé (donc la classe) correspondant à la valeur max trouvée
        for key, value in dico.items():
            if value == m:
                return key


#NAIVEBAYES
class NaiveBayes:
    def fit(self, X, y):
        #Récupération des dimensions des données
        n_samples, n_features = X.shape
        #Recuperation des classes uniques
        self._classes = np.unique(y)
        n_classes = len(self._classes)
        
        #Initialisation des paramètres
        #Prior (pi)
        self._priors = np.zeros(n_classes)
        #Moyenne (mu)
        self._means = np.zeros((n_classes, n_features))
        #Variance (sigma^2)
        self._variances = np.zeros((n_classes, n_features))
        
        #On met à jour les paramètres en fonction des classes
        for idx, c in enumerate(self._classes):
            #On récupère seulement les lignes où la classe vaut c
            masque = y==c
            X_c = X[masque]
            #On calcule la moyenne des colonnes (donc axis=0)
            self._means[idx, :] = np.mean(X_c, axis=0)
            #On calcule la variance de chaque colonne (axis=0)
            #On ajoute 1e-15 pour éviter de diviser par 0 et de faire log(0) dans le predict
            #(sans ce biais, les mots absents d'une classe donnent des NaN)
            self._variances[idx, :] = np.var(X_c, axis=0) + 1e-15
            #On récupère le nombre d'échantillons appartenant à la classe c
            N_k = X_c.shape[0]
            #On calcule le prior (N_k/N)
            self._priors[idx] = N_k / float(n_samples)
           
    
    def predict(self, X):
        #On applique la méthode _predict à tous les éléments de X
        y_pred = [self._predict(x) for x in X]
        #Conversion en tableau Numpy
        return np.array(y_pred)
    
    def _predict(self, x):
        #On initialise une liste pour stocker les probabilités P(yi|xi)
        posteriors = []
        
        #Pour chaque classe on calcule la probabilité à posteriori
        for idx, c in enumerate(self._classes):
            term1 = ((x - self._means[idx, :])**2) / self._variances[idx, :]
            term2 = np.log(self._variances[idx, :])
            #Calcul de la probabilité à posteriori
            p = -0.5 * np.sum(term1 + term2) + np.log(self._priors[idx])
            #Ajout de la probabilité à la liste
            posteriors.append(p)
        
        #On retourne la classe dont la probabilité est la plus haute
        return self._classes[np.argmax(posteriors)]
    

#LDA
class LDA:
    def __init__(self, param = 1e-3):
        self.param = param
        
    def fit(self, X, y):
        #Récupération des classes présentes
        self.classes = np.unique(y)
        #Récupération des dimensions des données
        n_samples, n_features = X.shape
        
        #Initialisation des paramètres
        #Moyenne (mu)
        self.means = np.zeros((len(self.classes), n_features))
        #Prior (pi)
        self.priors = np.zeros(len(self.classes))
        #Matrice de covariance
        self.cov = np.zeros((n_features, n_features))
        
        #On met à jour les paramètres en fonction des classes
        for idx, c in enumerate(self.classes):
            #On récupère seulement les lignes où la classe vaut c
            masque = y==c
            X_c = X[masque]
            #On calcule la moyenne des colonnes (donc axis=0)
            moy = np.mean(X_c, axis=0)
            self.means[idx, :] = moy
            #On récupère le nombre d'échantillons appartenant à la classe c
            N_k = X_c.shape[0]
            #On calcule la proba à priori
            self.priors[idx] = N_k / float(n_samples)
            #On centre les données
            X_centree = X_c - moy
            #On calcule la matrice de covariance pour la classe c
            cov = X_centree.T @ X_centree
            self.cov += cov       
            
        #On divise par N et non par N_k car on suppose une seule matrice de cov
        self.cov /= n_samples
        #On augmente la valeur sur la diagonale pour assurer l'inversibilité
        self.cov += np.eye(n_features) * self.param
        #Calcul de l'inverse de la matrice de covariance
        self.cov_inv = np.linalg.inv(self.cov)
        

    def predict(self, X):
        #On applique la méthode _predict à tous les éléments de X
        y_pred = [self._predict(x) for x in X]
        #Conversion en tableau Numpy
        return np.array(y_pred)
    
    def _predict(self, x):
        #On initialise une liste pour stocker les probabilités P(yi|xi)
        posteriors = []
        
        #Calcul de la probabilité pour chaque classe
        for idx, c in enumerate(self.classes):
            #Calcul de la probabilité
            p = -0.5 * (x - self.means[idx, :]).T @ self.cov_inv @ (x - self.means[idx, :]) + np.log(self.priors[idx])
            #Ajout dans la liste
            posteriors.append(p)
          
        #On renvoie la classe dont la probabilité est la plus haute
        return self.classes[np.argmax(posteriors)]

#%% Test KNN
#Initialisation du chronomètre
debut = time.time()

#Initialisation des paramètres
p=3
k=1 

#Création d'une instance de la classe
knn = KNN(k)
#Entraînement des paramètres
knn.fit(X_train, y_train)
#Prédiction de la classe de X_test
result = knn.predict(X_test, p)
#Calcul du score de précision
score = accuracy_score(y_test, result)

#Fin du chronomètre
fin = time.time()

#Affichage des résultats
print(f"Résultat algorithme KNN (k={k}, p={p}) :")
print(f"Temps d'exécution : {fin - debut:.4f} secondes")
print(f"Score de précision : {score*100:.2f}%")

#%% Test Naive Bayes
debut = time.time()

naive = NaiveBayes()
naive.fit(X_train, y_train)
result = naive.predict(X_test)
score = accuracy_score(y_test, result)

fin = time.time()

print("Résultats algorithme Naive Bayes :")
print(f"Temps d'exécution : {fin - debut:.4f} secondes")
print(f"Score de précision : {score*100:.2f}%")

#%% Test LDA
debut = time.time()

lda = LDA()
lda.fit(X_train, y_train)
result = lda.predict(X_test)
score = accuracy_score(y_test, result)

fin = time.time()

print("Résultats algorithme LDA :")
print(f"Temps d'exécution : {fin - debut:.4f} secondes")
print(f"Score de précision : {score*100:.2f}%")



#%% Test sur seconde base de données 
from sklearn.preprocessing import StandardScaler

#Chargement des données
data = np.genfromtxt(os.path.join(DATA, 'diabetes.csv'), delimiter=',', skip_header=1)
#Extraction des données et des labels
X = data[:, :-1]
y = data[:, -1]

#Normalisation des données
scaler = StandardScaler()
X_trans = scaler.fit_transform(X)

#Séparation des données
X_train, X_test, y_train, y_test = train_test_split(X_trans, y, test_size=0.2, train_size=0.8, random_state = 42)

#%% Test KNN
for k in [1, 3, 5]:
    for p in [1, 2, 3]:
        debut = time.time()
        knn = KNN(k)
        knn.fit(X_train, y_train)
        result = knn.predict(X_test, p)
        score = accuracy_score(y_test, result)
        fin = time.time()

        print(f"Résultats algorithme KNN (k={k}, p={p}) :")
        print(f"Temps d'exécution : {fin - debut:.4f} secondes")
        print(f"Score de précision : {score*100:.2f}%")

#%% Test Naive Bayes
debut = time.time()

naive = NaiveBayes()
naive.fit(X_train, y_train)
result = naive.predict(X_test)
score = accuracy_score(y_test, result)

fin = time.time()

print("Résultats algorithme Naive Bayes :")
print(f"Temps d'exécution : {fin - debut:.4f} secondes")
print(f"Score de précision : {score*100:.2f}%")

#%% Test LDA
debut = time.time()

lda = LDA()
lda.fit(X_train, y_train)
result = lda.predict(X_test)
score = accuracy_score(y_test, result)

fin = time.time()

print("Résultats algorithme LDA :")
print(f"Temps d'exécution : {fin - debut:.4f} secondes")
print(f"Score de précision : {score*100:.2f}%")



