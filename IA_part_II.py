#---------------------------------PROJECT: PART II------------------------#

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer
import time

#Chargement du dataset
data = load_breast_cancer()
#Données
X = data.data
#Labels
y = data.target

#Normalisation des données
#Initialisation du scaler
scaler = StandardScaler()
X_trans = scaler.fit_transform(X)

#Séparation des données
X_train, X_test, y_train, y_test = train_test_split(X_trans, y, test_size=0.2, train_size=0.8, random_state = 42)


#LOGISTIC REGRESSION
class LogisticRegressionCustom:
    def __init__(self, learning_rate, num_iterations):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
    
    #Fonction sigmoïde
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        #Récupération des dimensions de la matrice d'entrée
        #m lignes, n colonnes
        self.m, self.n = X.shape
        #Initialisation du vecteur theta (theta = Xw + b)
        #Vecteur colonne des poids
        self.weights = np.zeros(self.n)
        #Biais (Scalaire)
        self.bias = 0 
        #Affectation des données d'entraînement
        self.X = X
        self.y = y
        
        #Entraînement des poids sur le nombre d'itérations
        for i in range(self.num_iterations):
            self.update_weights()


    def update_weights(self):
        #Calcul du vecteur theta 
        theta = self.X @ self.weights + self.bias
        #Calcul de la probabilité P(yi=1|xi, theta)
        y_pred = self.sigmoid(theta)
        
        #Calcul de la différence (P - y)
        err = y_pred - self.y
        
        #Calcul du gradient de J pour les poids 
        grad_w = self.X.T @ err
        
        #Calcul du gradient de J pour le biais theta_0
        grad_b = np.sum(err)
        
        #Modification des poids et des biais 
        #theta = theta - alpha * grad(J)
        self.weights -= self.learning_rate * grad_w
        self.bias -= self.learning_rate * grad_b

    def predict(self, X):
        #Calcul du vecteur contenant les probabilités P(yi=1|xi)
        #En utilisant les poids et biais calculés
        Py = self.sigmoid(X @ self.weights + self.bias)
        
        #Récupération du nombre de lignes de X_test
        m = X.shape[0]
        
        #Initialisation du vecteur de sortie contenant les classes
        #avec le même nombre de lignes que X_test
        result = np.zeros(m)
        
        #Affectation de la classe en fonction de la probabilité 
        #pour chaque échantillon de X
        for i in range(m):
            #Classe 1 si probabilité > à 0.5
            if Py[i] > 0.5:
                result[i] = 1
            #Classe 0 sinon
            else:
                result[i] = 0
                
        #Renvoie le vecteur contenant les classes prédites de X (tableau numpy)
        return np.array(result)


#%%Test RL
#Initialisation du chronomètre
debut = time.time()

#Initialisation des paramètres
alpha = 0.01
num_iter = 1000

#Création d'une instance de la classe
RL = LogisticRegressionCustom(alpha, num_iter)
#Entrainement des paramètres
RL.fit(X_train, y_train)
#Prédiction des classes de éléments de X_test
result = RL.predict(X_test)
#Calcul du score de précision
score = accuracy_score(y_test, result)

#Fin du chronomètre
fin = time.time()

#Affichage des résultats
print(f"Résultats algorithme RL (alpha={alpha}, nb d'iter={num_iter}) :")
print(f"Temps d'exécution : {fin - debut:.4f} secondes")
print(f"Score de précision : {score*100:.2f}%")


#%%Comparaison avec LDA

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
    
debut = time.time()

lda = LDA()
lda.fit(X_train, y_train)
result = lda.predict(X_test)
score = accuracy_score(y_test, result)

fin = time.time()

print("Résultats algorithme LDA :")
print(f"Temps d'exécution : {fin - debut:.4f} secondes")
print(f"Score de précision : {score*100:.2f}%")

