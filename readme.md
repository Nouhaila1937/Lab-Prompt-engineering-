# TP - Prompt Engineering avec Ollama Chatbot

## 👨‍🏫 Auteur
Nouhaila Lahsaoui

---
## 📋 Table des matières
- [Introduction](#introduction)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Lancement du chatbot](#lancement-du-chatbot)
- [Exercice 1 - Résolution multi-étapes](#exercice-1---résolution-multi-étapes)
- [Exercice 2 - Génération de code avancé](#exercice-2---génération-de-code-avancé)
- [Exercice 3 - Résumé critique et analyse](#exercice-3---résumé-critique-et-analyse)
- [Exercice 4 - Optimisation et comparaison](#exercice-4---optimisation-et-comparaison)
- [Analyse des résultats](#analyse-des-résultats)
- [Conseils pratiques](#conseils-pratiques)

---

## 🎯 Introduction

Ce TP a pour objectif d'apprendre à **formuler des prompts efficaces** pour obtenir de meilleures réponses d'un modèle de langage. Vous allez tester différentes stratégies de prompting et comparer leurs résultats.

**Objectifs pédagogiques :**
- Comprendre l'impact de la formulation d'un prompt sur la qualité de la réponse
- Maîtriser les techniques : Chain-of-Thought (CoT), Few-shot learning, prompts détaillés
- Apprendre à optimiser progressivement un prompt
- Analyser et comparer différentes approches

---

## 🔧 Prérequis

- Python 3.8+
- Ollama installé sur votre machine
- Modèles Ollama téléchargés : `llama3.2` ou `qwen:0.5b`

---

## 📦 Installation

### 1. Installer Ollama
```bash
# Linux/Mac
curl -fsSL https://ollama.com/install.sh | sh

# Télécharger un modèle
ollama pull llama3.2
```

### 2. Installer les dépendances Python
```bash
pip install streamlit ollama
```

---

## 🚀 Lancement du chatbot

```bash
streamlit run app.py
```

Le chatbot s'ouvre dans votre navigateur à l'adresse : `http://localhost:8501`

### Configuration recommandée pour le TP :
- **Modèle** : llama3.2
- **Température** : 0.7 (équilibré)
- **Top-k** : 40
- **Top-p** : 0.9
- **Max tokens** : 512

---

## 📝 Exercice 1 - Résolution multi-étapes

### Objectif
Faire générer au modèle un raisonnement étape par étape sur un problème complexe.

### Problème à résoudre par exemple:
> "Expliquer comment un réseau de neurones convolutionnel (CNN) peut être utilisé pour détecter des anomalies dans des images médicales."

### Les 3 stratégies à tester

#### 1️⃣ **Prompt Simple**
Posez la question directement sans indication particulière.

```
Comment un CNN détecte-t-il des anomalies dans des images médicales ?
```

#### 2️⃣ **Prompt Chain-of-Thought (CoT)**
Demandez explicitement un raisonnement étape par étape.

```
Explique étape par étape, en détaillant ton raisonnement, comment un réseau de neurones convolutionnel (CNN) peut être utilisé pour détecter des anomalies dans des images médicales.
```

#### 3️⃣ **Prompt Few-shot**
Donnez d'abord un exemple similaire résolu, puis posez votre question.

```
Exemple de raisonnement :
Pour détecter des chiens dans des images :
1. Le CNN extrait des caractéristiques (oreilles pointues, museau, queue)
2. Il apprend des patterns à partir d'images d'entraînement
3. Il compare les nouvelles images avec ces patterns
4. Il classifie l'image comme "chien" ou "pas chien"

Maintenant, en suivant la même structure, explique comment un CNN détecte des anomalies dans des images médicales.
```

### Tableau à remplir
 
| Stratégie | Prompt utilisé | Réponse du modèle | Qualité / Points forts |
|-----------|----------------|-------------------|------------------------|
| Simple | Comment un CNN détecte-t-il des anomalies dans des images médicales ? | Un réseau de neurones convolutifs (CNN) est capable de détecter des anomalies dans des images médicales en utilisant une combinaison de techniques d'apprentissage automatique et de connaissances médicales.<br><br><b>Collecte et prétraitement des données :</b> Les images médicales sont collectées et prétraitées pour supprimer les bruits, les pixels saturés et les autres types de noise. Les images sont également normalisées en termes de contraste et d'échelle.<br><br><b>Sélection des caractéristiques :</b> Un CNN est entraîné sur des caractéristiques spécifiques des anomalies comme les lésions ou malformations.<br><br><b>Entraînement du modèle :</b> Le CNN est entraîné sur des images normales et anormales avec des étiquettes correspondantes.<br><br><b>Dénombrement des anomalies :</b> Le modèle analyse de nouvelles images pour détecter et localiser les anomalies.<br><br><b>Évaluation du résultat :</b> Les résultats sont validés par un spécialiste médical.<br><br><b>Techniques utilisées :</b><br>- Apprentissage supervisé<br>- Apprentissage non supervisé | <b>Points forts :</b><br>- Structure claire avec numérotation (5 étapes)<br>- Couvre le pipeline complet (collecte → évaluation)<br>- Mentionne des techniques concrètes (supervisé / non supervisé) |
| CoT |   | <b>Collecte et prétraitement des données :</b> Nettoyage, normalisation et préparation des images.<br><br><b>Sélection des caractéristiques :</b> Apprentissage de motifs spécifiques aux anomalies.<br><br><b>Entraînement du modèle :</b> Utilisation d’images étiquetées normales et anormales.<br><br><b>Dénombrement des anomalies :</b> Détection et localisation sur de nouvelles images.<br><br><b>Évaluation du résultat :</b> Validation par un spécialiste médical.<br><br><b>Optimisation du modèle :</b> Ajustement des paramètres (learning rate, régularisation).<br><br><b>Validation croisée :</b> Test sur un jeu de données distinct pour évaluer la généralisation. | - Structure plus complète (7 étapes vs 5)<br>- Ajoute des étapes importantes (optimisation, validation croisée)<br>- Plus détaillée techniquement<br>- Mentionne des concepts ML clés (learning rate, régularisation) |
| Few-shot |   | Pour détecter des anomalies dans des images médicales, le CNN suit une approche similaire :<br><br><b>Extraction de caractéristiques :</b><br>- Contours et structures anatomiques (vaisseaux, os, muscles)<br>- Zones de contraste<br>- Textures et modèles de couleur<br><br><b>Apprentissage des modèles :</b> Apprentissage à partir d’images normales.<br><br><b>Comparaison :</b> Les nouvelles images sont comparées aux modèles appris.<br><br><b>Classification :</b> L’image est classée comme anomalie ou non.<br><br><b>Nuances supplémentaires :</b><br>- Utilisation de règles spécifiques (seuils, densité)<br>- Supervision avec labels<br>- Apprentissage supervisé avec régularisation | - Suit la structure de l’exemple<br>- Beaucoup d’exemples concrets (vaisseaux, os, muscles)<br>- Détails techniques spécifiques<br>- Mentionne seuils et critères |


## 💻 Exercice 2 - Génération de code avancé

### Objectif
Générer un script Python avec différents niveaux de précision dans les instructions.

### Problème
Écrire un script Python qui :
- Lit un fichier CSV
- Filtre les lignes où la colonne "score" > 50
- Calcule la moyenne et la variance de la colonne "score"

### Les 3 stratégies à tester

#### 1️⃣ **Prompt Simple**
```
Écris un script Python qui lit un fichier CSV, filtre les lignes où la colonne "score" > 50, puis calcule la moyenne et la variance de la colonne "score".
```
![alt text](image.png)

### Réponse
```bash
import pandas as pd

# Charger le fichier CSV
def charger_fichier_csv(fichier):
    try:
        return pd.read_csv(fichier)
    except Exception as e:
        print(f"Erreur lors du chargement du fichier : {e}")
        return None

# Filtrer les lignes où la colonne "score" > 50
def filtre_lignes_csv(df, colonne):
    try:
        return df[df[colonne] > 50]
    except Exception as e:
        print(f"Erreur lors du filtrage des lignes : {e}")
        return None

# Calculer la moyenne et la variance de la colonne "score"
def calcul_moyen_variance(df, colonne):
    try:
        score = df[colonne].values
        mean = sum(score) / len(score)
        variance = sum((x - mean) ** 2 for x in score) / (len(score) - 1)
        return mean, variance
    except Exception as e:
        print(f"Erreur lors du calcul de la moyenne et de la variance : {e}")
        return None, None

# Main du script
def main():
    fichier = "fichier.csv"  # remplacez par votre fichier CSV
    df = charger_fichier_csv(fichier)

    if df is not None:
        score_colonne = 'score'
        df_filtré = filtre_lignes_csv(df, score_colonne)

        if df_filtré is not None and len(df_filtré) > 0:
            mean_score, variance_score = calcul_moyen_variance(df_filtré, score_colonne)

            if mean_score is not None and variance_score is not None:
                print("Moyenne de la colonne 'score' : ", mean_score)
                print("Variance de la colonne 'score' : ", variance_score)

if __name__ == "__main__":
    main()

    Pour utiliser ce script, remplacez "fichier.csv" par le nom de votre fichier CSV. Le script chargera le fichier, filtrera les lignes où la valeur de la colonne "score" est supérieure à 50, puis calculera et affichera la moyenne et la variance de cette colonne.

Assurez-vous d'avoir installé le package `p
```
#### 2️⃣ **Prompt Détaillé**
```
Écris un script Python avec les exigences suivantes :
- Lire un fichier CSV nommé "data.csv"
- Filtrer les lignes où la colonne "score" est supérieure à 50
- Calculer la moyenne et la variance des scores filtrés
- Utiliser des noms de variables clairs et explicites
- Ajouter des commentaires pour chaque étape
- Gérer les erreurs (fichier introuvable, colonne manquante)
- Utiliser pandas pour la manipulation des données
```

### Réponse
```bash
import pandas as pd

# Fonction pour charger le fichier CSV
def charger_fichier_csv(fichier):
    try:
        # Tenter de charger le fichier CSV
        df = pd.read_csv(fichier)

        # Vérifier si la colonne 'score' existe dans le dataframe
        if 'score' not in df.columns:
            print("Erreur : La colonne 'score' n'existe pas dans le fichier.")
            return None

        # Vérifier s'il y a des lignes dans le fichier
        if len(df) == 0:
            print("Erreur : Le fichier est vide.")
            return None

        return df

    except FileNotFoundError:
        print(f"Erreur : Le fichier {fichier} n'existe pas.")
        return None
    except Exception as e:
        print(f"Erreur inconnue : {e}")
        return None

# Fonction pour filtrer les lignes où la colonne "score" est supérieure à 50
def filtrer_lignes_scores(df):
    try:
        # Filtrer les lignes où la valeur de 'score' est supérieure à 50
        df_filtré = df[df['score'] > 50]

        return df_filtré

    except Exception as e:
        print(f"Erreur inconnue : {e}")
        return None

# Fonction pour calculer la moyenne et la variance des scores filtrés
def calcul_moyen_variance_scores(df):
    try:
        # Calculer la moyenne des scores
        mean_score = df['score'].mean()

        # Calculer la variance des scores
        variance_score = df['score'].var()

        return mean_score, variance_score

    except Exception as e:
        print(f"Erreur inconnue : {e}")
        return None, None

# Fonction principale du script
def main():
    fichier = "data.csv"

    # Charger le fichier CSV
    df = charger_fichier_csv(fichier)

    if df is not None:
        # Filtrer les lignes où la colonne "score" est supérieure à 50
        df_filtré = filtrer_lignes_scores(df)

        if df_filtré is not None and len(df_filtré) > 0:
            # Calculer la
```
![alt text](image-1.png)
#### 3️⃣ **Prompt Itératif**
```
# Première requête
Écris un script Python qui lit un fichier CSV, filtre les lignes où la colonne "score" > 50, puis calcule la moyenne et la variance.

# Deuxième requête (après avoir reçu le code)
Maintenant, vérifie ce code et propose des améliorations pour :
- Gérer les erreurs potentielles
- Améliorer la lisibilité
- Optimiser les performances
```
### Réponse
```bash
import pandas as pd

def calculate_mean_variance(csv_file):
    try:
        # Lire le fichier CSV
        df = pd.read_csv(csv_file)

        # Filtrer les lignes où "score" > 50
        filtered_df = df[df['score'] > 50]

        # Calculer la moyenne des scores
        mean_score = filtered_df['score'].mean()

        # Calculer la variance des scores
        variance_score = filtered_df['score'].var()

        print(f" Moyenne des scores supérieurs à 50 : {mean_score:.2f}")
        print(f" Variance des scores supérieurs à 50 : {variance_score:.2f}")

    except FileNotFoundError:
        print(" Fichier CSV non trouvé.")
    except pd.errors.EmptyDataError:
        print(" Fichier CSV est vide.")
    except pd.errors.ParserError as e:
        print(f" Erreur de lecture du fichier CSV : {e}")

# Exemple d'utilisation
csv_file = "donnees.csv"
calculate_mean_variance(csv_file)

Dans ce script, la fonction calculate_mean_variance lit un fichier CSV à l'aide de pd.read_csv, filtre les lignes où la colonne "score" est supérieure à 50 à l'aide de la méthode .loc, calcule la moyenne et la variance des scores avec .mean() et .var(), respectivement. Enfin, il imprime les résultats.

Si le fichier CSV n'existe pas, si le fichier est vide ou s'il y a une erreur de lecture, il affiche un message d'erreur correspondant.
```
![alt text](image-2.png)

```bash
import pandas as pd

def lire_fichier_csv(fichier):
    """Lire un fichier CSV"""
    try:
        return pd.read_csv(fichier)
    except FileNotFoundError:
        print(f" Fichier {fichier} non trouvé.")
        return None
    except pd.errors.EmptyDataError:
        print(f" Fichier {fichier} est vide.")
        return None
    except pd.errors.ParserError as e:
        print(f" Erreur de lecture du fichier {fichier} : {e}")
        return None

def calculer_moyenne_variance(df):
    """Calculer la moyenne et la variance des scores supérieurs à 50"""
    filtered_df = df.loc[df['score'] > 50]

    if filtered_df.empty:
        print(" Aucune ligne avec score supérieur à 50.")
        return None, None

    mean_score = filtered_df['score'].mean()
    variance_score = filtered_df['score'].var()

    return mean_score, variance_score

def traiter_fichier(csv_file):
    """Trtraiter un fichier CSV"""
    df = lire_fichier_csv(csv_file)

    if not df:
        print(" Traitement abandonné.")
        return

    mean_score, variance_score = calculer_moyenne_variance(df)

    if mean_score and variance_score:
        print(f" Moyenne des scores supérieurs à 50 : {mean_score:.2f}")
        print(f" Variance des scores supérieurs à 50 : {variance_score:.2f}")

# Exemple d'utilisation
csv_file = "donnees.csv"
traiter_fichier(csv_file)
Les améliorations proposées sont :

Gestion des erreurs :

Dans la fonction lire_fichier_csv, j'ai ajouté des exceptions pour gérer les erreurs de lecture du fichier CSV.
Dans la fonction traiter_fichier, j'ai vérifié si le dataframe est vide avant calculer la moyenne et la variance.
Amélioration de la lisibilité :

J'ai utilisé des noms de fonctions plus clairs (lire_fichier_csv et calculer_moyenne_variance) pour améliorer la lisibilité du code.
J'ai ajouté des commentaires pour
```
![alt text](image-3.png)


## 📄 Exercice 3 - Résumé critique et analyse

### Objectif
Tester la capacité du modèle à analyser et reformuler un texte scientifique.

### Texte scientifique à utiliser

```
Les réseaux de neurones convolutionnels (CNN) ont révolutionné le domaine de la vision par ordinateur. Ces architectures, inspirées du cortex visuel, utilisent des filtres convolutionnels pour extraire automatiquement des caractéristiques hiérarchiques des images. Les premières couches détectent des features simples comme les contours, tandis que les couches profondes identifient des patterns complexes. L'entraînement par rétropropagation permet d'optimiser ces filtres. Les CNN excellent dans diverses tâches : classification d'images, détection d'objets, segmentation sémantique. Leur succès repose sur trois principes : la connectivité locale, le partage de poids et le pooling. Cependant, ils présentent des limitations : besoin de grandes quantités de données annotées, sensibilité aux perturbations adversariales, manque d'interprétabilité. Les recherches actuelles visent à améliorer leur robustesse et leur efficacité computationnelle, notamment via les architectures Transformer et les techniques de pruning.
```

### Les 3 tâches à réaliser

#### 1️⃣ **Résumé en 5 phrases**
 
Résume ce texte en exactement 5 phrases claires et concises :

```bash
La détection d’anomalies dans les images médicales constitue un enjeu majeur pour l’aide au diagnostic et l’amélioration des soins de santé. Les réseaux de neurones convolutionnels (Convolutional Neural Networks, CNN) sont largement utilisés dans ce domaine en raison de leur capacité à extraire automatiquement des caractéristiques pertinentes à partir d’images complexes. Contrairement aux méthodes traditionnelles basées sur des règles manuelles, les CNN apprennent directement à partir des données, ce qui leur permet de détecter des motifs subtils souvent invisibles à l’œil humain.

Le processus commence par la collecte et le prétraitement des images médicales, incluant la réduction du bruit, la normalisation et l’amélioration du contraste. Ces étapes sont essentielles pour garantir la qualité des données d’entrée. Ensuite, le CNN extrait des caractéristiques hiérarchiques à l’aide de couches convolutionnelles, qui identifient progressivement des structures simples, comme les contours, puis des formes plus complexes associées à des anomalies pathologiques.

L’entraînement du modèle repose généralement sur un apprentissage supervisé, utilisant des images annotées comme normales ou anormales. Le réseau ajuste ses paramètres afin de minimiser l’erreur de classification. Une fois entraîné, le modèle peut analyser de nouvelles images et estimer la probabilité de présence d’anomalies. Des techniques complémentaires, telles que la validation croisée et la régularisation, sont souvent employées pour améliorer la généralisation du modèle et éviter le surapprentissage.

Enfin, les résultats produits par le CNN doivent être interprétés et validés par des professionnels de santé. Ainsi, les CNN ne remplacent pas le médecin, mais constituent un outil puissant d’aide à la décision, contribuant à un diagnostic plus rapide, plus précis et plus fiable.
```
 
### Réponse
![alt text](image-4.png)
#### 2️⃣ **Analyse critique**
```
À partir de ce texte, identifie :
- 3 points forts ou avantages des CNN
- 3 limitations ou faiblesses des CNN

 
```
### Réponse
![alt text](image-5.png)
#### 3️⃣ **Vulgarisation**
```
Réécris ce résumé pour qu'il soit compréhensible par quelqu'un qui n'a aucune connaissance en informatique ou en IA. Utilise des analogies simples et évite le jargon technique.

[Coller le résumé obtenu à l'étape 1]
```
### Réponse
![alt text](image-6.png)
---

## 🔄 Exercice 4 - Optimisation et comparaison

### Objectif
Reprendre un prompt précédent et l'améliorer progressivement.

### Exemple d'amélioration

#### **Prompt Original** (de l'Exercice 1)
```
Comment un CNN détecte-t-il des anomalies dans des images médicales ?
```
### Réponse
````bash
Un CNN (Convolutional Neural Network) peut détecter des anomalies dans des images médicales en utilisant plusieurs techniques de traitement d'images et de apprentissage automatique. Voici une vue d'ensemble des étapes et des techniques utilisées :

Prétraitement : Les images médicales sont prétraitées pour améliorer leur qualité et réduire les effets de la noise ou des défauts d'imagerie. Cela peut inclure des opérations telles que :
Normalisation des couleurs
Réduction de la résolution
Suppression des pixels noirs
Préparation des données : Les images médicales sont préparées pour le traitement par un CNN en créant des ensembles d'apprentissage qui incluent les images normales et anormales. Ces ensembles peuvent être créés à l'aide de techniques telles que :
Sélection aléatoire
Réplication multiple
Préparation de données virtuelles (si les données réelles sont limitées)
Architecture du CNN : Les architectures de CNN sont conçues pour détecter des anomalies dans des images médicales en utilisant des couches convolutionnelles, de pooling et de couches de classification. Certaines architectures populaires incluent :
VGG16
ResNet50
MobileNetV2
Apprentissage automatique : Le CNN est entraîné sur les ensembles de données préparés à l'aide d'algorithmes tels que :
Stochastic Gradient Descent (SGD)
Momentum
Lernen par renforcement
Évaluation des performances : Les performances du CNN sont évaluées en utilisant des métriques telles que :
Précision
Sensibilité spécifique
Véracité spécifique
AUC-ROC (Area Under the Receiver Operating Characteristic Curve)
Ensemble de modèles : Les résultats des différents CNN peuvent être combinés pour améliorer les performances globales en utilisant des techniques telles que :
Voting
Ensemble des règles
Les techniques de traitement d'images spécifiques utilisées pour détecter des anomalies dans des images médicales incluent :

Contraste : Les techniques de contraste, telles que le
```
![alt text](image-7.png)

#### **Prompt Amélioré**
```
Explique comment un CNN détecte des anomalies dans des images médicales.

Format attendu :
1. Prétraitement des données (2-3 phrases)
2. Architecture du CNN (2-3 phrases)
3. Entraînement du modèle (2-3 phrases)
4. Détection d'anomalies (2-3 phrases)

Contraintes :
- Style : Technique mais accessible
- Longueur : Maximum 300 mots
- Inclure : Un exemple concret d'anomalie détectée (tumeur, fracture, lésion)
- Éviter : Le jargon trop complexe sans explication
```

### Aspects à améliorer
- ✅ Contraintes de style (formel, vulgarisé, technique)
- ✅ Clarification des instructions (format, structure)
- ✅ Structure de sortie (numérotation, sections, bullet points)
- ✅ Contraintes de longueur
- ✅ Exemples concrets demandés

### Tableau à remplir

| Aspect | Prompt Original | Prompt Amélioré | Différence dans la réponse |
|--------|----------------|-----------------|----------------------------|
| [À définir] | [copier] | [copier] | [analyser] |

---

## 📊 Analyse des résultats

À la fin des 4 exercices, répondez aux questions suivantes dans un document séparé :

### Questions d'analyse

1. **Quelle stratégie a donné les meilleures réponses ?**
   - Pour quel type de tâche ?
   - Pourquoi selon vous ?

2. **Quand utiliser chaque technique ?**
   - **Few-shot** : Quand l'utiliser ? Avantages/Inconvénients ?
   - **Chain-of-Thought (CoT)** : Dans quels contextes est-ce le plus efficace ?
   - **Instructions détaillées** : Quand sont-elles nécessaires ?

3. **Impact de la précision des prompts**
   - Comment la structure influence-t-elle la qualité ?
   - Les contraintes améliorent-elles toujours la réponse ?
   - Y a-t-il un risque de sur-spécification ?

4. **Observations sur les paramètres**
   - Avez-vous testé différentes températures ?
   - Quel impact sur la créativité vs précision ?

5. **Limites observées**
   - Quelles limites du modèle avez-vous rencontrées ?
   - Certains prompts ont-ils échoué ? Pourquoi ?

---

## 💡 Conseils pratiques

### Configuration optimale selon la tâche

| Tâche | Température | Top-k | Top-p | Tokens |
|-------|-------------|-------|-------|--------|
| Code précis | 0.2 - 0.4 | 20-30 | 0.8 | 1024 |
| Raisonnement | 0.5 - 0.7 | 40 | 0.9 | 512 |
| Créativité | 0.8 - 1.2 | 50-80 | 0.95 | 1024 |

### Bonnes pratiques

✅ **À faire :**
- Testez chaque prompt plusieurs fois
- Notez les variations dans les réponses
- Prenez des captures d'écran
- Comparez objectivement (longueur, structure, pertinence)
- Documentez vos observations

❌ **À éviter :**
- Tester avec des paramètres différents entre les stratégies
- Juger trop rapidement une approche
- Oublier de sauvegarder les réponses
- Ne tester qu'une seule fois chaque prompt

### Astuces pour l'analyse

1. **Utilisez des critères objectifs** :
   - Longueur de la réponse
   - Présence d'exemples concrets
   - Structure (paragraphes, listes)
   - Respect des consignes

2. **Notez les patterns** :
   - Certains prompts génèrent-ils toujours des listes ?
   - Le few-shot améliore-t-il la structure ?
   - Le CoT augmente-t-il la longueur ?

3. **Comparez avec vos attentes** :
   - La réponse répond-elle à la question ?
   - Manque-t-il des informations importantes ?
   - Y a-t-il des informations superflues ?

---

## 📚 Ressources complémentaires

### Documentation
- [Ollama Documentation](https://ollama.com/docs)
- [Streamlit Documentation](https://docs.streamlit.io)
- [Prompt Engineering Guide](https://www.promptingguide.ai/)

### Techniques de prompting avancées
- **Zero-shot** : Aucun exemple fourni
- **Few-shot** : 1 à 5 exemples fournis
- **Chain-of-Thought** : Demander un raisonnement étape par étape
- **Self-consistency** : Générer plusieurs réponses et choisir la plus fréquente
- **Tree-of-Thoughts** : Exploration de plusieurs chemins de raisonnement

