# MarsRAG · Recherche multilingue sur les missions martiennes

[English](README.md) · [中文](README.zh-CN.md) · [Rapport technique en anglais](docs/report.md)

Comment retrouver une source chinoise à partir d’une question en français ? MarsRAG permet de comparer quatre méthodes de recherche sur 40 fiches consacrées aux communications, aux rovers et aux instruments scientifiques. Chaque résultat donne accès au texte chinois, à une synthèse en français et à la source de la NASA ou du JPL.

![Comparaison des résultats pour une question sur le temps de propagation](docs/lab.png)

## Essai local

Depuis la racine du dépôt, avec Python 3.12 sous macOS ou Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Ouvrez le [laboratoire de recherche](http://127.0.0.1:8000/). Sélectionnez **C02F** et comparez les rangs du document sur le temps de propagation entre la Terre et Mars. Essayez ensuite **M03P**, une question familière sur le stockage des roches. Dans ce cas, la fusion adaptative fait passer le document attendu du cinquième au sixième rang.

Les exemples utilisent des scores de similarité enregistrés et un calcul BM25 en temps réel. Pour les nouvelles requêtes, BM25 fonctionne seul par défaut. Pour activer la recherche sémantique, lancez Ollama avec le modèle `qwen3-embedding:0.6b` et ajoutez `MARSRAG_EMBED_MODEL=qwen3-embedding:0.6b` dans le fichier local `.env` avant de redémarrer le serveur Python.

## Résultats et limites

Les 200 questions comprennent 120 formulations en chinois, 40 en anglais et 40 en français. Les textes indexés sont en chinois. Les synthèses françaises servent uniquement à la lecture.

| Méthode | Document attendu en première position, français | Rappel à 5, toutes langues |
| --- | ---: | ---: |
| BM25 | 16/40 | 74,0 % |
| Recherche dense | 39/40 | 99,5 % |
| Fusion à poids égaux | 29/40 | 98,5 % |
| Fusion adaptative | 38/40 | 99,5 % |

La recherche dense et la fusion adaptative retrouvent chacune 199 documents attendus sur 200 dans les cinq premiers résultats. Elles échouent sur des questions différentes. Le corpus est restreint et les questions ont été construites à partir des fiches. Ces mesures portent sur la recherche documentaire. La qualité des réponses générées doit être évaluée séparément.

## Vérification

```sh
python -m unittest discover -s tests -v
python -m evaluation.benchmark
diff -ru evaluation/results runs/replay
```

L’[espace de questions-réponses en chinois](http://127.0.0.1:8000/chat) propose sept exemples hors ligne. La génération de nouvelles réponses requiert une instance RAGFlow configurée. Gardez ce service sur votre machine locale, car les opérations de gestion utilisent une clé partagée.

[Protocole et résultats](docs/report.md) · [Provenance des données](docs/data.md) · [Licence MIT du code original](LICENSE)
