# Moroccan Doors AI

## Projet 5 — Adaptation d'un modèle texte-image avec LoRA

### Réalisé par
- Aicha EL BEKALI
- Malak ACHARI

### Établissement
École Marocaine des Sciences de l'Ingénieur (EMSI)

### Module
IA Générative Visuelle

### Encadrant
Pr. Abdoul Nasser Hamidou Soumana

## Présentation

Ce projet consiste à spécialiser Stable Diffusion 1.5 dans la
génération de portes traditionnelles marocaines grâce à LoRA
(Low-Rank Adaptation), sans réentraîner l'intégralité du modèle.

## Objectifs

- Constituer un dataset spécialisé de photographies.
- Établir une baseline avec Stable Diffusion 1.5.
- Adapter le modèle avec LoRA.
- Comparer différents hyperparamètres.
- Évaluer la qualité, la diversité et le surapprentissage.
- Développer une démonstration interactive avec Gradio.

## Dataset

- Source : Wikimedia Commons.
- 20 photographies sélectionnées.
- 15 images d'entraînement et 5 images de test.
- Résolution : 512 x 512 pixels.
- Captions descriptives en anglais.

Les informations relatives aux sources et licences sont
conservées dans les fichiers d'attribution.
La confirmation finale des licences reste nécessaire.

## Architecture

Stable Diffusion 1.5 repose sur :
- Un tokenizer et un encodeur de texte CLIP.
- Un VAE.
- Un U-Net conditionnel.
- Un scheduler de diffusion.
- Des adaptateurs LoRA appliqués aux modules d'attention du U-Net.

## Organisation du projet

| Dossier | Description |
|---|---|
| notebooks/ | Six notebooks du projet |
| scripts/ | Script d'entraînement LoRA |
| configs/ | Hyperparamètres |
| data/ | Métadonnées du dataset |
| results/ | Résultats et évaluations |
| reports/ | Sources et attributions |
| demo/ | Application Gradio |

## Résultats

| Indicateur | Baseline | LoRA finale |
|---|---:|---:|
| Note visuelle assistée | 3.65/5 | 3.90/5 |
| CLIPScore | 0.8688 | 0.8584 |
| Distance dHash moyenne | 29.0 | 30.2 |

### Configuration retenue

- Rang LoRA : 8.
- Étapes d'entraînement : 300.
- LoRA scale : 0.5.
- Guidance scale : 7.5.
- Étapes d'inférence : 30.
- Pic VRAM observé : 4.376 Gio.
- Durée d'entraînement : 218.05 secondes.

## Installation

Installer les dépendances dans un environnement Python
compatible avec PyTorch et CUDA :

pip install -r requirements.txt

Les notebooks ont été exécutés dans Google Colab.
Les photographies et poids LoRA volumineux sont exclus de Git.
Ils doivent être récupérés séparément et placés dans les
répertoires attendus par les notebooks.

## Démonstration

Configurer la variable MOROCCAN_DOORS_PROJECT vers la racine
du projet, puis lancer :

python demo/app.py

La galerie fonctionne sur CPU.
La génération interactive nécessite un GPU CUDA.

## Limites

- Petit dataset d'entraînement.
- Nombre limité de prompts et de seeds.
- Évaluation visuelle assistée par IA.
- CLIPScore moyen inférieur à celui de la baseline.
- Absence de preuve définitive contre le surapprentissage.

## Contexte académique

EMSI — 5ème année
Data Science et Intelligence Artificielle
Année universitaire 2026-2027
