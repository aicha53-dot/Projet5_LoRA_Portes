# Rapport d'évaluation — Projet LoRA

## Projet
Adaptation de Stable Diffusion 1.5
à la génération de portes traditionnelles marocaines.

## Données
- 20 photographies sélectionnées.
- 15 images Train.
- 5 images Test.

## Expériences
- Modèle original : Stable Diffusion 1.5.
- Rang 8 : 100, 200 et 300 étapes.
- Intensités : 0.5, 0.75 et 1.0.
- Rang 16 : 300 étapes, intensité 1.0.
- 55 images générées évaluées.
- 11 configurations comparées.

## Meilleure configuration visuelle
- Rang : 8
- Entraînement : 300 étapes
- Intensité LoRA : 0.5
- Note visuelle : 3.900/5
- Baseline visuelle : 3.650/5
- Gain : +0.250 point

## Évaluation automatique
- CLIPScore retenu : 0.8584
- CLIPScore baseline : 0.8688
- Écart CLIP : -0.0104
- Distance dHash moyenne : 30.20
- Similarité moyenne Train : 0.7866

## Surapprentissage
Les comparaisons visuelles des voisins Train
les plus proches ne révèlent pas de copie évidente
des photographies examinées.

Une proximité visuelle avec le domaine
d'entraînement est observée, mais elle ne permet
pas de conclure seule à une mémorisation.

## Conclusion
L'adaptation LoRA a modifié les générations
et certaines configurations obtiennent
de meilleures notes visuelles que la baseline.

La meilleure configuration visuelle dans ce
protocole est LoRA rang 8, 300 étapes, scale 0.5.

Cependant, la baseline conserve le meilleur
score moyen de correspondance texte-image selon CLIP.

## Limites
- Seulement cinq prompts par configuration.
- Une seed fixe par prompt.
- Évaluation visuelle assistée par IA.
- Pas de panel d'évaluateurs indépendants.
- Les résultats ne prouvent pas une supériorité
  générale sur des prompts inédits.
- Le dHash ne constitue pas une mesure
  complète de diversité sémantique.

## Suite
Utiliser la configuration retenue dans
la démonstration interactive Gradio,
puis documenter les limites et les résultats
dans le rapport final.
