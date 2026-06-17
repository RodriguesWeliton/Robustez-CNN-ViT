# Metodologia e Mapeamento aos Slides

Este documento liga cada decisão de implementação ao slide correspondente da
apresentação, separando o que é fiel ao original do que foi assumido.

## Mapeamento slide a slide

| Slide | Conteúdo                          | Onde está no código                              |
|-------|-----------------------------------|-------------------------------------------------|
| 12    | Objetivos e hipóteses             | `README.md`, `docs/documentacao_tecnica.md`     |
| 13    | Modelos, datasets, perturbações   | `src/models/factory.py`, `src/perturbations/`   |
| 14    | Métricas de avaliação             | `src/evaluation/metrics.py`, `robustness.py`    |
| 16    | Subconjunto de 10 classes         | `config/config.yaml`, `src/data/subset.py`      |
| 17    | Divisão estratificada 70/15/15    | `src/data/split.py`                             |
| 19    | Pipeline de processamento         | `src/perturbations/pipeline.py`                 |
| 21    | Corrupções aplicadas              | `src/perturbations/corruptions.py`              |
| 24    | Oclusões aplicadas                | `src/perturbations/occlusions.py`               |
| 27    | Estratégia de treinamento         | `src/training/trainer.py`, `callbacks.py`       |
| 29-30 | Convergência dos modelos          | `scripts/02_train.py`, curvas em `outputs/`     |
| 31    | Gap de generalização              | `src/evaluation/robustness.py`, `scripts/04`    |
| 32-33 | Matrizes de confusão              | `scripts/03_evaluate.py`                        |
| 34    | Acurácia e queda absoluta         | `src/evaluation/robustness.py`, `scripts/04`    |
| 35    | Precision/Recall/F1               | `src/evaluation/metrics.py`, `scripts/03`       |
| 36    | Inferência em novas imagens       | `src/evaluation/inference.py`, `scripts/05`     |

## Parâmetros explícitos nos slides (reproduzidos fielmente)

- 10 classes balanceadas, 500 imagens por classe na base.
- Divisão estratificada 3500/750/750 (70/15/15).
- Resize para 224x224; Horizontal Flip com p=0.5.
- Seleção de perturbações via `A.SomeOf(n_corruptions)`, sem repetição.
- Níveis de severidade: SEV1 n=1, SEV3 n=2, SEV5 n=2.
- Catálogo de corrupções: Gaussian Noise, Motion Blur, JPEG Compression,
  Brightness/Contrast, Fog.
- Catálogo de oclusões: GridDropout, CoarseDropout (Cutout), Random Erasing.
- ResNet-50 e ConvNeXt com backbone congelado; ViT-B/16 com fine-tuning
  parcial dos blocos finais.
- Transfer learning a partir de pesos do ImageNet.
- Treino: batch 32, Adam, EarlyStopping (paciência 5), ReduceLROnPlateau
  (paciência 3, fator 0.2), épocas "até convergência".
- Avaliação: teste sem alterações e com 50% degradado, severidade 5.

## Parâmetros assumidos (não constam nos slides)

| Parâmetro                         | Valor adotado            | Justificativa                          |
|-----------------------------------|--------------------------|----------------------------------------|
| Semente aleatória                 | 42                       | Convenção comum                        |
| Variante da ConvNeXt              | `convnext_tiny`          | Equilíbrio custo/desempenho            |
| Learning rate                     | 1e-4                     | Padrão para fine-tuning com Adam       |
| Weight decay                      | 1e-4                     | Regularização leve                     |
| Blocos finais do ViT descongelados| 2                        | Adapta atenção sem treino completo     |
| Ranges de cada perturbação        | ver `config.yaml`        | Plausíveis para os cenários descritos  |
| `max_epochs`                      | 50                       | Teto para o "até convergência"         |

Todos esses valores estão centralizados em `config/config.yaml` e podem ser
ajustados para aproximar os resultados do estudo original, caso os parâmetros
exatos sejam disponibilizados.

## Por que os números não baterão exatamente

A acurácia final depende de: sementes, ordem de batches, valores precisos de
cada corrupção (ex.: variância exata do ruído, tamanho do kernel de blur),
variante exata da ConvNeXt e da inicialização da head. Como esses detalhes não
estão na apresentação, a reprodução é fiel em método e em tendência esperada
(ViT mais robusto, seguido por ConvNeXt, e ResNet-50 mais sensível), mas não em
dígitos individuais.
