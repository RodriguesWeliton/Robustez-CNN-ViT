# Documentação Técnica

Este documento descreve em profundidade cada componente do projeto, as
decisões de implementação e como elas se conectam à metodologia do trabalho
"Robustez de CNNs vs Vision Transformers em Robótica com Oclusão e Ruído".

## 1. Contexto e objetivo

Sistemas robóticos autônomos dependem de percepção visual confiável, mas
operam em campo sob ruído de sensor, oclusões e variações de iluminação.
O projeto quantifica a robustez de três arquiteturas a essas degradações,
medindo quanto cada uma preserva de desempenho quando a entrada se afasta da
distribuição "limpa" de treino.

Modelos avaliados:

| Modelo     | Família             | Viés indutivo        | Estratégia de treino     |
|------------|---------------------|----------------------|--------------------------|
| ResNet-50  | CNN clássica        | Local (convolução)   | Backbone congelado       |
| ConvNeXt   | CNN modernizada     | Local (kernel 7x7)   | Backbone congelado       |
| ViT-B/16   | Vision Transformer  | Global (atenção)     | Fine-tuning parcial      |

## 2. Conjunto de dados

Base original: Tiny ImageNet-200, derivado do ImageNet, com 200 classes,
500 imagens de treino por classe e resolução nativa de 64x64.

Subconjunto: 10 classes balanceadas, escolhidas para concentrar o custo
computacional e ainda assim cobrir categorias visualmente distintas
(veículos, estruturas, objetos). A lista de WordNet ids está em
`config/config.yaml`.

Divisão estratificada (preserva a proporção de classes):

| Conjunto  | Por classe | Total | Percentual |
|-----------|------------|-------|------------|
| Treino    | 350        | 3500  | 70%        |
| Validação | 75         | 750   | 15%        |
| Teste     | 75         | 750   | 15%        |

Implementação: `src/data/subset.py` monta o subconjunto por cópia; `src/data/
split.py` usa `sklearn.model_selection.train_test_split` em duas etapas
(treino vs resto; depois validação vs teste) com `stratify` para garantir o
balanceamento.

## 3. Perturbações

O coração do experimento. O pipeline aplica, por amostra, com probabilidade
configurável, um subconjunto aleatório de perturbações selecionado por
`A.SomeOf(n)`, onde `n` depende da severidade.

### 3.1 Corrupções (`src/perturbations/corruptions.py`)

| Corrupção           | Cenário real simulado                       | Implementação Albumentations |
|---------------------|---------------------------------------------|------------------------------|
| Gaussian Noise      | Ruído eletrônico, baixa luminosidade        | `GaussNoise`                 |
| Motion Blur         | Movimento da câmera/objeto                  | `MotionBlur`                 |
| JPEG Compression    | Compressão agressiva para transmissão       | `ImageCompression`           |
| Brightness/Contrast | Variações de iluminação e exposição         | `RandomBrightnessContrast`   |
| Fog                 | Névoa, fumaça, condições atmosféricas       | `RandomFog`                  |

### 3.2 Oclusões (`src/perturbations/occlusions.py`)

| Técnica        | Tipo de oclusão        | Cenário real                          | Implementação        |
|----------------|------------------------|---------------------------------------|----------------------|
| CoarseDropout  | Aleatória (Cutout)     | Objetos parcialmente cobertos         | `CoarseDropout`      |
| GridDropout    | Estruturada em grade   | Falhas de sensor, perda de pacotes    | `GridDropout`        |
| Random Erasing | Retangular preenchida  | Sobreposição de elementos na cena     | `CoarseDropout`*     |

\* Random Erasing é implementado via `CoarseDropout` com preenchimento
colorido/ruidoso, equivalente funcional do RandomErasing.

### 3.3 Severidade (`src/perturbations/severity.py`)

Cada nível define dois eixos:

- `n_corruptions`: quantas perturbações são combinadas (entrada do `A.SomeOf`).
- `intensity` em [0,1]: escala linearmente os parâmetros de cada perturbação
  entre os limites mínimo e máximo definidos na config.

Mapeamento adotado (conforme os slides): Severidade 1 -> n=1; Severidade 3 ->
n=2; Severidade 5 -> n=2 com intensidade máxima. O escalonamento de parâmetros
é feito por `scale()` e `scale_int()`.

### 3.4 Montagem do pipeline (`src/perturbations/pipeline.py`)

Dois pipelines são construídos:

- `build_base_transform`: Resize(224) + HorizontalFlip + Normalize + ToTensor.
- `build_corrupt_transform`: o base + `A.SomeOf([corrupções+oclusões], n)`
  inserido antes da normalização.

A normalização usa as estatísticas do ImageNet, coerente com o uso de pesos
pré-treinados.

### 3.5 Compatibilidade de versão (`src/perturbations/_compat.py`)

A Albumentations renomeou vários parâmetros entre as séries 1.x e 2.x (ex.:
`GaussNoise.var_limit` virou `std_range`; `CoarseDropout.max_holes` virou
`num_holes_range`). Para não travar uma versão única, este módulo inspeciona a
assinatura de cada transform instalada e passa os argumentos que aquela versão
aceita. O pipeline foi testado e funciona na 1.4.x e na 2.x.

## 4. Modelos e transfer learning (`src/models/factory.py`)

Todos os modelos vêm do `timm`, pré-treinados em ImageNet, com a cabeça de
classificação adaptada para 10 classes.

- ResNet-50 e ConvNeXt: backbone congelado (`requires_grad=False`), apenas a
  head é treinada. Estratégia barata e estável para datasets pequenos.
- ViT-B/16: fine-tuning parcial — head + os últimos N blocos do encoder
  descongelados (N configurável; padrão 2), permitindo adaptar a atenção das
  camadas finais sem treinar o modelo inteiro.

`count_trainable()` reporta o número de parâmetros efetivamente treináveis.

## 5. Treinamento (`src/training/`)

`trainer.py` implementa o laço de treino/validação:

- Otimizador Adam sobre os parâmetros treináveis, batch size 32.
- `CrossEntropyLoss`.
- `ReduceLROnPlateau` (paciência 3, fator 0.2) monitorando `val_loss`.
- `EarlyStopping` (paciência 5) em `callbacks.py`, salvando o melhor
  checkpoint por menor `val_loss`.
- Treina "até convergência", limitado por `max_epochs`.

O histórico (loss/acc de treino e validação por época) é salvo em JSON e
plotado como curvas de convergência.

## 6. Avaliação (`src/evaluation/`)

`metrics.py`: coleta predições, calcula acurácia Top-1, matriz de confusão e
precision/recall/F1 por classe (via scikit-learn).

`robustness.py`: deriva a queda absoluta de acurácia (limpo - severo, em p.p.)
e o gap de generalização por época.

`inference.py`: predição em novas imagens com a probabilidade softmax da
classe vencedora, reproduzindo o slide de inferência.

Cenários de teste (conforme os slides): conjunto sem alterações (fração 0.0) e
conjunto com 50% das imagens degradadas (fração 0.5), ambos sob severidade 5.

## 7. Reprodutibilidade

`src/utils/seed.py` fixa as sementes de `random`, `numpy` e `torch` e ativa o
modo determinístico do cuDNN. Ainda assim, resultados podem variar entre GPUs
e versões de bibliotecas — limitação inerente, não um defeito do código.

## 8. Limitações herdadas do estudo

Conforme a própria apresentação aponta como trabalhos futuros: a avaliação não
mede latência nem consumo em hardware embarcado; usa imagens 64x64 reescaladas
para 224 (introduz artefatos de upscaling); e não padroniza por completo o
fine-tuning entre arquiteturas. Esses pontos são candidatos naturais a
extensão deste repositório.
