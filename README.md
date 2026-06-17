# Robustez de CNNs vs Vision Transformers em Robótica com Oclusão e Ruído

Reprodução, em código modular, do estudo comparativo de robustez entre redes
convolucionais (ResNet-50, ConvNeXt) e Vision Transformers (ViT-B/16) sob
degradações visuais controladas — ruído, desfoque, compressão, névoa e
oclusões — em tarefas de classificação voltadas à percepção robótica.

Autores: Renan Mazetto, Weliton Rodrigues, Guilherme Saggioratto
Orientador: Prof. Dr. Diego Renan Bruno — IBILCE / UNESP, São José do Rio Preto

> Nota de reprodução: este repositório reimplementa a metodologia descrita na
> apresentação do trabalho. Os valores de parâmetros não explicitados nos
> slides foram escolhidos de forma plausível e marcados como `[ASSUMIDO]` em
> `config/config.yaml`. Por isso, os números obtidos não são idênticos aos do
> estudo original (ver seção "Fidelidade da reprodução").

## Visão geral

O objetivo é avaliar quanto cada arquitetura perde de desempenho quando a
imagem deixa de ser "limpa" e passa a sofrer perturbações típicas de operação
em campo. A hipótese central do trabalho é que o campo de visão global da
atenção (ViT) e o design modernizado da ConvNeXt conferem maior resiliência do
que uma CNN clássica (ResNet-50).

O fluxo completo é:

```
Imagem (64x64) -> Resize (224x224) -> Augmentation (flip) ->
A.SomeOf(corrupções/oclusões por severidade) -> Normalização (ImageNet) ->
Tensor (CHW) -> Modelo (ResNet50 | ConvNeXt | ViT) -> Predição (10 classes)
```

## Estrutura do repositório

```
robustez-cnn-vit/
├── config/
│   └── config.yaml              # fonte única de verdade (hiperparâmetros)
├── docs/
│   ├── documentacao_tecnica.md  # documentação técnica detalhada
│   ├── metodologia.md           # decisões de método e mapeamento aos slides
│   └── arquitetura.md           # arquitetura de software e fluxo de dados
├── src/
│   ├── data/                    # subconjunto, splits, dataset/dataloaders
│   ├── perturbations/           # corrupções, oclusões, severidade, pipeline
│   ├── models/                  # fábrica de modelos + transfer learning
│   ├── training/                # trainer, callbacks
│   ├── evaluation/              # métricas, robustez, inferência
│   └── utils/                   # seed, io, visualização
├── scripts/                     # 01..05: pipeline executável fim-a-fim
├── tests/                       # testes unitários (pytest)
├── requirements.txt
└── setup.py
```

Cada subpacote tem responsabilidade única (dados, perturbações, modelos,
treino, avaliação), de modo que cada peça possa ser testada e substituída de
forma independente.

## Instalação

```bash
git clone <url-do-repo>
cd robustez-cnn-vit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requer Python 3.9+. Uma GPU é recomendada para o treino, mas o código cai
automaticamente para CPU.

## Dados

A base é o Tiny ImageNet-200 (200 classes, 500 imagens de treino por classe,
64x64). Baixe e extraia em `data/raw/`:

```bash
mkdir -p data/raw
# baixe tiny-imagenet-200.zip da fonte oficial e extraia em data/raw/
```

O subconjunto usado são 10 classes balanceadas: bullet train, go-kart,
jinrikisha (rickshaw), lifeboat, moving van, remote control, sports car,
umbrella, viaduct e water tower.

## Como executar (pipeline completo)

```bash
# 1) Constrói o subconjunto de 10 classes e os splits 70/15/15 estratificados
python scripts/01_build_subset.py

# 2) Treina cada modelo sob a severidade alvo (5 = máxima)
python scripts/02_train.py --model resnet50 --severity 5
python scripts/02_train.py --model convnext --severity 5
python scripts/02_train.py --model vit       --severity 5

# 3) Avalia (teste limpo e 50% degradado): matriz de confusão, P/R/F1, queda
python scripts/03_evaluate.py --model resnet50 --severity 5
python scripts/03_evaluate.py --model convnext --severity 5
python scripts/03_evaluate.py --model vit       --severity 5

# 4) Consolida a tabela comparativa e o gap de generalização
python scripts/04_plot_results.py --severity 5

# 5) Inferência em novas imagens
python scripts/05_inference.py --images caminho/img1.jpg caminho/img2.jpg
```

Os artefatos (checkpoints, históricos, figuras e relatórios) ficam em
`outputs/<modelo>/sev<n>/`.

## Métricas avaliadas

- Acurácia Top-1 em dados limpos (baseline) e sob severidade 5.
- Queda absoluta de acurácia (em pontos percentuais) entre limpo e severo.
- Matriz de confusão por modelo e cenário.
- Precision, Recall e F1-score por classe.
- Gap de generalização (train_acc - val_acc) por época.

## Testes

```bash
pytest
```

Os testes cobrem a forma de saída do pipeline de transformação, a execução
para todas as severidades e a corretude das métricas de robustez.

## Estado de validação

O projeto foi validado nos seguintes pontos (sem treino completo, que exige
dataset e GPU):

- Os 10 WordNet IDs do `config.yaml` foram conferidos contra a lista oficial
  do Tiny ImageNet-200 — todos presentes e com nomes idênticos aos da
  apresentação.
- O pipeline de perturbações roda de ponta a ponta na Albumentations 2.0.8
  com numpy 2.x, graças à camada de compatibilidade
  (`src/perturbations/_compat.py`), que adapta os transforms entre as séries
  1.4.x e 2.x da biblioteca.
- A lógica de transfer learning foi verificada: a ResNet-50 mantém apenas a
  head treinável (~20 mil parâmetros) e o ViT-B/16 libera head + 2 blocos
  finais (~14 milhões), como esperado.
- A suíte `pytest` passa (6 testes).

## Fidelidade da reprodução

O que vem diretamente da apresentação e está fielmente reproduzido: as três
arquiteturas e suas estratégias de transfer learning, o dataset e a divisão
estratificada (3500/750/750), o catálogo de corrupções e oclusões, o uso de
`A.SomeOf(n_corruptions)`, os hiperparâmetros de treino (Adam, batch 32,
EarlyStopping paciência 5, ReduceLROnPlateau paciência 3 fator 0.2) e as
métricas.

O que foi assumido por não constar nos slides: os ranges exatos de cada
parâmetro de perturbação, a variante da ConvNeXt (adotada `convnext_tiny`),
a learning rate e weight decay, o número de blocos finais descongelados no ViT
e a semente aleatória. Todos esses pontos estão centralizados e comentados em
`config/config.yaml`, podendo ser ajustados sem tocar no código.

Consulte `docs/` para a documentação técnica completa.

## Referências

He et al. (2016) Deep Residual Learning for Image Recognition, CVPR.
Dosovitskiy et al. (2021) An Image is Worth 16x16 Words, ICLR.
Bhojanapalli et al. (2021) Understanding Robustness of Transformers, ICCV.
Bai et al. (2021) Are Transformers More Robust Than CNNs?, NeurIPS.
Han et al. (2020) A Survey on Visual Transformer, TPAMI.
Liu et al. (2022) A ConvNet for the 2020s, CVPR.

Licença: MIT.
