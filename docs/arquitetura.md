# Arquitetura de Software

O projeto segue uma arquitetura em camadas, com responsabilidade única por
módulo e dependências fluindo sempre dos scripts para os pacotes de `src/`,
nunca o contrário.

## Camadas

```
                  config/config.yaml
                         │  (fonte única de verdade)
                         ▼
  scripts/  ──► src/data ──► src/perturbations ──► src/models
     │              │               │                  │
     │              └──────► src/training ◄────────────┘
     │                          │
     └──────────────────► src/evaluation
                                │
                          src/utils (transversal)
```

- `config/`: parâmetros declarativos. Nenhum valor mágico no código.
- `src/data/`: aquisição, subconjunto, divisão e carregamento (DataLoaders).
- `src/perturbations/`: corrupções, oclusões, severidade e montagem do
  pipeline de transformação.
- `src/models/`: criação dos modelos e aplicação das estratégias de
  transfer learning.
- `src/training/`: laço de treino, callbacks e schedulers.
- `src/evaluation/`: métricas, robustez e inferência.
- `src/utils/`: utilidades transversais (semente, io/config, visualização).
- `scripts/`: orquestração executável, um passo por arquivo (01 a 05).

## Fluxo de dados (de ponta a ponta)

1. `01_build_subset.py` lê a config, copia as 10 classes e gera os splits
   estratificados em disco.
2. `02_train.py` constrói os pipelines (base e corrompido), instancia o
   modelo via `factory`, e treina com o `Trainer`, salvando checkpoint,
   histórico e curvas.
3. `03_evaluate.py` recarrega o melhor checkpoint e avalia nos cenários
   limpo e 50% degradado, gerando matriz de confusão, heatmaps de P/R/F1 e
   o resumo de acurácia/queda.
4. `04_plot_results.py` agrega os três modelos numa tabela de robustez e
   plota o gap de generalização.
5. `05_inference.py` aplica os modelos treinados a novas imagens.

## Princípios de design

- Configuração centralizada: trocar um hiperparâmetro nunca exige editar
  código. Tudo passa por `config.yaml`.
- Particionamento por domínio: cada perturbação e cada etapa do pipeline vive
  em um módulo próprio, facilitando adicionar uma nova corrupção sem tocar nas
  demais.
- Inversão de dependência sobre a biblioteca de modelos: o `factory` isola o
  `timm`, então trocar a fonte dos modelos exige mudar um único arquivo.
- Testabilidade: a lógica pura (severidade, métricas) é testável sem GPU.

## Extensões previstas

- Novo backbone: adicionar entrada em `config.models` e, se necessário, uma
  estratégia de descongelamento em `factory.py`.
- Nova perturbação: criar o construtor em `corruptions.py` ou `occlusions.py`
  e incluí-lo no pool do `pipeline.py`.
- Avaliação em hardware embarcado: novo módulo em `src/evaluation/` para medir
  latência e consumo (trabalho futuro apontado pela apresentação).
