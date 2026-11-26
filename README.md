# Roncador – cubos de fácies e propriedades para o FaciesGAN

Modelagem 3D de propriedades elásticas e petrofísicas (VP, VS, ρ, φ, Sw, Vsh) e de fácies do campo de
Roncador, guiada pela sísmica AVA de 2005, pelos horizontes interpretados (LTrace) e pelos perfis dos
poços. Os cubos saem na grade do projeto Petrel `roncador_04-26-resampled_Tiago`, no formato do
FaciesGAN-Pytorch (`data/`) e em SEG-Y para o Petrel.

**Documentação do processo:** <https://mazzutti.github.io/Roncador-Petrobras/>
**Visualizador 3D interativo:** <https://mazzutti.github.io/Roncador-Petrobras/facies_3d.html>

[![Seção do cubo FAC4 pelos poços (clique para abrir o visualizador 3D)](docs/figs/pocos_fac4_mosaico.png)](https://mazzutti.github.io/Roncador-Petrobras/facies_3d.html)

O GitHub não executa páginas interativas dentro do README; a imagem acima leva ao visualizador no
GitHub Pages. No visualizador dá para escolher a propriedade dos planos (FAC4, FAC7, VP, VS, ρ, φ, Sw,
Vsh, sísmica), mover inline, crossline e fatia em profundidade, ligar os horizontes como linhas ou
superfícies, escolher os poços e comparar cada poço com o cubo (seção FAC4 pelo poço e perfis poço ×
cubo).


## Resultado atual

| | |
|---|---|
| Sísmica | AVA_BF001B de 2005 (0–9°, 9–18°, 18–27°, 27–36°), +9 ms em relação aos horizontes |
| Horizontes | só a pasta Petrel `Horizontes_Interpretation_LTrace` |
| Intervalo de reservatório | RO300_t – RO300_b |
| Fácies (FAC4) | não-reservatório, arenito argiloso, arenito com água, arenito com HC |
| Acerto FAC4 em poço cego | 76,8 % (classe majoritária: 60 %), mediana por poço 0,77 |
| Acerto FAC4 nos poços (in-sample) | mediana 0,82 |

Em andamento: arcabouço com RO330sA_t e RO330sA_b dentro do RO300 e contatos óleo-água no modelo de
fluido (teste em poço cego: 77,6 %, mediana por poço 0,81).

## Pipeline (`faciesgan_export/`)

| Etapa | Módulo | O que faz |
|---|---|---|
| 1 | `s01_wells` | Base de poços: LAS, trajetória, TVDss, TWT, fácies petrofísicas (Facies_petrofisica9) ou derivadas dos perfis |
| 2 | `s02_seismic` | Stacks AVA na grade de modelagem (tempo) |
| 2b | `s02b_well_tie` | Amarração poço-sísmica por sismograma sintético |
| 3 | `s03_model` | Arcabouço estrutural e modelagem de propriedades em tempo |
| 4 | `s04_depth_export` | Conversão para profundidade e exportação no formato FaciesGAN |
| 7 | `s07_well_qc` | QC: cubos × perfis em cada poço |
| 8 | `s08_plot3d` | Visualizador 3D (HTML autocontido) |
| 9–10 | `s09_inversion_prep`, `s10_inversion` | Inversão AVO bayesiana simultânea |
| 11 | `s11_facies_ensemble` | Cubo final de fácies: ensemble de 3 membros + modelo de fluido + Markov vertical |
| 12 | `s12_experiments` | Testes de poço cego (leave-one-well-out) |
| 14 | `s14_segy_export` | SEG-Y em profundidade e em tempo, cubos de probabilidade |
| 15 | `s15_doc_figures` | Figuras da documentação |

Configuração em `faciesgan_export/config.py` (grade, arcabouço, fonte sísmica, intervalo). A cadeia
completa usada nas rodadas está em `scripts/`.

```powershell
python -m venv .venv
.venv\Scripts\pip install numpy scipy pandas pyarrow scikit-learn segyio matplotlib plotly
$env:PYTHONPATH = "."
$env:FACIESGAN_GRID = "petrel"            # grade do projeto Petrel
.venv\Scripts\python -m faciesgan_export.s03_model
```

## Dados neste repositório

Os arquivos grandes estão no **Git LFS** (perfis LAS, grids de horizontes, PDFs, planilhas, `.npz`,
`.parquet`, horizontes exportados e o visualizador completo). Para clonar só o código e a documentação,
sem baixar o LFS (a cota mensal de download do LFS é limitada):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/mazzutti/Roncador-Petrobras.git
git lfs pull --include="horizontes/**"      # depois, só o que precisar
```

| Pasta | Conteúdo |
|---|---|
| `faciesgan_export/` | código do pipeline |
| `petrel_bridge/` | plugin Ocean para rodar workflows do Petrel a partir do Python |
| `docs/` | documentação (GitHub Pages) e figuras |
| `horizontes/` | horizontes LTrace (CPS-3) |
| `wells_jifi/` | perfis LAS exportados do Petrel, com as fácies petrofísicas (Facies_petrofisica9) |
| `faciesgan_work/roncador_wells/` | perfis, posições, marcadores e tabelas T-Z dos poços |
| `marcadores/`, `pocos_checkshots/`, `Tabelas/` | marcadores, checkshots e tabelas tempo-profundidade |
| `faciesgan_data/` | produtos leves: horizontes exportados, QC dos poços, visualizador completo, metadados |

Fora do GitHub, por tamanho: sísmica original (`__SEGY2`, 47 GB), projeto Petrel (23 GB) e os cubos e
SEG-Y finais (`faciesgan_data/cubes`, `segy`, `segy_twt`, ~33 GB).
