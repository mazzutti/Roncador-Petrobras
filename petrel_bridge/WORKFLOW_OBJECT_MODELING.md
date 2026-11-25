# Workflow de Object modeling (lobos turbidíticos confinados) no Petrel 2023

O Object modeling não é exposto na API Ocean. Por isso ele roda a partir de um workflow que você
monta **uma única vez** na interface do Petrel. Depois disso, a ponte `RoncadorBridge` executa o
workflow N vezes, uma para cada semente, e exporta as realizações.

## Modelo deposicional adotado

Fonte: Paiva (2021), *Modelagem de física de rochas… reservatórios turbidíticos Maastrichtiano do
Campo de Roncador*, UFF, p. 15–17 e 95–102, que cita Guardado et al. (2000), Lopes (2004) e
Santos et al. (1999).

- **Tipo de reservatório:** os turbiditos da Fm. Carapebus são lobos confinados em calhas, ricos em
  areia e cascalho, associados a baixos halocinéticos. Não são canais sinuosos com diques.
- **Dimensões dos corpos tabulares:**

  | Parâmetro | Valor |
  |---|---|
  | Espessura | 10–140 m (complexos de lobos > 350 m) |
  | Largura | 1–12 km |
  | Comprimento | 3–20 km |
  | Net-to-gross | > 70% |

- **Três sequências:**
  - **inferior (retrogradacional):** lobos confinados de conglomerados e arenitos grossos,
    intercalados com folhelhos;
  - **média (retrogradacional):** conglomerados confinados na base, com lobos de areia amalgamados
    por cima, numa calha ampla e rasa;
  - **superior (progradacional):** lobos não confinados, intercalados com folhelhos.
- **Espessura bruta das zonas (Tabela 7, 11 poços):**

  | Zona | Espessura (m) |
  |---|---|
  | RO330A | 26–109 |
  | RO330B | 11–111 |
  | RO330C | 34–50 |
  | RO310 | 0,7–23 |
  | RO320 | 3–19 |

- **Testemunhos** (`Facies_Testemunhos_BLALTO`): pacotes de arenito amalgamado com P90 de 3–15 m e
  máximo de 8–20 m.
- **Orientação:** não há azimute medido. A dissertação descreve basculamento da bacia para leste e
  turbiditos nas porções distais a leste, o que sugere transporte de oeste para leste. Isso é uma
  **hipótese**. A falha NW–SE citada é estrutural, não deposicional.

## 0. Pré-requisitos (feitos pelo pipeline)

```
.venv\Scripts\python.exe -m faciesgan_export.s05_objects_prep
.venv\Scripts\python.exe petrel_bridge\run_petrel_qc.py --job faciesgan_work\objects\job_prepare.json
```

A ponte cria em `ProjetoPetrel\RoncadorPetrobras_FaciesGAN_Objects.pet`:

- Models ▸ **FaciesGAN** ▸ grid **FaciesGAN_StratBox**: grid "achatado" do intervalo
  Ksis → RO330sA_b (camadas 1–60) → Macaé (camadas 61–100), com células de 25 × 50 m.
  As camadas seguem a estratigrafia, então os lobos ficam horizontais.
- Propriedade discreta **FAC_objects** (template *Facies*) com as células dos poços já marcadas
  como *upscaled*:

  | código | corpo | origem nos poços (Ji-Fi) |
  |---|---|---|
  | 0 | fundo / não-reservatório | LNR (12), UNR (13) |
  | 1 | franja de lobo / heterolito | Shaly_sand (7) |
  | 2 | areia de lobo | Brine (8), Oil (9), Gas (10) |
  | 3 | base conglomerática do lobo | areia conglomerática (2) |

- Propriedades de tendência (0–1), vindas do modelo guiado pela sísmica:
  - **LobeSand_probability**: probabilidade de areia (códigos 2 e 3);
  - **Conglomerate_probability**: probabilidade de conglomerado.

O fluido não é modelado aqui. Na importação, a areia (códigos 2 e 3) vira "areia com HC" onde o Sw
modelado é menor que 0,5, e "areia com água" nos demais casos. Assim as 4 classes do FaciesGAN são
mantidas, e o código bruto do objeto também é salvo.

## 1. Abrir o projeto

Abra `ProjetoPetrel\RoncadorPetrobras_FaciesGAN_Objects.pet` no **Petrel 2023**, com uma licença que
inclua *Facies modeling* (`Petrel_FFaciesMod`).

## 2. Configurar o Facies modeling (Object modeling) uma vez

*Property modeling ▸ Facies modeling*, com a propriedade **FAC_objects** e o método
**Object modeling (stochastic)**:

- **Background facies:** código **0**.
- **Corpos geométricos.** A ordem importa: corpos mais abaixo na lista substituem os de cima.
  1. **Franja / heterolito (código 1):** corpo geométrico de forma elíptica em planta, largo e fino.
     - Largura: 2000 / 5000 / 12000 m
     - Razão comprimento/largura: 1,5 / 2 / 3
     - Espessura: 2 / 5 / 10 m
     - Fração: proporção dos poços (veja `faciesgan_work\objects\strat.json`, `well_proportions`)
  2. **Areia de lobo (código 2):** corpo elíptico tabular.
     - Largura: 1000 / 3000 / 8000 m
     - Comprimento: 3000 / 8000 / 20000 m
     - Espessura: 10 / 25 / 60 m
     - Fração: use a **tendência LobeSand_probability**. Sem tendência, use o valor dos poços
       (NTG > 70% nas zonas RO330).
  3. **Base conglomerática (código 3):** corpo elíptico menor e fino, que substitui a base dos
     lobos.
     - Largura: 500 / 1500 / 3000 m
     - Comprimento: 1000 / 4000 / 8000 m
     - Espessura: 2 / 5 / 15 m
     - Fração: use a **tendência Conglomerate_probability**. Ela concentra o conglomerado na parte
       inferior do intervalo, acima do Macaé, a W/SW e a NW, como nas seções de inversão.
- **Orientação** (todos os corpos), baseada na hipótese de transporte de oeste para leste:
  azimute 60 / 90 / 120° (eixo maior aproximadamente E–W). Ajuste se você tiver mapas de
  paleocorrente ou de amplitude do RO330.
- **Condicionamento:** mantenha **Use well data** ligado (as células upscaladas da ponte).

Rode uma vez com **Run** e confira numa janela 3D ou numa interseção. Os lobos devem ser corpos
contínuos de quilômetros, com a base conglomerática concentrada embaixo.

## 3. Criar o workflow

*Workflow editor* ▸ novo workflow com o nome exato **`FaciesGAN_ObjectModeling`**:

1. Em *Variables*, crie:
   - variável de referência **`$facies`**, apontando para `FAC_objects`;
   - variável numérica **`$seed`** (valor inicial 1).
2. Arraste o processo **Facies modeling** para o workflow e copie a configuração do passo 2
   (*Get settings from process* ou equivalente).
3. No passo do workflow, troque a propriedade por **`$facies`** e o *Seed* por **`$seed`**.
4. Salve o projeto e feche o Petrel.

## 4. Rodar as realizações pela ponte

```
.venv\Scripts\python.exe -m faciesgan_export.s06_objects_import --make-job --seeds 1-10
.venv\Scripts\python.exe petrel_bridge\run_petrel_qc.py --job faciesgan_work\objects\job_run.json
.venv\Scripts\python.exe -m faciesgan_export.s06_objects_import --import --main 1
```

Saídas em `faciesgan_data\facies\realizations\seed<N>\`:

| arquivo | conteúdo |
|---|---|
| `facies_images.npz` | imagens RGB no formato do FaciesGAN |
| `facies4.npz` | 4 classes do FaciesGAN |
| `facies_objects.npz` | códigos brutos dos objetos (0–3; 255 = fora do intervalo modelado) |

`--main 1` promove a realização 1 a fácies principal (`facies/facies_images.npz`, `facies4.npz`,
`cubes/fac4.npy`).

## Remover a ponte do Petrel

```
.venv\Scripts\python.exe petrel_bridge\run_petrel_qc.py --undeploy
```

Isso remove o plugin do `PluginManagerSettings.xml`. O backup original fica em
`PluginManagerSettings.xml.bak_roncador`.
