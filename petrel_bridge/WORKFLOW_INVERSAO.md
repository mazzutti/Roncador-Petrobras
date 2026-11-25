# Inversão sísmica simultânea no Petrel 2023 (AI e Vp/Vs)

Guia para preparar, uma única vez na interface do Petrel, o caso de inversão que a ponte
(RoncadorBridge) passa a executar e exportar automaticamente.

## O que já vem pronto (gerado por `s09_inversion_prep.py` + ponte)

Projeto: `ProjetoPetrel/RoncadorPetrobras_FaciesGAN_Inversion.pet`
Coleção sísmica **FaciesGAN_Inversion** (domínio tempo, 2 ms, inlines/crosslines de 2 em 2,
janela de ~100 ms acima do Ksis até ~100 ms abaixo do Macaé):

| Cubo | Conteúdo |
|---|---|
| `FaciesGAN_NEAR_11deg` | pilha near (ângulo médio nominal 11°) |
| `FaciesGAN_MID_22deg` | pilha mid (22°) |
| `FaciesGAN_FAR_33deg` | pilha far (33°) |
| `FaciesGAN_LFM_AI` | modelo de baixa frequência de impedância P (km/s·g/cm³), passa-baixa ~8 Hz |
| `FaciesGAN_LFM_VPVS` | modelo de baixa frequência de Vp/Vs |
| `FaciesGAN_LFM_RHO` | modelo de baixa frequência de densidade (g/cm³) |

Os 23 poços do projeto original (com VP, VS, RHO e as curvas tempo-profundidade) já estão no projeto.
Os ângulos 11/22/33° vêm dos nomes dos arquivos (NEAR11, MID22, FAR33). Se houver a faixa real de
ângulos de cada pilha, use-a no lugar.

## Licença

Abra o Petrel com um perfil de licença que inclua **Quantitative Interpretation** (`Petrel_FQI`) e a
inversão sísmica (`OCEAN_SLB_SEISINV`). Os dois estão disponíveis no servidor 55552@pinhead.inf.ufsc.br.

## Passos na interface

Os nomes de menus e abas podem variar um pouco entre versões.

0. **Informações da dissertação de Paiva (2021, UFF), mesmo bloco alto de Roncador:**
   - Banda útil da sísmica: passa-banda 0–6–75–125 Hz. Abaixo de ~6 Hz quem fornece a informação é o
     modelo de baixa frequência (o LFM está filtrado em ~6 Hz).
   - A sísmica **não é de fase zero**: a ondícula extraída tem fase de cerca de −12° (atraso de −24 ms)
     no 1-RJS-513 e de −79° (−4 ms) no 9-RO-30. Estime fase e atraso; não force fase zero.
   - Ângulo médio do fullstack: 17°. O maior contraste de impedância elástica aparece em ~30° (far).
   - Fluidos (Batzle & Wang, 62 °C, 4565 psi, 90.000 ppm, GOR 75, API 18): água 1,058 g/cm³ e
     1,64 km/s; óleo 0,828 g/cm³ e 1,278 km/s; gás 0,244 g/cm³ e 0,604 km/s.
   - Poços com arrombamento (cáliper) no RO330B, com Vp/Vs suspeitos: 9-RO-04, 9-RO-20 e 9-RO-23.
     Evite usá-los na estimativa das ondículas.
1. **Ondículas (uma por pilha).** Em *Geophysics*, use a estimativa de ondícula (extração estatística, ou
   pelo poço com *Seismic well tie*) para cada pilha, em uma janela no intervalo Ksis–Macaé. Nomeie como
   `W_NEAR`, `W_MID` e `W_FAR`. Use poços com boa amarração, por exemplo RO_101D, RO_082, RO_45D,
   RO_59D e RO_64D (correlação de 0,6 a 0,86 no sintético).
2. **Caso de inversão simultânea.** Crie um caso, por exemplo `FaciesGAN_SI`:
   - Entradas: as três pilhas, cada uma com seu ângulo (11°, 22°, 33°) e sua ondícula.
   - Modelo inicial / baixa frequência: `FaciesGAN_LFM_AI`, `FaciesGAN_LFM_VPVS` e `FaciesGAN_LFM_RHO`
     (ou as propriedades equivalentes que o caso pedir: Zp, Vp/Vs ou Zs, densidade).
   - Saídas: **impedância P (AI)**, **Vp/Vs** (ou impedância S) e densidade, com os nomes `SI_AI`,
     `SI_VPVS` e `SI_RHO`.
   - Rode uma vez numa área pequena para conferir o resultado nos poços.
3. **Workflow.** No *Workflow editor*, crie o workflow **`FaciesGAN_Inversion`** com a workstep
   **Run simultaneous inversion case** apontando para `FaciesGAN_SI`. Salve o projeto.
4. Avise. A ponte executa o workflow (`run_workflow`), exporta `SI_AI` e `SI_VPVS` (e `SI_RHO`) e o
   Python faz a classificação Bayesiana das fácies no espaço das impedâncias.

## Depois da inversão (automático)

- `s10`: importa os cubos invertidos para a grade de modelagem.
- QC nos poços: compara AI e Vp/Vs invertidos com os perfis.
- Classificação Bayesiana: densidades de probabilidade de cada fácies Ji-Fi no espaço (AI, Vp/Vs)
  estimadas nos poços, com probabilidade a priori por zona. Também é testado o uso de AI e Vp/Vs como
  atributos extras no classificador atual.
- Validação em poço cego, comparada com a rodada atual.
