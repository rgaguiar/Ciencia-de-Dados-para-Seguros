# Ciência de Dados e Machine Learning para Seguros

Curso aberto em 6 fases, da estatística à produção (MLOps), com exemplos aplicados ao mercado de seguros: precificação, risco, sinistros e uso de IA generativa.

**Autor:** Rafael Aguiar · [LinkedIn](https://www.linkedin.com/in/rafael-g-aguiar-1b513ab6)

## Fases

| Fase | Tema | Pasta |
|---|---|---|
| 1 | Fundamentos | [`modulos/fase_01_fundamentos`](modulos/fase_01_fundamentos) |
| 2 | Modelagem estatística | [`modulos/fase_02_modelagem_estatistica`](modulos/fase_02_modelagem_estatistica) |
| 3 | Machine Learning | [`modulos/fase_03_machine_learning`](modulos/fase_03_machine_learning) |
| 4 | Tópicos avançados | [`modulos/fase_04_topicos_avancados`](modulos/fase_04_topicos_avancados) |
| 5 | IA generativa | [`modulos/fase_05_ia_generativa`](modulos/fase_05_ia_generativa) |
| 6 | Produção e MLOps | [`modulos/fase_06_producao_mlops`](modulos/fase_06_producao_mlops) |

A grade completa está em [`grade_ciencia_dados_seguros.pdf`](grade_ciencia_dados_seguros.pdf).

## Estrutura do repositório

```
modulos/     # material de cada fase
notebooks/   # notebooks práticos (fase 1 disponível; demais em construção)
src/         # código reutilizável
dados/       # dados brutos (raw) e tratados (processed)
```

## Como usar

```bash
git clone https://github.com/rgaguiar/Ciencia-de-Dados-para-Seguros.git
cd Ciencia-de-Dados-para-Seguros
uv sync
```

Depois abra os notebooks em `notebooks/` com Jupyter ou VS Code.
