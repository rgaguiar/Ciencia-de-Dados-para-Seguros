# Ciência de Dados e Machine Learning para Seguros

Curso **em construção**, da estatística à produção (MLOps), com exemplos aplicados ao mercado de seguros: precificação, risco, sinistros e uso de IA generativa. O material é em português e usa **dados sintéticos** gerados no próprio código.

**Autor:** Rafael Aguiar · [LinkedIn](https://www.linkedin.com/in/rgaguiar/) · [Portfólio](https://rgaguiar.github.io)

## Status

Fase 1 em andamento: **3 de 19 módulos** com conteúdo publicado. A grade completa está em [`grade_ciencia_dados_seguros.pdf`](grade_ciencia_dados_seguros.pdf).

| Fase | Módulo | Situação |
|---|---|---|
| 1 · Fundamentos | 00 · Nivelamento: [Python para análise](modulos/fase_01_fundamentos/modulo_00_nivelamento/modulo_00_01_python_para_analise.md) e [estatística descritiva](modulos/fase_01_fundamentos/modulo_00_nivelamento/modulo_00_02_estatistica_descritiva.md) | ✅ itens 01 e 02 publicados |
| 1 · Fundamentos | 01 · [Análise exploratória (EDA)](modulos/fase_01_fundamentos/modulo_01_eda/modulo_01_eda.md) | ✅ publicado |
| 2 · Modelagem estatística | 02 GLM · 03 Contagem · 04 Sobrevivência · 05 Bayesiana | ⏳ planejado |
| 3 · Machine Learning | 06 Fundamentos · 07 Ensemble · 08 Frequência e severidade · 09 Fraude | ⏳ planejado |
| 4 · Tópicos avançados | 10 Causal · 11 Precificação · 12 Recomendação · 13 Geoespacial · 14 Deep learning | ⏳ planejado |
| 5 · IA generativa | 15 NLP · 16 LLMs | ⏳ planejado |
| 6 · Produção e MLOps | 17 Explicabilidade · 18 MLOps | ⏳ planejado |

Notebooks práticos: [`notebooks/fase01-00-01`](notebooks/fase01-00-01). Os demais serão adicionados conforme cada módulo for publicado.

## Estrutura do repositório

```
modulos/     # texto de cada módulo, organizado por fase
notebooks/   # notebooks práticos
src/         # código reutilizável (a definir)
dados/       # gerado localmente: os dados são sintéticos e não são versionados
```

## Como usar

```bash
git clone https://github.com/rgaguiar/Ciencia-de-Dados-para-Seguros.git
cd Ciencia-de-Dados-para-Seguros
uv sync
```

Depois abra os notebooks em `notebooks/` com Jupyter ou VS Code.

## Licença

Ainda não definida.
