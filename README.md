# TrabalhoFinalSI3

Trabalho final de Sistemas Inteligentes 3: uma IA que aprende a dirigir um carro
em uma pista usando **rede neural (MLP) + algoritmo genético**, ambos
implementados do zero com NumPy (sem DEAP, NEAT-Python ou outras bibliotecas de IA).

![Percurso da melhor rede](resultados/trajetoria_melhor.png)

## Como rodar (Windows)

1. `setup.bat` cria o ambiente virtual `venv`, define a política de execução do
   PowerShell como `RemoteSigned` (pedindo administrador só se ainda não estiver
   definida), ativa o `venv` e instala as dependências do `requirements.txt`.
2. `executar.bat` ativa o `venv` e roda o `main.py`.

O `main.py` aceita algumas opções, que também podem ser passadas ao `executar.bat`:

| Comando | O que faz |
|---|---|
| `executar.bat` | treina com a tela aberta e, no fim, mostra a melhor rede dirigindo |
| `executar.bat --demo` | só mostra a rede já treinada (`modelos/melhor_rede.npz`) dando voltas |
| `executar.bat --sem-tela` | treina sem desenhar a tela (bem mais rápido) |
| `executar.bat --geracoes 50` | muda o número de gerações (padrão: 30) |
| `executar.bat --semente 1` | fixa a semente aleatória para repetir um treino |

`ESC` fecha o jogo.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `main.py` | jogo (classe `Car` do script original) e laço de treino e demonstração |
| `rede_neural.py` | MLP 5 → 8 → 2 em NumPy, com conversão rede ↔ genoma |
| `algoritmo_genetico.py` | elitismo, seleção por torneio, cruzamento uniforme e mutação gaussiana |
| `assets/` | sprite do carro e mapa da pista |
| `modelos/melhor_rede.npz` | pesos da melhor rede treinada |
| `resultados/` | histórico do treino (CSV) e imagem do percurso da melhor rede |
| `RELATORIO.md` | relatório explicando o script e mostrando o resultado |

O jogo usa `pygame-ce`, a versão mantida do pygame com a mesma API
(`import pygame`), porque o pygame original ainda não tem instalador para as
versões mais novas do Python.
