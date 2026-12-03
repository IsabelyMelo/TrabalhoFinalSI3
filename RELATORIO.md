# Relatório: IA que dirige um carro com Rede Neural + Algoritmo Genético

Trabalho Final de Sistemas Inteligentes 3.

**Integrantes:**

- Caio Cezar Dias
- _(preencher)_
- _(preencher)_
- _(preencher)_
- _(preencher)_

## 1. Objetivo

Fazer uma Inteligência Artificial aprender a dirigir o carro do jogo fornecido
até completar uma volta na pista, sem ninguém controlar pelas setas do teclado.

## 2. Abordagem escolhida

Entre as três opções do enunciado, escolhemos a **opção 2: rede neural com
algoritmo genético (GA)**. Com ela não é preciso coletar exemplos de direção: as
redes que dirigem melhor sobrevivem e geram as redes da geração seguinte.

Para ganhar os pontos extras, **nada foi feito com biblioteca pronta de IA**:
a rede neural e o algoritmo genético foram escritos do zero com NumPy. O
`pygame` só desenha o jogo, como no script original.

## 3. Organização do código

| Arquivo | Responsabilidade |
|---|---|
| `main.py` | jogo (classe `Car` do script original), laço de treino por gerações e modo de demonstração |
| `rede_neural.py` | classe `RedeNeural`: MLP, conversão para genoma e salvamento |
| `algoritmo_genetico.py` | classe `AlgoritmoGenetico`: elitismo, torneio, cruzamento e mutação |

A estrutura do `Jogo.py` original foi mantida: a classe `Car`, o laço
`while gen < genmax` das gerações e o `while True` que define o tempo de cada
geração. A parte que lia as setas do teclado foi removida, e no lugar dela cada
carro passou a ser dirigido pela sua própria rede neural (função `dirigir`).

## 4. A rede neural (`rede_neural.py`)

É uma MLP (rede feedforward) com três camadas:

```
5 entradas (sensores)  ->  8 neurônios ocultos (tanh)  ->  2 saídas
```

- **Entradas:** os 5 valores de `car.get_data()`, as distâncias dos radares a
  -90°, -45°, 0°, 45° e 90°. Cada valor vai de 0 a 10 e é dividido por 10 para
  ficar entre 0 e 1.
- **Saída 1, giro (tanh, entre -1 e 1):** vira `car.angle += giro * 10`, ou seja,
  até 10 graus por quadro para cada lado.
- **Saída 2, aceleração (sigmoide, entre 0 e 1):** vira
  `car.speed = 6 + aceleracao * 14`, uma velocidade entre 6 e 20 pixels por quadro.

A rede tem 5·8 + 8 + 8·2 + 2 = **66 parâmetros** (pesos e vieses). Ela não é
treinada por retropropagação. Os métodos `get_genoma()` e `set_genoma()`
transformam todos os parâmetros em um vetor de 66 números (o "DNA" da rede) e
fazem o caminho inverso, e é esse vetor que o algoritmo genético evolui.

## 5. O algoritmo genético (`algoritmo_genetico.py`)

Cada geração tem **30 carros**, cada um com uma rede diferente. Quando a geração
termina, a função `nova_geracao` monta a população seguinte assim:

1. **Elitismo:** as 3 redes com maior recompensa passam intactas, então a melhor
   solução nunca se perde.
2. **Seleção por torneio:** sorteiam-se 3 redes e a melhor delas vira o pai.
   O mesmo é feito para escolher a mãe.
3. **Cruzamento uniforme:** cada um dos 66 genes do filho vem do pai ou da mãe,
   com 50% de chance para cada.
4. **Mutação gaussiana:** cada gene tem 10% de chance de receber um ruído
   aleatório (distribuição normal com desvio 0,3), o que permite descobrir
   comportamentos novos.

## 6. Recompensa (`car.get_reward()`)

O script original tinha o comentário "talvez mudar?" na recompensa, que era a
distância percorrida. Ela foi mudada porque premiava um carro andando em círculo
no mesmo lugar, que acumula distância sem sair do lugar.

A nova recompensa mede **quanto o carro avançou na pista**. Para cada quadro,
calcula-se o ângulo do carro em relação ao centro da pista (`atan2`) e soma-se
quanto esse ângulo andou no sentido da corrida. 360 graus correspondem a uma
volta completa. Assim:

- andar em círculo ou para trás não aumenta a recompensa;
- quem completa as 2 voltas da prova ganha um bônus de `(2000 - quadros gastos) / 10`,
  então, entre os carros que terminam, o mais rápido ganha.

## 7. Laço de treino (`treinar` em `main.py`)

Em cada geração:

1. As redes são criadas a partir dos genomas, e cada uma ganha um carro novo na
   largada.
2. A cada quadro, para cada carro ainda na pista, `dirigir` lê os sensores,
   consulta a rede e define `car.angle` e `car.speed`. Depois `car.update`
   movimenta o carro e verifica a colisão.
3. O carro é eliminado se **bater na borda branca**, se **andar mais de 10°
   para trás** ou se **ficar 60 quadros sem avançar**. Ele também para de correr
   quando completa as **2 voltas** da prova. Exigir 2 voltas garante que a rede
   também sabe passar pela linha de chegada e continuar, e não só sair da
   largada.
4. A geração termina quando nenhum carro está mais correndo, ou depois de 2000
   quadros.
5. As recompensas são calculadas. Se a melhor rede da geração superou a melhor
   já vista, ela é salva em `modelos/melhor_rede.npz`, e o desenho do seu
   percurso vai para `resultados/trajetoria_melhor.png`.
6. O algoritmo genético gera a população seguinte.

No modo `--demo`, a melhor rede salva é carregada e dirige sozinha sem limite de
voltas, com o contador de voltas aparecendo na tela.

### Pequenas correções no script original

- Na atualização da posição Y o original limitava pelo `WIDTH`; o correto é o `HEIGHT`.
- `check_radar` calculava seno e cosseno a cada pixel do raio. Agora o cálculo é
  feito uma vez por raio, o que deixou a simulação mais rápida, e o raio também
  para na borda da imagem.
- A tela é reduzida automaticamente em monitores menores que 1920x1080. A
  simulação continua em 1920x1080 e só a exibição muda de tamanho.

## 8. Resultado

Treino com `python main.py --sem-tela --semente 1` (30 gerações, 30 carros).
O histórico completo está em `resultados/historico_treino.csv` e
`resultados/log_treino.txt`.

| Geração | Melhor recompensa | Recompensa média | Fizeram 1 volta | Fizeram as 2 voltas | Tempo das 2 voltas (melhor) |
|---:|---:|---:|---:|---:|---:|
| 1 | 859,5 | 140,9 | 4/30 | 4/30 | 610 quadros |
| 2 | 866,5 | 224,2 | 7/30 | 7/30 | 536 quadros |
| 5 | 868,6 | 414,5 | 14/30 | 14/30 | 532 quadros |
| 6 | 874,7 | 398,9 | 13/30 | 12/30 | 466 quadros |
| 9 | 877,7 | 590,3 | 20/30 | 20/30 | 448 quadros |
| 14 | 880,3 | 733,6 | 25/30 | 25/30 | 411 quadros |
| 19 | 882,2 | 621,5 | 21/30 | 21/30 | 395 quadros |
| 22 | 883,1 | 823,8 | 28/30 | 28/30 | 392 quadros |
| 27 | 884,4 | 738,6 | 25/30 | 25/30 | 385 quadros |
| 30 | 884,4 | 738,8 | 25/30 | 25/30 | 385 quadros |

**A volta completa já aconteceu na 1ª geração**: das 30 redes aleatórias, 4
conseguiram dar as 2 voltas. A pista é um circuito fechado sem cruzamentos, e
"desviar da parede que está mais perto" já basta para segui-la. A evolução
aparece nas outras colunas:

- a **recompensa média** subiu de 140,9 para cerca de 740, porque a população
  inteira aprendeu a dirigir, e não só alguns carros sortudos;
- os carros que completam a prova passaram de **4/30 para 25 a 28/30**;
- o **tempo da melhor rede nas 2 voltas** caiu de 610 para **385 quadros** (37%
  mais rápido), porque o algoritmo passou a premiar velocidade e trajetórias mais
  curtas.

Percurso da melhor rede (2 voltas, em vermelho):

![Percurso da melhor rede](resultados/trajetoria_melhor.png)

Para checar se a rede não tinha decorado só as 2 voltas, a melhor rede salva foi
deixada dirigindo por 5000 quadros: ela completou **26 voltas seguidas sem
bater**, com a primeira volta em 193 quadros (cerca de 3,2 segundos a 60 FPS).

## 9. Como executar

```
setup.bat                 cria o venv e instala numpy e pygame-ce
executar.bat              treina com a tela aberta e depois mostra a melhor rede
executar.bat --demo       só mostra a rede já treinada dando voltas
executar.bat --sem-tela   treina sem desenhar (mais rápido)
```

## 10. Conclusão

Uma rede pequena, com 66 parâmetros e evoluída só por seleção natural, sem
nenhum exemplo de direção, aprendeu a completar a volta e depois a fazer isso
cada vez mais rápido. As decisões mais importantes foram a **recompensa por
progresso na pista** no lugar da distância bruta, que acabou com o carro andando
em círculos, e a **eliminação de carros parados ou andando para trás**, que
deixou cada geração bem mais curta.
