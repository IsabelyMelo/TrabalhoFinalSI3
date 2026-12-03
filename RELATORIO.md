# Relatório: IA que dirige um carro com NEAT

Trabalho Final de Sistemas Inteligentes 3.

**Integrantes:**

- Caio Cezar Dias
- Geraldo Luis Rezende Junior
- Isabely Toledo de Melo
- Rafael Batista Alves
- Thaíssa Fernandes Silva

## 1. Objetivo

Fazer uma Inteligência Artificial aprender a dirigir o carro do jogo fornecido
até completar uma volta na pista, sem ninguém controlar pelas setas do teclado.

## 2. Abordagem escolhida

Usamos a **abordagem 3 do enunciado: NEAT (NeuroEvolution of Augmenting
Topologies)**, com a biblioteca recomendada, **neat-python**.

Como no algoritmo genético comum, não é preciso fornecer exemplos de direção:
várias redes dirigem ao mesmo tempo e as que vão mais longe se reproduzem. A
diferença do NEAT é que ele evolui os **pesos** e também a **estrutura** da rede.
As redes começam pequenas, só com as entradas ligadas às saídas, e as mutações
podem criar ou remover neurônios e conexões. Para proteger as inovações, o NEAT
separa os genomas parecidos em **espécies**, e cada genoma compete principalmente
com os da sua própria espécie.

## 3. Organização do código

| Arquivo | Responsabilidade |
|---|---|
| `main.py` | jogo (classe `Car` do script original), avaliação dos genomas a cada geração e modo de demonstração |
| `config-feedforward.txt` | parâmetros do NEAT, todos comentados |

A estrutura do `Jogo.py` original foi mantida: a classe `Car`, a população de
carros e o `while True` que define o tempo de cada geração. A parte que lia as
setas do teclado foi removida, e no lugar dela cada carro é dirigido pela rede
gerada a partir do seu genoma (função `dirigir`). O laço `while gen < genmax` do
original foi trocado por `populacao.run(...)`, que chama a nossa função de
avaliação uma vez por geração.

## 4. Entradas e saídas da rede

- **Entradas (5):** os valores de `car.get_data()`, as distâncias dos radares a
  -90°, -45°, 0°, 45° e 90°. Cada valor vai de 0 a 10 e é dividido por 10 para
  ficar entre 0 e 1.
- **Saída 1, giro (tanh, entre -1 e 1):** vira `car.angle += giro * 10`, ou seja,
  até 10 graus por quadro para cada lado.
- **Saída 2, aceleração (tanh, entre -1 e 1):** é convertida em
  `car.speed` entre 6 e 20 pixels por quadro.

## 5. Configuração do NEAT (`config-feedforward.txt`)

| Parâmetro | Valor | Significado |
|---|---|---|
| `pop_size` | 30 | carros (genomas) por geração |
| `num_inputs` / `num_outputs` | 5 / 2 | sensores / giro e aceleração |
| `initial_connection` | `full_direct` | a rede inicial liga as 5 entradas direto às 2 saídas (10 conexões) |
| `activation_default` | `tanh` | função de ativação dos neurônios |
| `weight_mutate_rate` / `bias_mutate_rate` | 0,8 / 0,7 | chance de mutar pesos e vieses |
| `conn_add_prob` / `conn_delete_prob` | 0,5 / 0,5 | chance de criar ou remover uma conexão |
| `node_add_prob` / `node_delete_prob` | 0,2 / 0,2 | chance de criar ou remover um neurônio oculto |
| `compatibility_threshold` | 1,5 | distância genética máxima para dois genomas serem da mesma espécie |
| `max_stagnation` | 20 | espécie que não melhora em 20 gerações é eliminada |
| `elitism` | 2 | os 2 melhores de cada espécie passam intactos |
| `survival_threshold` | 0,2 | só os 20% melhores de cada espécie se reproduzem |
| `no_fitness_termination` | `True` | roda todas as gerações pedidas, mesmo depois da primeira volta, para continuar melhorando o tempo |

O `compatibility_threshold` começou em 3,0, mas com esse valor a população
inteira ficava em **uma única espécie**, e a especiação, que é o diferencial do
NEAT, não acontecia. Com 1,5, o treino formou de 5 a 8 espécies e a aptidão
média da população cresceu de forma mais consistente.

## 6. Recompensa: aptidão (`car.get_reward()`)

O valor de `car.get_reward()` vira o `genome.fitness`, a aptidão que o NEAT usa
para escolher quem se reproduz.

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

## 7. Laço de treino (`treinar` e `Treino.avaliar_genomas` em `main.py`)

1. `neat.Population(config, seed=...)` cria 30 genomas aleatórios. A semente
   permite repetir o mesmo treino.
2. A cada geração o NEAT chama `avaliar_genomas`, que:
   - cria uma rede com `neat.nn.FeedForwardNetwork.create(genome, config)` e um
     carro para cada genoma;
   - a cada quadro, para cada carro ainda na pista, chama `dirigir`: lê os
     sensores, chama `rede.activate(...)` e define `car.angle` e `car.speed`.
     Depois `car.update` movimenta o carro e verifica a colisão;
   - elimina o carro que **bate na borda branca**, que **anda mais de 10° para
     trás** ou que **fica 60 quadros sem avançar**. O carro também para de
     correr quando completa as **2 voltas** da prova. Exigir 2 voltas garante que
     a rede também sabe passar pela linha de chegada e continuar, e não só sair
     da largada;
   - termina a geração quando nenhum carro está mais correndo, ou depois de 2000
     quadros;
   - grava `genome.fitness = car.get_reward()` em cada genoma;
   - se o melhor genoma da geração superou o melhor já visto, salva-o em
     `modelos/melhor_genoma.pkl` e desenha o seu percurso em
     `resultados/trajetoria_melhor.png`.
3. O NEAT forma as espécies, seleciona, cruza e muta os genomas (pesos e
   estrutura) e gera a população seguinte.

No modo `--demo`, o melhor genoma salvo é carregado e a rede dirige sozinha sem
limite de voltas, com o contador de voltas aparecendo na tela.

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

| Geração | Melhor recompensa | Recompensa média | Fizeram 1 volta | Fizeram as 2 voltas | Tempo das 2 voltas (melhor da geração) | Espécies |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15,4 | 9,7 | 0/30 | 0/30 | – | 1 |
| 2 | 881,2 | 91,6 | 3/30 | 2/30 | 401 quadros | 2 |
| 5 | 883,9 | 354,5 | 12/30 | 11/30 | 379 quadros | 3 |
| 8 | 883,9 | 461,7 | 16/30 | 16/30 | 379 quadros | 6 |
| 14 | 884,4 | 419,8 | 14/30 | 14/30 | 370 quadros | 7 |
| 19 | 884,5 | 416,0 | 14/30 | 14/30 | 376 quadros | 7 |
| 27 | 884,5 | 537,0 | 19/30 | 18/30 | 376 quadros | 6 |
| 30 | 884,5 | 568,2 | 20/30 | 19/30 | 376 quadros | 5 |

O que os números mostram:

- na 1ª geração, com redes aleatórias, nenhum carro passou de 5% da volta;
- **a volta completa veio na 2ª geração**, e 2 carros já fizeram as 2 voltas da prova;
- a **recompensa média** subiu de 9,7 para 568,2, e os carros que completam a
  prova passaram de 0 para 19 de 30, ou seja, a população inteira aprendeu a dirigir;
- o **tempo das 2 voltas** caiu de 401 para cerca de 370 a 376 quadros;
- a população se dividiu em até **8 espécies**, que competiram entre si.

### A rede final

O melhor genoma, salvo na geração 19, ficou **menor** do que a rede inicial: o
NEAT não adicionou nenhum neurônio oculto e cortou as conexões do sensor
frontal (0°), ficando com **8 das 10 conexões iniciais**. Para essa pista, olhar
para os lados basta, e a evolução da estrutura removeu o que não ajudava.

| Entrada | Peso para o giro | Peso para a aceleração |
|---|---:|---:|
| sensor -90° (direita) | 0,05 | 0,57 |
| sensor -45° (frente-direita) | -2,78 | 2,90 |
| sensor 0° (frente) | conexão removida | conexão removida |
| sensor 45° (frente-esquerda) | 1,18 | 0,50 |
| sensor 90° (esquerda) | 2,52 | -0,26 |

Os pesos fazem sentido: espaço livre à direita gera giro negativo (vira para a
direita) e espaço livre à esquerda gera giro positivo (vira para a esquerda), ou
seja, o carro vira para onde há mais pista. Ter pista livre à frente-direita
também faz o carro acelerar.

Percurso do melhor genoma (2 voltas, em vermelho). O carro aprendeu a andar
pelo lado de dentro da pista, que é o caminho mais curto:

![Percurso da melhor rede](resultados/trajetoria_melhor.png)

Para checar se a rede não tinha decorado só as 2 voltas, o melhor genoma salvo
foi deixado dirigindo por 5000 quadros: ele completou **26 voltas seguidas sem
bater**, com a primeira volta em 188 quadros (cerca de 3,1 segundos a 60 FPS).

## 9. Como executar

```
setup.bat                 cria o venv e instala neat-python, numpy e pygame-ce
executar.bat              treina com a tela aberta e depois mostra a melhor rede
executar.bat --demo       só mostra a rede já treinada dando voltas
executar.bat --sem-tela   treina sem desenhar (mais rápido)
```

## 10. Conclusão

Com o NEAT, a IA aprendeu a completar a volta já na 2ª geração, sem nenhum
exemplo de direção, e nas gerações seguintes melhorou o tempo e espalhou esse
comportamento pela população. Um resultado interessante foi a própria estrutura
da rede evoluir para algo **mais simples** que a inicial, descartando o sensor
frontal. As decisões que mais pesaram foram:

- a **recompensa por progresso na pista** no lugar da distância bruta, que acabou
  com os carros andando em círculos;
- a **eliminação de carros parados ou andando para trás**, que deixou cada
  geração mais curta;
- o **ajuste do limiar de compatibilidade**, que fez a especiação acontecer.
