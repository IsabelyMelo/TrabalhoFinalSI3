"""
Trabalho Final - Sistemas Inteligentes 3

IA que aprende a dirigir um carro em uma pista usando uma rede neural (MLP)
cujos pesos são evoluídos por um algoritmo genético. Rede e algoritmo genético
foram implementados do zero com NumPy, sem bibliotecas prontas de IA.

Uso:
    python main.py              treina com a tela aberta e depois mostra a melhor rede dirigindo
    python main.py --sem-tela   treina sem desenhar (bem mais rápido)
    python main.py --demo       só mostra a melhor rede já treinada dirigindo
"""

import argparse
import csv
import math
import os
import sys

import numpy as np

from algoritmo_genetico import AlgoritmoGenetico
from rede_neural import RedeNeural

PASTA = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_MODELO = os.path.join(PASTA, "modelos", "melhor_rede.npz")
PASTA_RESULTADOS = os.path.join(PASTA, "resultados")

# --------------------------------------------------------------------------
# Configurações da IA
# --------------------------------------------------------------------------
CAMADAS = (5, 8, 2)        # 5 sensores -> 8 neurônios ocultos -> giro e aceleração
POPULACAO = 30             # carros (redes) por geração
GIRO_MAXIMO = 10           # graus que o carro pode girar por quadro
VELOCIDADE_MINIMA = 6      # pixels por quadro
VELOCIDADE_MAXIMA = 20
VOLTAS_OBJETIVO = 2        # voltas que o carro precisa completar para terminar a prova
TEMPO_MAXIMO = 2000        # quadros que uma geração pode durar
JANELA_ESTAGNACAO = 60     # quadros sem avançar na pista até o carro ser eliminado

# Centro aproximado da pista. O progresso do carro é medido pelo ângulo que ele
# percorre em volta desse ponto: 360 graus = uma volta completa.
CENTRO_PISTA = (960, 540)


class Car:

    def __init__(self):
        # Carregar o sprite do carro e rotacioná-lo
        self.sprite = pygame.image.load(os.path.join(PASTA, "assets", "car.png")).convert() # Convert acelera muito o processamento
        self.sprite = pygame.transform.scale(self.sprite, (CAR_SIZE_X, CAR_SIZE_Y))
        self.rotated_sprite = self.sprite

        self.position = [830, 920] # Posição inicial
        self.angle = 0
        self.speed = 0
        self.oldPosition = [820, 910]

        self.speed_set = False # Flag para velocidade padrão posteriormente

        self.center = [self.position[0] + CAR_SIZE_X / 2, self.position[1] + CAR_SIZE_Y / 2] # Calcular o centro

        self.radars = [] # Lista para sensores / radares
        self.drawing_radars = [] # Radares a serem desenhados

        self.alive = True # Booleano para verificar se o carro colidiu

        self.distance = 0 # Distância percorrida
        self.time = 0 # Tempo decorrido

        # Medição de progresso na pista (adicionado para a IA)
        self.angulo_pista = self.angulo_em_volta_do_centro()
        self.progresso = 0.0           # graus percorridos no sentido da corrida
        self.melhor_progresso = 0.0
        self.ultimo_avanco = 0         # quadro em que o carro avançou pela última vez
        self.voltas = 0
        self.tempo_volta = None        # quadros gastos na primeira volta
        self.tempo_final = None        # quadros gastos para completar VOLTAS_OBJETIVO voltas
        self.trajetoria = []           # centros por onde o carro passou

    def draw(self, screen):
        screen.blit(self.rotated_sprite, self.position) # Desenhar sprite
        self.draw_radar(screen) # OPCIONAL PARA SENSORES

    def draw_radar(self, screen):
        # Opcionalmente desenhar todos os sensores / radares
        for radar in self.radars:
            position = radar[0]
            pygame.draw.line(screen, (0, 255, 0), self.center, position, 1)
            pygame.draw.circle(screen, (0, 255, 0), position, 5)

    def check_collision(self, game_map):
        self.alive = True
        for point in self.corners:
            # Se qualquer canto tocar a cor da borda -> Colisão
            # Assume um formato retangular
            if game_map.get_at((int(point[0]), int(point[1]))) == BORDER_COLOR:
                self.alive = False
                break

    def check_radar(self, degree, game_map):
        # Direção do raio calculada uma vez só (antes era recalculada a cada pixel)
        cos = math.cos(math.radians(360 - (self.angle + degree)))
        sin = math.sin(math.radians(360 - (self.angle + degree)))
        length = 0
        x = int(self.center[0])
        y = int(self.center[1])

        # Enquanto não atingir a cor da borda e o comprimento < 300 (máximo) -> continuar avançando
        # (também para na borda da imagem, para não ler um pixel fora do mapa)
        while length < 300 and 0 <= x < WIDTH and 0 <= y < HEIGHT and not game_map.get_at((x, y)) == BORDER_COLOR:
            length = length + 1
            x = int(self.center[0] + cos * length)
            y = int(self.center[1] + sin * length)

        # Calcular distância até a borda e adicionar à lista de radares
        dist = int(math.sqrt(math.pow(x - self.center[0], 2) + math.pow(y - self.center[1], 2)))
        self.radars.append([(x, y), dist])

    def update(self, game_map):
        # Definir a velocidade para 20 na primeira vez
        # Apenas quando houver 4 nós de saída com velocidade para cima e para baixo
        if not self.speed_set:
            self.speed = 20
            self.speed_set = True

        # Obter sprite rotacionado e mover na direção X correta
        # Não permitir que o carro se aproxime menos de 20px da borda
        self.oldPosition[0]=self.position[0]
        self.rotated_sprite = self.rotate_center(self.sprite, self.angle)
        self.position[0] += math.cos(math.radians(360 - self.angle)) * self.speed
        self.position[0] = max(self.position[0], 20)
        self.position[0] = min(self.position[0], WIDTH - 120)

        # Aumentar a distância e o tempo
        self.distance += self.speed
        self.time += 1

        # Mesmo para a posição Y (o original usava WIDTH aqui; o certo é HEIGHT)
        self.oldPosition[1]=self.position[1]
        self.position[1] += math.sin(math.radians(360 - self.angle)) * self.speed
        self.position[1] = max(self.position[1], 20)
        self.position[1] = min(self.position[1], HEIGHT - 120)

        # Calcular novo centro
        self.center = [int(self.position[0]) + CAR_SIZE_X / 2, int(self.position[1]) + CAR_SIZE_Y / 2]
        self.trajetoria.append(tuple(self.center))

        # Calcular os quatro cantos
        # O comprimento é metade do lado
        length = 0.5 * CAR_SIZE_X
        left_top = [self.center[0] + math.cos(math.radians(360 - (self.angle + 30))) * length, self.center[1] + math.sin(math.radians(360 - (self.angle + 30))) * length]
        right_top = [self.center[0] + math.cos(math.radians(360 - (self.angle + 150))) * length, self.center[1] + math.sin(math.radians(360 - (self.angle + 150))) * length]
        left_bottom = [self.center[0] + math.cos(math.radians(360 - (self.angle + 210))) * length, self.center[1] + math.sin(math.radians(360 - (self.angle + 210))) * length]
        right_bottom = [self.center[0] + math.cos(math.radians(360 - (self.angle + 330))) * length, self.center[1] + math.sin(math.radians(360 - (self.angle + 330))) * length]
        self.corners = [left_top, right_top, left_bottom, right_bottom]

        # Verificar colisões e limpar radares
        self.check_collision(game_map)
        self.radars.clear()

        # De -90 a 120 com passo de 45 verificar radar
        for d in range(-90, 120, 45):
            self.check_radar(d, game_map)

        self.atualizar_progresso()

    def angulo_em_volta_do_centro(self):
        # Ângulo (em graus) do centro do carro em relação ao centro da pista
        return math.degrees(math.atan2(self.center[1] - CENTRO_PISTA[1], self.center[0] - CENTRO_PISTA[0]))

    def atualizar_progresso(self):
        # Quanto o carro andou em volta do centro da pista desde o último quadro.
        # No sentido da corrida (anti-horário na tela) o atan2 diminui, por isso o sinal negativo.
        angulo = self.angulo_em_volta_do_centro()
        delta = -(angulo - self.angulo_pista)
        delta = (delta + 180) % 360 - 180   # corrige a passagem de -180 para +180
        self.angulo_pista = angulo
        self.progresso += delta

        if self.progresso > self.melhor_progresso + 1:
            self.melhor_progresso = self.progresso
            self.ultimo_avanco = self.time

        # A cada 360 graus percorridos, uma volta completa
        if self.progresso >= 360 * (self.voltas + 1):
            self.voltas += 1
            if self.tempo_volta is None:
                self.tempo_volta = self.time
            if self.voltas == VOLTAS_OBJETIVO:
                self.tempo_final = self.time

    def terminou(self):
        # True quando o carro já completou as voltas da prova (para de ser simulado no treino)
        return self.tempo_final is not None

    def get_data(self):
        # Obter distâncias até a borda
        radars = self.radars
        return_values = [0, 0, 0, 0, 0]
        for i, radar in enumerate(radars):
            return_values[i] = int(radar[1] / 30)

        return return_values

    def is_alive(self):
        # Função básica de verificação de vida
        return self.alive

    def get_reward(self):
        # Calcular recompensa.
        # A recompensa original (distância percorrida) premiava carros andando em
        # círculo no mesmo lugar. Aqui ela é o quanto o carro avançou na pista
        # (em graus de volta) e, se terminou a prova, ganha um bônus por ter sido rápido.
        recompensa = max(self.melhor_progresso, 0)
        if self.terminou():
            recompensa += (TEMPO_MAXIMO - self.tempo_final) / 10
        return recompensa

    def rotate_center(self, image, angle):
        # Rotacionar o retângulo
        rectangle = image.get_rect()
        rotated_image = pygame.transform.rotate(image, angle)
        rotated_rectangle = rectangle.copy()
        rotated_rectangle.center = rotated_image.get_rect().center
        rotated_image = rotated_image.subsurface(rotated_rectangle).copy()
        return rotated_image


def dirigir(car, rede):
    # Esta é a parte principal: a rede neural controla o carro.
    # Entrada: car.get_data() -> distâncias dos 5 sensores (0 a 10), normalizadas para 0 a 1
    entradas = np.array(car.get_data()) / 10
    giro, aceleracao = rede.prever(entradas)

    # Saídas: car.angle e car.speed, as ações que o carro vai executar
    car.angle += giro * GIRO_MAXIMO
    car.speed = VELOCIDADE_MINIMA + aceleracao * (VELOCIDADE_MAXIMA - VELOCIDADE_MINIMA)


def tratar_eventos():
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            sys.exit(0)


def desenhar(cars, linhas_texto, fps=60):
    # Desenha o mapa, os carros e o texto na superfície do jogo (1920x1080)
    # e depois a redimensiona para o tamanho da janela
    game_surface.blit(game_map, (0, 0))
    for car in cars:
        car.draw(game_surface)

    for i, linha in enumerate(linhas_texto):
        fonte = generation_font if i == 0 else alive_font
        text = fonte.render(linha, True, (0, 0, 0)) # Essa a string que imprime no meio da tela
        text_rect = text.get_rect()
        text_rect.center = (960, 440 + i * 40)
        game_surface.blit(text, text_rect)

    if screen.get_size() == game_surface.get_size():
        screen.blit(game_surface, (0, 0))
    else:
        pygame.transform.scale(game_surface, screen.get_size(), screen)
    # Atualizar a tela
    pygame.display.flip()
    clock.tick(fps)  # fps=0 roda o mais rápido possível


def salvar_trajetoria(car, caminho):
    # Salva uma imagem do mapa com o caminho percorrido pelo carro desenhado em vermelho
    imagem = game_map.copy()
    if len(car.trajetoria) > 1:
        pygame.draw.lines(imagem, RED, False, car.trajetoria, 4)
    pygame.image.save(imagem, caminho)


def treinar(max_geracoes, com_tela, semente):
    rng = np.random.default_rng(semente)
    ga = AlgoritmoGenetico(POPULACAO, rng=rng)
    # População inicial: redes com pesos aleatórios
    genomas = [RedeNeural(CAMADAS, rng).get_genoma() for _ in range(POPULACAO)]
    historico = []
    melhor_de_todos = -1  # maior recompensa já vista entre os carros que terminaram a prova

    gen=0 # Atual geração
    genmax=max_geracoes # Número de gerações maxima
    while gen<genmax:
        gen+=1

        # Uma rede neural e um carro para cada indivíduo da população
        redes = []
        for genoma in genomas:
            rede = RedeNeural(CAMADAS)
            rede.set_genoma(genoma)
            redes.append(rede)
        cars = [Car() for _ in range(POPULACAO)]

        quadro = 0
        while True: # Esse while define o tempo da geração.
            tratar_eventos()
            quadro += 1

            still_alive = 0
            for car, rede in zip(cars, redes):
                if not car.is_alive() or car.terminou():
                    continue
                dirigir(car, rede)
                car.update(game_map)
                # Elimina quem bateu, quem está andando para trás ou quem parou de avançar
                if car.progresso < -10 or car.time - car.ultimo_avanco > JANELA_ESTAGNACAO:
                    car.alive = False
                if car.is_alive() and not car.terminou():
                    still_alive += 1

            # A geração termina quando ninguém mais está correndo ou o tempo acaba
            if still_alive == 0 or quadro >= TEMPO_MAXIMO:
                break

            if com_tela:
                correndo = [c for c in cars if c.is_alive() and not c.terminou()]
                lider = max(c.melhor_progresso for c in cars)
                desenhar(correndo, [f"Geração {gen}/{genmax}",
                                    f"Carros na pista: {still_alive}/{POPULACAO}",
                                    f"Líder: {lider / 360:.2f} de {VOLTAS_OBJETIVO} voltas"], fps=0)

        # Fim da geração: avalia os carros pela recompensa
        recompensas = np.array([car.get_reward() for car in cars])
        melhor_idx = int(np.argmax(recompensas))
        melhor_car = cars[melhor_idx]
        uma_volta = sum(1 for car in cars if car.voltas >= 1)
        terminaram = sum(1 for car in cars if car.terminou())
        historico.append((gen, recompensas.max(), recompensas.mean(), uma_volta, terminaram,
                          melhor_car.tempo_volta, melhor_car.tempo_final))
        print(f"Geração {gen:3d} | melhor: {recompensas.max():6.1f} | média: {recompensas.mean():6.1f} "
              f"| 1 volta: {uma_volta:2d}/{POPULACAO} | {VOLTAS_OBJETIVO} voltas: {terminaram:2d}/{POPULACAO}"
              + (f" | tempo: {melhor_car.tempo_final} quadros" if melhor_car.terminou() else ""))

        # Guarda a melhor rede que já terminou a prova (e a imagem do seu percurso)
        if melhor_car.terminou() and recompensas[melhor_idx] > melhor_de_todos:
            melhor_de_todos = recompensas[melhor_idx]
            os.makedirs(os.path.dirname(ARQUIVO_MODELO), exist_ok=True)
            os.makedirs(PASTA_RESULTADOS, exist_ok=True)
            redes[melhor_idx].salvar(ARQUIVO_MODELO)
            salvar_trajetoria(melhor_car, os.path.join(PASTA_RESULTADOS, "trajetoria_melhor.png"))
            print(f"           -> nova melhor rede salva ({os.path.relpath(ARQUIVO_MODELO, PASTA)})")

        # Seleção, cruzamento e mutação geram a população da próxima geração
        genomas = ga.nova_geracao(genomas, recompensas)

    salvar_historico(historico)
    if melhor_de_todos < 0:
        print(f"\nNenhum carro completou {VOLTAS_OBJETIVO} voltas em {genmax} gerações.")
        return False
    print(f"\nTreino concluído. Melhor recompensa: {melhor_de_todos:.1f}")
    return True


def salvar_historico(historico):
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    with open(os.path.join(PASTA_RESULTADOS, "historico_treino.csv"), "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(["geracao", "melhor_recompensa", "recompensa_media", "completaram_1_volta",
                           f"completaram_{VOLTAS_OBJETIVO}_voltas", "tempo_1a_volta_melhor", "tempo_prova_melhor"])
        for gen, melhor, media, uma_volta, terminaram, tempo_volta, tempo_final in historico:
            escritor.writerow([gen, f"{melhor:.1f}", f"{media:.1f}", uma_volta, terminaram,
                               tempo_volta or "", tempo_final or ""])


def demonstrar():
    # Carrega a melhor rede treinada e a deixa dirigindo sozinha, contando as voltas
    if not os.path.exists(ARQUIVO_MODELO):
        print("Nenhuma rede treinada encontrada. Rode primeiro: python main.py")
        return
    rede = RedeNeural.carregar(ARQUIVO_MODELO)
    tentativa = 0
    while True:
        tentativa += 1
        car = Car()
        while car.is_alive():
            tratar_eventos()
            dirigir(car, rede)
            car.update(game_map)
            desenhar([car], [f"Demonstração da melhor rede (tentativa {tentativa})",
                             f"Voltas completas: {car.voltas}",
                             f"Sensores: {car.get_data()}  Velocidade: {car.speed:.1f}",
                             "ESC para sair"])
        print(f"O carro bateu depois de {car.voltas} volta(s).")


# --------------------------------------------------------------------------
# Início do programa
# --------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="IA que aprende a dirigir com rede neural + algoritmo genético")
parser.add_argument("--demo", action="store_true", help="mostra a melhor rede salva dirigindo")
parser.add_argument("--sem-tela", action="store_true", help="treina sem desenhar a tela (mais rápido)")
parser.add_argument("--geracoes", type=int, default=30, help="número de gerações do treino (padrão: 30)")
parser.add_argument("--semente", type=int, default=None, help="semente aleatória para repetir um treino")
args = parser.parse_args()

if args.sem_tela and not args.demo:
    os.environ["SDL_VIDEODRIVER"] = "dummy"   # pygame sem janela

import pygame  # noqa: E402  (importado depois de escolher o driver de vídeo)

pygame.init()
WIDTH = 1920
HEIGHT = 1080

CAR_SIZE_X = 60
CAR_SIZE_Y = 60

BORDER_COLOR = (255, 255, 255, 255) # Cor que causa colisão ao tocar
RED = (255, 0, 0)

# A janela é reduzida se o monitor for menor que 1920x1080 (o jogo continua
# sendo simulado em 1920x1080, só a exibição é redimensionada)
info = pygame.display.Info()
escala = min(1.0, (info.current_w * 0.95) / WIDTH, (info.current_h * 0.9) / HEIGHT) if info.current_w > 0 else 1.0
screen = pygame.display.set_mode((int(WIDTH * escala), int(HEIGHT * escala)))
game_surface = pygame.Surface((WIDTH, HEIGHT))
# Configurações do relógio
# Configurações de fonte e carregamento do mapa
clock = pygame.time.Clock()
generation_font = pygame.font.SysFont("Arial", 30)
alive_font = pygame.font.SysFont("Arial", 20)
game_map = pygame.image.load(os.path.join(PASTA, "assets", "map.png")).convert() # A conversão acelera muito o processamento
# Configurações da tela
pygame.display.set_caption("Jogo de Corrida com Curvas - IA com Rede Neural + Algoritmo Genético")

if args.demo:
    demonstrar()
else:
    treinar(args.geracoes, com_tela=not args.sem_tela, semente=args.semente)
    if not args.sem_tela and os.path.exists(ARQUIVO_MODELO):
        demonstrar()
