"""
Rede neural feedforward (MLP) implementada apenas com NumPy.

A rede recebe as 5 distâncias dos sensores do carro (car.get_data()) e devolve
duas ações:
    - giro: valor em [-1, 1] (tanh), negativo vira para a direita e positivo
      para a esquerda;
    - aceleração: valor em [0, 1] (sigmoide), convertido em velocidade no main.

Não há retropropagação: os pesos são ajustados pelo algoritmo genético
(algoritmo_genetico.py). Por isso a rede sabe se transformar em um vetor de
genes (genoma) e ser reconstruída a partir dele.
"""

import numpy as np


class RedeNeural:

    def __init__(self, camadas, rng=None):
        # camadas: tamanhos de cada camada, por exemplo (5, 8, 2)
        #   5 entradas (sensores) -> 8 neurônios ocultos -> 2 saídas (giro, aceleração)
        self.camadas = tuple(camadas)
        rng = rng if rng is not None else np.random.default_rng()

        # Inicialização aleatória dos pesos (distribuição normal escalada pelo
        # número de entradas de cada camada, para a tanh não saturar logo de cara)
        self.pesos = []
        self.vieses = []
        for entrada, saida in zip(self.camadas[:-1], self.camadas[1:]):
            self.pesos.append(rng.normal(0, 1 / np.sqrt(entrada), (entrada, saida)))
            self.vieses.append(np.zeros(saida))

    def prever(self, entradas):
        # Propagação para frente (forward)
        ativacao = np.asarray(entradas, dtype=float)
        ultima = len(self.pesos) - 1
        for i, (w, b) in enumerate(zip(self.pesos, self.vieses)):
            ativacao = ativacao @ w + b
            if i < ultima:
                ativacao = np.tanh(ativacao)  # camadas ocultas usam tanh

        # Camada de saída: cada neurônio tem sua própria função de ativação
        giro = np.tanh(ativacao[0])                    # [-1, 1]
        aceleracao = 1 / (1 + np.exp(-ativacao[1]))    # [0, 1]
        return giro, aceleracao

    # ----------------------------------------------------------------------
    # Conversão rede <-> genoma (usado pelo algoritmo genético)
    # ----------------------------------------------------------------------
    def get_genoma(self):
        # Achata todos os pesos e vieses em um único vetor 1D
        partes = []
        for w, b in zip(self.pesos, self.vieses):
            partes.append(w.ravel())
            partes.append(b.ravel())
        return np.concatenate(partes)

    def set_genoma(self, genoma):
        # Faz o caminho inverso: recorta o vetor e devolve cada pedaço ao seu lugar
        inicio = 0
        for i, (w, b) in enumerate(zip(self.pesos, self.vieses)):
            fim = inicio + w.size
            self.pesos[i] = genoma[inicio:fim].reshape(w.shape)
            inicio = fim
            fim = inicio + b.size
            self.vieses[i] = genoma[inicio:fim].copy()
            inicio = fim

    @property
    def tamanho_genoma(self):
        return sum(w.size + b.size for w, b in zip(self.pesos, self.vieses))

    # ----------------------------------------------------------------------
    # Persistência da melhor rede
    # ----------------------------------------------------------------------
    def salvar(self, caminho):
        np.savez(caminho, camadas=np.array(self.camadas), genoma=self.get_genoma())

    @classmethod
    def carregar(cls, caminho):
        dados = np.load(caminho)
        rede = cls(dados["camadas"].tolist())
        rede.set_genoma(dados["genoma"])
        return rede
