"""
Algoritmo genético implementado apenas com NumPy.

Cada indivíduo é o genoma (vetor de pesos) de uma RedeNeural. A cada geração:
    1. Elitismo: os melhores indivíduos passam intactos para a próxima geração;
    2. Seleção por torneio: sorteia alguns indivíduos e o de maior recompensa
       vira pai (repete para a mãe);
    3. Cruzamento uniforme: cada gene do filho vem do pai ou da mãe com 50% de chance;
    4. Mutação gaussiana: alguns genes recebem um ruído aleatório.
"""

import numpy as np


class AlgoritmoGenetico:

    def __init__(self, tamanho_populacao, elite=3, tamanho_torneio=3,
                 taxa_mutacao=0.1, forca_mutacao=0.3, rng=None):
        self.tamanho_populacao = tamanho_populacao
        self.elite = elite                      # quantos melhores são copiados sem alteração
        self.tamanho_torneio = tamanho_torneio  # quantos competem em cada torneio
        self.taxa_mutacao = taxa_mutacao        # probabilidade de cada gene sofrer mutação
        self.forca_mutacao = forca_mutacao      # desvio padrão do ruído da mutação
        self.rng = rng if rng is not None else np.random.default_rng()

    def _torneio(self, genomas, recompensas):
        # Sorteia 'tamanho_torneio' indivíduos e devolve o de maior recompensa
        competidores = self.rng.choice(len(genomas), self.tamanho_torneio, replace=False)
        vencedor = competidores[np.argmax(recompensas[competidores])]
        return genomas[vencedor]

    def _cruzamento(self, pai, mae):
        # Máscara aleatória decide de qual dos pais vem cada gene
        mascara = self.rng.random(pai.size) < 0.5
        return np.where(mascara, pai, mae)

    def _mutacao(self, genoma):
        # Soma ruído gaussiano somente nos genes sorteados
        sorteados = self.rng.random(genoma.size) < self.taxa_mutacao
        ruido = self.rng.normal(0, self.forca_mutacao, genoma.size)
        return genoma + sorteados * ruido

    def nova_geracao(self, genomas, recompensas):
        # Gera a próxima população a partir da atual e das recompensas de cada carro
        genomas = np.asarray(genomas)
        recompensas = np.asarray(recompensas, dtype=float)

        # 1. Elitismo
        ordem = np.argsort(recompensas)[::-1]
        nova_populacao = [genomas[i].copy() for i in ordem[:self.elite]]

        # 2, 3 e 4. Seleção, cruzamento e mutação até completar a população
        while len(nova_populacao) < self.tamanho_populacao:
            pai = self._torneio(genomas, recompensas)
            mae = self._torneio(genomas, recompensas)
            filho = self._mutacao(self._cruzamento(pai, mae))
            nova_populacao.append(filho)

        return nova_populacao
