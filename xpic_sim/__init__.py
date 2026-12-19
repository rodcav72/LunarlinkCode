"""
xpic_sim — plataforma de simulação de enlaces rádio-digitais em dupla polarização
com equalizador + XPIC adaptativos e não idealidades práticas.

Modelo de canal herdado da dissertação (Cavalcanti, UFC, 1996):
Rummler simplificado, discretizado por invariância ao impulso com cosseno
levantado (beta = 0,35), canais cruzados H_HV = K1 H_HH + K2 H_VV.

Acréscimos "modernos":
  - osciladores locais (LO) independentes por polarização no Tx e no Rx
    (ruído de fase de Wiener + desvio de frequência)
  - desbalanceamento IQ no Tx e no Rx
  - não linearidade do amplificador de potência (modelo de Rapp)
  - AGC + quantização do conversor A/D
  - XPD variante no tempo (evento de chuva)
  - receptor borboleta 2x2 (equalizador + XPIC) com treinamento, CMA, DD,
    PLL por polarização, laço opcional de rastreio de fase cruzada e opção
    "widely-linear" (filtra x e x*).
"""
from .constellation import qam_constellation, qam_decide, cma_radius
from .channel import rummler_discrete, DualPolChannel
from .impairments import (wiener_phase_noise, LOConfig, iq_imbalance,
                          rapp_pa, adc_quantize)
from .receiver import ReceiverConfig, run_receiver
from .link import LinkConfig, simulate_link
from .metrics import evaluate
