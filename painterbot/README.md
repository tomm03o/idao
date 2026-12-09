# painterbot: palestra fisica per una Ender 3 che dipinge + addestramento di un VLM cinese

Un modello visione-linguaggio open-weight cinese (**Qwen4-35B-A3B**) impara a dipingere con
pennello, matita e fineliner. Si allena in una **palestra simulata** di una Ender 3 modificata.
Il modello emette tratti, i tratti diventano G-code, e lo **stesso** G-code va nel simulatore
durante l'addestramento e poi sulla stampante vera.

```
immagine tela + riferimento ──► VLM (Qwen4-35B-A3B + LoRA) ──► JSON tratti
                                                             │
                     StrokeCompiler (deterministico, identico in sim e reale)
                                                             ▼
                                                          G-code
                                  ┌──────────────────────────┴───────────────────────┐
                        simulatore (questa repo)                    Ender 3 reale (hardware.py)
     planner Marlin → compliance cinghie → molla portautensile    foto → calibration.py → parametri sim
     → pennello/matita/penna → film d'acqua → pigmenti → Kubelka-Munk
                                  ▼
                 reward = miglioramento percettivo sul foglio ASCIUTTO − penalità fisiche
                                  ▼
                       GRPO (TRL) aggiorna la LoRA del VLM
```

## Scelta del modello (verificata su Hugging Face il 2026-12-09)

| modello | perché sì / perché no |
|---|---|
| **Qwen/Qwen4-35B-A3B** (scelto) | uscito il 3/12/2026, Apache-2.0, input immagini, MoE con 3B parametri attivi: le generazioni sono veloci, e conta perché il GRPO passa la maggior parte del tempo a generare. Grounding nativo in coordinate 0-1000. |
| Qwen/Qwen3.8-27B (riserva economica) | denso 27.8B, Apache-2.0, ecosistema maturo, LoRA su 1-2 H100 |
| Kimi-K3.1-Pro | 2.78T parametri e licenza custom: non è addestrabile fuori da un cluster grande |
| DeepSeek-V4.1-Flash / GLM-5.3-Flash | la visione è più giovane o meno documentata sul grounding spaziale |

## Cosa simula la palestra (e cosa no)

**Non esiste una riproduzione "perfetta" della fisica della pittura.** Pennello e acquerello
sono non lineari e caotici: ciuffi deformabili, flussi a film sottile, capillarità e pigmenti
che sedimentano. Nessun simulatore, accademico o industriale, li riproduce esattamente. Si può
fare un'altra cosa, ed è quella che fa questa repo: modelli fisicamente fondati, ognuno con
parametri misurabili, **calibrati sulla tua macchina** (`calibration.py`). Durante
l'addestramento i parametri vengono poi **randomizzati intorno ai valori calibrati**, così la
policy regge l'errore residuo.

| sottosistema | modello |
|---|---|
| moto | planner stile Marlin 2.x: junction deviation, profili trapezoidali, limiti per asse, look-ahead completo |
| struttura | oscillatore smorzato del 2° ordine per asse (X ~45 Hz, Y ~34 Hz, tipici dell'Ender 3), gioco sulla Z |
| piatto | deformazione a bassa frequenza (0.2 mm picco-picco) e mesh tastata usata dal compilatore |
| portautensile | slitta precaricata a molla in serie con l'utensile (forza ∝ compressione, fine corsa = crash) |
| pennello | trascinamento della punta per attrito, poi scivolamento; impronta a goccia; scambio acqua/pigmento bidirezionale (raccoglie anche colore dalla carta); dry-brush a setole; scrubbing |
| matita | abrasione di Archard (deposito ∝ forza × strisciamento) sulla grana della carta, burnishing, usura della mina, rottura oltre la forza limite per gradazione |
| fineliner | flusso capillare costante, macchia se si ferma, sbavatura sulla carta umida |
| acqua | film sottile in regime lubrificato, linea di contatto ancorata, tracimazione, evaporazione amplificata al bordo (effetto coffee-ring di Deegan, cioè bordi scuri), assorbimento nella carta collata, diffusione capillare (blooms) |
| pigmenti | trasporto conservativo con l'acqua, diffusione bagnato-su-bagnato, deposizione/sollevamento/granulazione/staining secondo Curtis et al. 1997 |
| ottica | Kubelka-Munk a strati (velature), valori K,S da Curtis et al. 1997 |
| stazioni | 8 godet (serve il pennello bagnato per sciogliere il colore), vaschetta che si sporca, panno, rastrelliera utensili |

Le scelte di modellazione che non vengono dalla letteratura sono marcate `# calib` in
`config.py`. Due approssimazioni vanno dette chiaramente. La prima: la tensione superficiale
non è risolta. È sostituita filtrando il rilievo della carta alla lunghezza capillare.
La seconda: gli strati di velatura sono al massimo 4 per pixel.

## Uso

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,vlm]"   # CPU: torch/torchvision dall'indice CPU di PyTorch
pytest -q                     # 25 test: planner, G-code, conservazione massa, KM, env, linguaggio VLM

# 1) dati dimostrativi dal teacher (ricerca nel simulatore guidata da errore, isofote e mescolanza KM)
python -m painterbot.vlm.data --out data/v1 --episodes 2000 --chunks 6 --strokes-per-chunk 3

# 2) warm start supervisionato (LoRA)
accelerate launch -m painterbot.vlm.train_sft --data data/v1 --model qwen4-35b-a3b --out ckpt/sft

# 3) RL in palestra (GRPO; reward = fisica simulata)
accelerate launch -m painterbot.vlm.train_grpo --data data/v1 --init ckpt/sft --out ckpt/grpo --workers 32 [--vllm]

# 4) stati on-policy per il round successivo, poi di nuovo il punto 3
python -m painterbot.vlm.rollout --data data/v1 --adapter ckpt/grpo --out data/v1_r2

# Stampante vera
python -m painterbot.calibration program --out calib.gcode
python -m painterbot.hardware --port /dev/ttyUSB0 --file calib.gcode
python -m painterbot.calibration fit --photo scan.jpg --out calibrated.pkl
```

## Risorse (stime, da verificare al primo run)

* Qwen4-35B-A3B in bf16 pesa circa 114 GB (56.8B parametri memorizzati, inclusi gli embedding
  n-gram). Per LoRA SFT/GRPO serve **un nodo da 4-8 × H100 80 GB** (FSDP). Con Qwen3.8-27B
  bastano 1-2 H100.
* Simulatore: nella configurazione veloce (foglio 80 mm, 1 px/mm) ogni chunk di 3 tratti più
  l'asciugatura costa 0.3-1 s su un core. Per le reward GRPO servono circa 32 core CPU accanto
  alle GPU.
* Verificato in questa sessione **su CPU** con Qwen3.5-0.8B, della stessa famiglia: dati → SFT
  → GRPO → rollout girano end-to-end, con picco di 9.2 GB di RAM. Numeri misurati:
  - SFT su 116 dimostrazioni del teacher: loss da 0.96 a 0.44, accuratezza sui token da 0.66
    a 0.82 (3 epoche);
  - azioni valide (JSON eseguibile dalla macchina): **0%** prima dell'SFT, **100%** in 4 passi
    GRPO su 6 dopo 20 passi di SFT; 0 crash;
  - reward fisica ancora **negativa** (da −1 a −4): i tratti sono eseguibili ma peggiorano il
    foglio. Per dipingere bene servono la scala (migliaia di episodi, modello grande, migliaia
    di passi GRPO): è lì che entra in gioco la GPU.

## Limiti attuali (prossimi passi)

1. **Ciclo chiuso sulla macchina vera.** Manca il runner che fotografa il foglio dopo ogni
   chunk e lo ridà al VLM. La rettifica della foto c'è già (`calibration.rectify`); servono
   la camera e il codice di acquisizione.
2. **Il teacher** è un bootstrap, non un artista: riduce l'errore del 40-45% su bersagli
   simulati. La qualità finale deve arrivare dal GRPO.
3. **Arte libera.** Senza riferimento, la reward (`SiglipPromptReward`, `JudgeReward`) è
   aggirabile. Va mescolata con i task di riproduzione, che ancorano le abilità fisiche.
4. **Calibrazione.** `bend_gain` non è identificabile dalla sola larghezza del tratto: serve
   un tratto di calibrazione con inversioni di direzione.
