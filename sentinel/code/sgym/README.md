# sgym: palestre RL per Sentinel

Ambienti per addestrare il detector di Sentinel (blue) e un agente attaccante
(red) con RL, in due livelli che si controllano a vicenda:

1. **Palestra reale** (`sgym/real`): host Linux veri in sandbox a namespace sul
   kernel condiviso, con servizi veri, utenti e segreti generati, un'app web
   vulnerabile, cron vero, e un attaccante che lavora attraverso canali veri
   (chiave SSH rubata, command injection, reverse shell). Ogni syscall rilevante
   viene registrata da un tracer eBPF e convertita in `sentinel.event.v1`,
   etichettata per processo senza lasciare tracce nel flusso.
2. **Simulatore** (`sgym/sim`): ambiente JAX vettorizzato distillato dalle tracce
   reali. Non inventa syscall: ogni token che emette viene da un'esecuzione reale.
   Qui gira il red agent (PPO con curriculum PLR) contro il detector.
3. **Ciclo di onestà** (`sgym/distill/drift.py`): le catene d'attacco che il red
   impara nel simulatore vengono rieseguite nella palestra reale e confrontate
   (rilevamento, successo, distribuzioni di score e di token).

## Numeri misurati (questo container: 4 vCPU Xeon 2,1 GHz, 16 GB, kernel 6.18, nessun /dev/kvm)

| Misura | Valore | Dove |
|---|---|---|
| Episodi reali completati | 472/472 (24 + 192 + 256) | `results/real*/throughput.json` |
| Throughput reale, 8 in parallelo | 528 episodi/ora | real1 |
| Throughput reale, 32 in parallelo | 1.844 episodi/ora, 8.968 eventi/s | real2 |
| Throughput reale, 48 in parallelo | 2.248 episodi/ora, 13.540 eventi/s | real3 (con JAX che girava in parallelo) |
| CPU per episodio da 45 s | 3,0-3,2 CPU-secondi (5,9 in real3, CPU condivisa col benchmark) | |
| Setup / teardown sandbox | 0,15-0,45 s / 0,02-0,03 s a bassa concorrenza; 2,7 s / 0,3 s a 48 | |
| Eventi persi dal tracer | 0 su 9,27 M | |
| Validità schema `sentinel.event.v1` | 100% (23.839/23.839 controllati con jsonschema; test kernel) | |
| Simulatore su CPU, detector transformer piccolo | 220-440 step/s (collo di bottiglia: forward del detector) | `results/league*/metrics.jsonl` |
| League, fuori distribuzione (famiglie mai viste) | AUROC 0,78 → 0,996; TPR@1% FP 17% → 94% in 2 round | `docs/RESULTS.md` |
| Controllo senza red / solo training extra | TPR@1% 91% / 27% | `docs/RESULTS.md` |
| Drift sim→reale (32 catene, 27 distinte) | errore sul rilevamento 0,07, sul successo 0,11, score calibrato (quantile 0,52) | `results/drift3/drift.json` |
| Red contro controllo senza red, 3 seed | pareggio (TPR@1% 91,4 contro 87,6; @0,1% 52,7 contro 61,6) | `docs/RESULTS.md` 4b |

Vedi `docs/RESULTS.md` per la league red-vs-blue e il drift.

## Quanto costa davvero "centinaia di migliaia di palestre"

Conto fatto sui numeri sopra, non stimato a occhio:

* **Livello reale a namespace.** 3,2 CPU-s per episodio di 45 s. Con la CPU
  satura servono ~60 episodi concorrenti ogni 4 vCPU (memoria: ~60 MB per
  sandbox). 100.000 episodi = 89 CPU-ore ≈ una macchina da 32 vCPU per ~3 ore.
  Una c7a.8xlarge (32 vCPU) costa circa 1,6 $/h on-demand in us-east-1, quindi
  ~5 $ on-demand per 100.000 episodi, meno su spot (prezzi da verificare al
  momento dell'acquisto). Qui è stato
  misurato fino a 48 paralleli su 4 vCPU senza errori.
* **MicroVM (Firecracker).** Serve /dev/kvm: bare metal o VM con nested
  virtualization. Il kernel non è condiviso, quindi servono solo per gli
  attacchi al kernel (moduli, BPF, LSM, rootkit). Non l'ho misurato: questo
  container non ha KVM. Firecracker dichiara avvio in ~125 ms e ~5 MB di overhead
  per VM; i servizi dentro costano come qui. Quindi stesso ordine di grandezza
  del livello a namespace, più il costo dell'hardware con KVM.
* **Simulatore.** Il costo è il detector, non l'ambiente: ogni step chiede uno
  score su una finestra di 128 eventi. Le finestre dei processi della libreria
  sono pre-calcolate una volta per versione del detector. Su CPU qui: ~430
  step/s. Su acceleratore lo step costa quanto un forward del detector su una
  finestra: con il modello Micro di stpu e la loss a vocabolario pieno è
  dell'ordine di migliaia di finestre/s su una T4 (stima, non misurata qui).
  Le palestre "infinite" sono queste, ma valgono solo quanto la libreria reale
  da cui sono distillate.

Il limite vero non è il numero di episodi: è la **diversità** (quante catene,
host, servizi e comportamenti benigni diversi) e la **fedeltà** (drift
sim↔reale). Diecimila episodi diversi valgono più di un milione di repliche
della stessa grammatica.

## Struttura

```
trace/            tracer eBPF (CO-RE) + loader C: 87 syscall + fork/exit, path risolti
                  con walk dentry/mount fino alla root del task, peer dei socket,
                  pid visti dal pid namespace del task, filtro per cgroup v2
native/           sgym-cron (cron reale a tempo compresso, etichetta i job piantati),
                  snt-attack (primitive d'attacco native, dal Core F0)
sgym/real/        export.py (Parquet stpu per la ricerca), reverify.py (ri-verifica exfil dalle catture),
                  world.py (host procedurale), sandbox.py (namespace + overlay + cgroup
                  + veth), stage2.py, operator.py (sink C2/internet, client benigni,
                  sessioni admin, attaccante), scenarios.py (46 primitive, 9 famiglie,
                  piani benigni con hard negative), canon.py (eventi canonici + etichette),
                  runner.py (episodi in parallelo + misura costi), inner/ (init, app, agent)
sgym/distill/     library.py (libreria di emissione, tokenizer stpu), drift.py
sgym/sim/         env.py (simulatore JAX), detectors.py (adapter stpu, aggregazioni)
sgym/rl/          red.py (PPO + PLR), blue.py (outlier exposure), league.py
tests/            test_units.py, test_sim.py (senza root), test_real_kernel.py (root + BPF)
```

## Uso

```sh
make -C trace && gcc -O2 -o native/sgym-cron native/sgym-cron.c && gcc -O2 -o native/snt-attack native/snt-attack.c -lpthread
# 1. episodi reali (root): 192 episodi, 32 in parallelo
sudo PYTHONPATH=. python3 -m sgym.real.runner --out data/real --episodes 192 --parallel 32 --duration 45
# 2. libreria per il tokenizer del detector (stpu)
PYTHONPATH=. python3 -m sgym.distill.library data/real --out lib_train.npz --stpu ../sentinel_tpu --tokenizer tok.json
# 3. league red vs blue, valutata su episodi reali tenuti fuori (un'altra libreria)
PYTHONPATH=. python3 -m sgym.rl.league --train-lib lib_train.npz --eval-lib lib_eval.npz --stpu ../sentinel_tpu \
    --preset micro --ckpt stage_a.msgpack --rounds 10 --mission --out runs/league
#    controlli: --no-red (attacchi noti della libreria, stesso budget), --lm-only (nessun attacco)
# 4. drift: rieseguire nel reale le catene del red
sudo PYTHONPATH=. python3 -m sgym.distill.drift --train-lib lib_train.npz --tokenizer tok.json --stpu ../sentinel_tpu \
    --detector runs/league/detector_r10.msgpack --chains 32 --mission --out runs/drift
```

Requisiti livello reale: Linux con BTF, cgroup v2 (anche ibrido), overlayfs,
veth, root; pacchetti: clang, libbpf-dev, bpftool, iproute2, openssh-server/client,
nginx-light, redis-server, sqlite3, curl, wget, netcat-openbsd, socat, xxd, openssl, cron
(il nostro sostituisce il binario solo dentro la sandbox).

## Etichette: perché per processo

Il thread di training ha misurato su BETH: per evento AUROC 0,98 (gonfiato), per
processo 0,77, e l'aggregazione max fallisce perché i processi malevoli non hanno
un singolo evento anomalo. Qui le etichette sono per processo e per sessione,
da tre fonti che non lasciano tracce nel flusso visto dal modello:

1. cgroup: la sessione dell'attaccante, i comandi iniettati nell'app e i job cron
   piantati finiscono nel cgroup "evil" tramite fd ereditati o dall'esterno (una
   write su file regolare non è tracciata);
2. provenienza: un processo benigno che esegue un file scritto dall'attaccante, o
   legge un rc file modificato dall'attaccante, diventa malevolo da quel momento;
3. iniezione: il bersaglio di un ptrace/process_vm_writev malevolo.

Gli attacchi sono composti da processi singolarmente normali (curl, tar, cat,
sqlite3, bash), e i piani benigni contengono di proposito gli stessi gesti
(admin che legge `.env`, backup con segreti verso il server interno, uso
legittimo dell'endpoint diag, ssh in uscita, base64, compilatori, dump sqlite).

## Limiti dichiarati

* Livello reale a namespace: kernel condiviso. Non adatto a malware non nostro
  (root nella sandbox è root sull'host) né ad attacchi al kernel: quelli vanno
  nelle microVM. I nostri attacchi sono script controllati.
* Base rootfs: per comodità è la root dell'host (overlay). Per realismo e
  riproducibilità va usata una rootfs dedicata (debootstrap) come lowerdir
  (`Episode(lower=...)`): nella root di questo container compaiono file estranei
  (es. un profile.d di nix) che finiscono nei dati.
* Il red va addestrato con `--mission`: senza, contro un detector che prende
  tutto smette di attaccare e il blue peggiora (misurato, vedi RESULTS).
* Contro un controllo senza red (attacchi noti a caso) il red pareggia anche
  con 3 seed: nel simulatore l'RL sceglie combinazioni ma non crea comportamenti.
* Il simulatore ricombina pezzi reali (più aumentazioni di nomi file, tempi e
  comm): non genera comportamenti nuovi. La novità arriva solo allargando la
  libreria con nuovi episodi reali, guidati dal drift.
* Le primitive senza esecuzioni nella libreria sono mascherate nel simulatore:
  vedi `missing_primitives` nel summary della libreria.
