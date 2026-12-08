# License Plate Recognition

Proiect experimental de recunoaștere a plăcuțelor de înmatriculare. Un CNN localizează plăcuța, iar o a doua rețea CNN cu decodare CTC transcrie decupajul. Ambele modele pornesc cu greutăți aleatoare. Rețeaua OCR poate fi antrenată și cu un GRU bidirecțional pentru a reproduce experimentele mai vechi.

Scopul demo-ului este să proceseze un fișier video înregistrat și să salveze un MP4 cu predicții suprapuse peste cadre.

## Instalare

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

Fotografiile, adnotările și checkpointurile se păstrează local. Scripturile de detecție citesc imaginile din `data/raw/images/{train,val,test}` și adnotările YOLO din `data/processed/labels/labels/{train,val,test}`.

## Video înregistrat

Din folderul proiectului, cu checkpointurile locale disponibile:

```bash
.venv/bin/python main.py --video clip.mov --output clip-adnotat.mp4 --beam-width 20 --standard-plate
```

Alege un nume nou pentru fiecare export. MP4-ul adnotat conține pista video. Opțiunea `--standard-plate` limitează OCR-ul la formatul cu una sau două litere, două sau trei cifre și trei litere finale.

## Reproducerea modelelor

Antrenează detectorul:

```bash
.venv/bin/python -m training.train_detection --epochs 8 --size 640 384 --context --box-loss giou --output models/checkpoints/detector-context.pt
```

Generează decupajele o singură dată cu `.venv/bin/python -m preprocessing.prepare_recognition`. Completează manual coloana `plate_text` în CSV-urile din `data/processed/recognition`. Pentru antrenarea OCR de mai jos, randările refolosesc exclusiv transcrierile din `train.csv`. Căile către fonturi sunt cele de pe macOS și pot fi înlocuite cu fonturi TTF locale.

```bash
.venv/bin/python -m training.train_recognition --steps 1700 --render-steps 1700 --render-aligned \
  --render-font "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf" \
  --render-font "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf" \
  --batch-size 32 --resize-mode stretch --local --augment --augment-strength 0.5 --balance-tm --validate \
  --output models/checkpoints/ocr-aliniat.pt

.venv/bin/python -m training.train_recognition --steps 1300 --batch-size 48 --resize-mode stretch \
  --local --crop-context --augment --augment-strength 0.5 --balance-tm --learning-rate 0.0003 --validate \
  --init-checkpoint models/checkpoints/ocr-aliniat.pt --output models/checkpoints/ocr-context.pt
```

Evaluează OCR-ul pe decupajele adnotate și fluxul complet pe fotografiile originale:

```bash
.venv/bin/python -m training.evaluate_pipeline --split test \
  --detector models/checkpoints/detector-context.pt --ocr models/checkpoints/ocr-context.pt \
  --margin 0.15 --beam-width 20 --standard-plate
```

## Rezultate experimentale

| Experiment | Rezultat pe validare |
| --- | --- |
| Detector la 320 × 192, antrenat pe CPU | 10/67 la IoU ≥ 0,5 |
| Detector la 640 × 384, antrenat pe CPU | 16/67 la IoU ≥ 0,5 |
| Detector la 640 × 384, cu GIoU | 13/67 la IoU ≥ 0,5 |
| OCR cu ponderare după prefix | 0/34 numere complete, CER 74,6% |
| OCR cu ponderare și augmentare | 0/34 numere complete, CER 73,3% |
| Același checkpoint OCR, cu CTC beam search (10 candidați) | 0/34 numere complete, CER 72,5% |
| OCR cu 231 de decupaje, ponderare și augmentare | 0/34 numere complete, CER 71,6% |
| Același checkpoint OCR cu 231 de decupaje, cu CTC beam search (10 candidați) | 0/34 numere complete, CER 70,8% |
| OCR cu 231 de decupaje și intensitatea augmentării 0,5 | 0/34 numere complete, CER 75,4% (75,0% cu beam search) |
| OCR cu 231 de decupaje, BatchNorm recalibrat pe train | 0/34 numere complete, CER 70,8% (72,0% cu beam search) |

Detectorul cu straturi suplimentare a obținut 30/67 la IoU ≥ 0,5 pe validare. Configurația video a obținut 5/34 citiri exacte pe fotografiile originale din validare. Pe setul separat de 60 de plăcuțe transcrise manual, OCR-ul a citit 42/60 exact din decupajele adnotate, iar fluxul complet a citit 15/60 exact din fotografiile originale.

Exportul MP4 a fost verificat pe un clip de probă de 48 de cadre, compus din șase fotografii de test. Numărul a fost citit integral în una dintre cele șase scene. Evaluarea pe o filmare reală rămâne de făcut.

Pentru a compara mai multe decupaje în jurul aceleiași detecții, adaugă `--refine-crop`. Evaluarea pe aceleași 60 de fotografii a crescut de la 15 la 21 de numere citite integral. Pentru previzualizare în VS Code, alege o ieșire `.webm`.

```bash
.venv/bin/python main.py --video clip.mov --output clip-adnotat.webm --beam-width 20 --standard-plate --refine-crop
```

Pentru filmări cu un număr instabil, `--tight-plate` caută contururi dreptunghiulare și grupuri de caractere întunecate lângă detecția CNN, apoi aplică OCR pe regiunile candidate, iar `--stabilize` afișează chenarul și numărul după ce citirea se repetă în aceeași zonă. Împreună, opțiunile caută din nou în apropierea ultimei plăcuțe confirmate dacă detecția curentă se pierde sau sare în altă zonă. Opțiunile sunt mai potrivite pentru plăcuțe deschise la culoare, pe un singur rând.

```bash
.venv/bin/python main.py --video clip.mov --output clip-stabilizat.webm --beam-width 20 --standard-plate --tight-plate --stabilize
```
