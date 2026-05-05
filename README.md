# Skill-Aware Chess Mistakes Prediction

This is my project about predicting **human chess mistakes** from:
- the position on the board
- player rating
- opponent rating
- time on the clock
- increment

## Short description

Built an end-to-end ML pipeline for predicting human chess mistakes from board state, player rating, and clock pressure using 305k Stockfish-labeled Lichess positions. Trained CatBoost models for binary blunder-risk prediction and basic multiclass move-quality estimation, and shipped a local demo for inference from `FEN + rating + time`.

## What this repo contains

- a pipeline for extracting positions from Lichess PGN
- Stockfish-based move-quality labeling
- CatBoost models for:
  - blunder risk
  - mistake-or-worse risk
  - basic full move-quality distribution
- a small local website demo where you can paste a `FEN` and get predictions

## Final models

I ended up keeping three models:

1. **Blunder risk model**
   predicts:
   - `P(blunder)`

2. **Mistake-or-worse risk model**
   predicts:
   - `P(mistake_or_worse)`

3. **Multiclass move-quality model**
   predicts:
   - `P(good)`
   - `P(inaccuracy)`
   - `P(mistake)`
   - `P(blunder)`

In practice, the two binary risk models are the strongest part of the project.

## Results

### Blunder model

- `ROC-AUC = 0.858`
- `PR-AUC = 0.369`
- `LogLoss = 0.188`
- `Brier Score = 0.053`

### Mistake-or-worse model

- `ROC-AUC = 0.816`
- `PR-AUC = 0.440`
- `LogLoss = 0.329`
- `Brier Score = 0.101`

### Multiclass model

- `MultiClass LogLoss = 0.670`
- `Accuracy = 0.728`
- `Macro F1 = 0.378`
- `Weighted F1 = 0.668`
- `ROC-AUC OVR macro = 0.827`
- `PR-AUC OVR macro = 0.488`

## Dataset

The training dataset was built by myself from rated Lichess games in March of 2026 from here: [Lichess Open Database](https://database.lichess.org/).

Final size:
- `300k` main positions
- `5k` high-Elo players'(2400 elo+) moves addon
- total: **305k positions**

Each row corresponds to a position before the human move.

Labels were produced with Stockfish using:
- `depth = 18`
- `MultiPV = 5`

The raw dataset is not included in the repo because of size, but the code used to build it is here.

## Demo

The repo includes a local website demo in [`demo/`](demo/).

You give it:
- `FEN`
- rating
- opponent rating
- clock time
- increment

and it shows:
- a rendered chessboard
- blunder risk
- mistake-or-worse risk
- move-quality distribution

## How to run the demo

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Stockfish

You need a local Stockfish binary. Then set the path through `STOCKFISH_PATH`.

Example on Windows PowerShell:

```powershell
$env:STOCKFISH_PATH="C:\path\to\stockfish.exe"
```

If you put Stockfish at:

```text
tools/stockfish/current/stockfish/stockfish-windows-x86-64-avx2.exe
```

then you do not need to set anything manually.

### 3. Start the demo

```bash
python -B demo/server.py
```

Then open:

```text
http://127.0.0.1:8008
```

## Repo structure

```text
demo/         local website demo
scripts/      data, labeling, feature, and training scripts
src/          reusable project code
configs/      config examples
data/models/  final trained models
```