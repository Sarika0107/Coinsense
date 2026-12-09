# CoinSense – Smart Coin Counter

CoinSense detects U.S. coins (penny, nickel, dime, quarter) on a table with a fine-tuned
**YOLOv8n** model running on an **NVIDIA Jetson**, counts them, adds up the total amount,
and makes decisions from the predictions.

This repository contains the **backend** (stage 2) and the **Streamlit frontend** (stage 3) of Project 1,
and **CoinSense 2.0** (Project 2): **Ask CoinSense** (questions in plain English, answered with a
local language model) and a **Before / After** comparison – backend and Streamlit frontend. See
[CoinSense 2.0 backend](#coinsense-20--backend-project-2) and
[CoinSense 2.0 frontend](#coinsense-20--frontend-project-2).

---

## Environment

| Item | Value |
|---|---|
| Hardware | NVIDIA Jetson (Orin), USB webcam |
| **Docker image** | **`nvcr.io/nvidia/l4t-ml:r36.2.0-py3`** |
| Container name | `jetson_labs_dev` |
| Python environment | conda env `yolo_gpu` (Python 3.10) |
| Model | YOLOv8n (Ultralytics), fine-tuned on a Roboflow U.S. coins dataset |
| Packages | see `requirements.txt` |

Start the environment on the Jetson:
```bash
docker start jetson_labs_dev
docker exec -it jetson_labs_dev bash
conda activate yolo_gpu
cd /home/jetson_labs/Coinsense
pip install roboflow pytest streamlit pandas "protobuf==5.29.5"   # the rest is already installed in yolo_gpu
pip install --force-reinstall --no-deps "numpy==1.26.4" "opencv-python==4.10.0.84"   # roboflow upgrades these; restore Jetson-compatible versions
```

---

## Project structure

```
coinsense/
├── app.py               # Streamlit frontend: Count & Ask tab + Before / After tab (2.0)
├── run_app.py           # starts the app on the Jetson (CUDA first, then Streamlit)
├── backend_demo.ipynb   # CoinSense 2.0 backend walkthrough (run on the Jetson)
├── backend/
│   ├── config.py        # coin values, roll sizes, thresholds, label aliases
│   ├── detector.py      # loads the YOLO model -> list of Detection objects
│   ├── decisions.py     # counting, total, decision rules, flicker smoothing
│   ├── pipeline.py      # image -> detect -> decide -> draw results
│   ├── assistant.py     # 2.0: amount parser, Rules 1 & 3 answers, Ollama answer + template backup
│   └── compare.py       # 2.0: Before / After comparison (Rule 2)
├── scripts/
│   ├── download_dataset.py   # get the coin dataset from Roboflow
│   ├── train.py              # fine-tune YOLOv8n on the Jetson GPU
│   ├── run_image.py          # run the backend on one photo
│   ├── run_webcam.py         # run the backend live on the webcam
│   ├── evaluate.py           # mAP/precision/recall + decision accuracy
│   ├── ask_photo.py          # 2.0: ask a question about a photo
│   ├── compare_photos.py     # 2.0: before / after comparison of two photos
│   └── evaluate_assistant.py # 2.0: accuracy of the amount finder on 30 test questions
├── tests/
│   ├── test_decisions.py     # tests for the Project 1 decision rules
│   └── test_assistant.py     # tests for the 2.0 rules (amounts, coins to add, before/after)
├── models/coinsense_best.pt  # trained model (fine-tuned YOLOv8n)
├── data/
│   ├── test_questions.csv    # 2.0: 30 test questions with the correct amount
│   └── samples/              # 2.0: example coin photos
├── outputs/                  # result image, training curves, confusion matrix
├── requirements.txt
└── README.md
```

---

## How the backend works

1. **Detect** – `CoinDetector` runs the fine-tuned YOLOv8n model on a frame. Labels from
   the dataset (e.g. `1c`, `Penny`, `quarters`) are mapped to `penny / nickel / dime / quarter`.
   Detections below **50 %** confidence are ignored.
2. **Count & total** – coins are counted per type and multiplied by their value
   (1¢, 5¢, 10¢, 25¢).
3. **Decide** – `make_decision()` applies the rules below.
4. **Smooth** – `TotalStabilizer` only marks the total as final after it stays the same
   for **1 second**, because detections flicker between video frames.
5. **Draw** – boxes and labels on each coin (grey + `?` for unsure coins) and a colored
   status bar with the total and message.

### Decision rules

| Rule | Condition | Output |
|---|---|---|
| No coins | nothing detected | grey – "No coins detected" (not $0.00) |
| **Rule 3 – check the count** | two boxes overlap (IoU > 0.15) or a coin has 50–70 % confidence | yellow – "Spread coins out", total not final |
| **Rule 1 – target amount** | total ≥ target | green – "You have enough!" |
| | total < target | red – "You need $X more" |
| **Rule 2 – roll ready** | 40 quarters / 50 dimes / 40 nickels / 50 pennies | "quarter roll ready (40/40)" |

All thresholds can be changed in `backend/config.py`.

---

## How to run

### 1. Get the dataset (Roboflow Universe)
Pick a U.S. coins dataset on https://universe.roboflow.com (search "us coins"),
click **Download Dataset → YOLOv8 → Show download code**, and copy the
workspace, project, version and API key from the snippet.
```bash
export ROBOFLOW_API_KEY=your_key
python scripts/download_dataset.py --workspace WORKSPACE --project PROJECT --version 1
```
Used in this project: `--workspace snap-inc-guvc3 --project us-coins-ruajo --version 1`.

If YOLO cannot find the images, fix the relative paths in `data/coins/data.yaml`:
```bash
sed -i 's#\.\./train/images#train/images#; s#\.\./valid/images#valid/images#; s#\.\./test/images#test/images#' data/coins/data.yaml
echo "path: $(pwd)/data/coins" >> data/coins/data.yaml
```

### 2. Train (fine-tune YOLOv8n on the Jetson GPU)
```bash
python scripts/train.py --data data/coins/data.yaml --epochs 30
```
The best model is saved to `models/coinsense_best.pt`.

### 3. Run on a photo
```bash
python scripts/run_image.py path/to/coins.jpg --target 2.50
```
Prints the decision as JSON and saves the annotated image to `outputs/`.

### 4. Run live on the webcam
```bash
python scripts/run_webcam.py --target 2.50
```
Prints total, status and FPS once per second. `Ctrl+C` to stop.

### 5. Evaluate
```bash
python scripts/evaluate.py --data data/coins/data.yaml        # mAP, precision, recall
python scripts/evaluate.py --piles data/my_piles.csv          # exact-total accuracy
```

### 6. Test the decision rules
```bash
python -m pytest tests
```

---

## Results (trained on the Jetson)

**Dataset:** Roboflow Universe `snap-inc-guvc3/us-coins-ruajo`, version 1
(130 images after augmentation, 640×640, classes: penny, nickel, dime, quarter).
**Training:** YOLOv8n, 30 epochs, batch 8, image size 640, Jetson GPU.

| Class | mAP@0.5 |
|---|---|
| **All** | **0.826** |
| Penny | 0.925 |
| Quarter | 0.948 |
| Dime | 0.893 |
| Nickel | 0.537 |

Overall mAP@0.5:0.95 = 0.674. Inference ≈ 59 ms per image on the Jetson.

### Example run
```bash
python scripts/run_image.py data/coins/test/images/<image>.jpg --target 1.00
```
```json
{
  "counts": {"penny": 10, "nickel": 0, "dime": 5, "quarter": 3},
  "total": "$1.35",
  "status": "SPREAD_OUT",
  "color": "yellow",
  "message": "Spread coins out - 9 unsure coin(s)",
  "unsure_count": 9,
  "is_final": false
}
```
Several coins were detected with only 50–70 % confidence, so Rule 3 held back the
final total and asked the user to spread the coins out.

![Example result](outputs/result_example.jpg)

Training curves: `outputs/training_results.png` · Confusion matrix: `outputs/confusion_matrix.png`

### Observations
- Pennies are detected most reliably (distinct copper color).
- Nickels are the weakest class and are often confused with quarters and dimes
  (similar silver color); the confusion matrix shows this.
- Some coins in busy scenes are missed. The dataset is small (50 original photos),
  so the next step is adding my own labeled webcam photos and training longer.

## Frontend (Streamlit web app)

`app.py` is a web page that runs on the Jetson and is opened from the laptop's browser.
It calls the backend (`CoinPipeline.process_frame`) for every photo.

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.fileWatcherType none
```
`--server.fileWatcherType none` avoids a segmentation fault on the Jetson (Streamlit's file
watcher clashes with the PyTorch libraries). If Streamlit fails with
`cannot import name '_message' from 'google.protobuf.pyext'`, run
`pip install --force-reinstall --no-deps "protobuf==5.29.5"`.

Open **http://192.168.55.1:8501** (USB cable) in the laptop's browser.

**Controls (sidebar)**
- **Input:** upload a photo, take a photo with the laptop camera, or capture a frame from the Jetson USB webcam
- **Target amount ($):** turns on Rule 1 ("You have enough!" / "You need $X more")
- **Minimum confidence** and **"Sure" confidence** sliders: change which detections are ignored or marked unsure (Rule 3)
- **Model file:** path to the trained weights (default `models/coinsense_best.pt`)

**What the page shows**
- the photo with a colored box and label on each coin (grey `?` = unsure)
- the **total in big text** and the difference from the target
- a colored **status banner** (green = enough / counted, red = need more, yellow = spread coins out, grey = no coins)
- a **count table** (count and value per coin type), number of coins / unsure coins / overlaps
- "roll ready" messages (Rule 2)
- **count history**: save results and download them as CSV
- the raw backend JSON (expandable)

![Frontend](outputs/frontend_screenshot.png)

## Example output format (`run_image.py`)
```json
{
  "counts": {"penny": 1, "nickel": 0, "dime": 1, "quarter": 1},
  "total": "$0.36",
  "status": "NEED_MORE",
  "color": "red",
  "message": "You need $2.14 more",
  "roll_ready": [],
  "is_final": true
}
```

---

## CoinSense 2.0 – Backend (Project 2)

Project 2 builds on the same coin detector (`models/coinsense_best.pt`, no new training) and adds:

1. **Ask CoinSense (NLP)** – the user types a question like *"Do I have enough for laundry? It's $3"*
   and gets a short answer.
2. **Before / After** – compare two photos and report which coins were added or removed.

### Extra setup on the Jetson
Ollama runs in its own container (`ollama`, port 11434), so it is reached from `jetson_labs_dev`
at `http://localhost:11434`.
```bash
# on the Jetson (not inside jetson_labs_dev)
docker start ollama
docker exec -it ollama ollama pull llama3.2:1b

# inside jetson_labs_dev, conda env yolo_gpu
cd /home/jetson_labs/Coinsense
pip install requests
```

### How the Ask CoinSense backend works (`backend/assistant.py`)
1. **Find the amount** – text rules first (`$3`, `$2.50`, `3 bucks`, `75 cents`, `4 quarters`,
   `half a dollar`, `two dollars and fifty cents`…). Only if they find nothing is the language model
   asked to extract the amount.
2. **Apply the rules in Python** – the detector's `Decision` (counts, total, unsure coins) is compared
   with the amount. The fewest coins to add are computed with quarters → dimes → nickels → pennies.
3. **Write the answer** – only the computed numbers (FACTS) are sent to **Llama 3.2 1B** on Ollama,
   which rewords them as a friendly sentence. The model never does the math. If it is slower than
   10 seconds, fails, or uses any dollar amount that is not in the FACTS, the fixed template answer is
   used instead.

| Rule | Condition | Answer |
|---|---|---|
| No coins | nothing detected | grey – "No coins detected…" |
| **Rule 3 – check the count first** | unsure coin or overlapping coins | yellow – "I'm not sure about 3 coins. Please spread them out…" |
| No amount | no amount in the question | grey – total + "Tell me how much you need…" |
| **Rule 1 – answer the question** | total ≥ amount | green – "Yes, you have $X, that's enough…" |
| | total < amount | red – "You need $X more. Try adding 4 quarters and 2 dimes." |

### Before / After (`backend/compare.py`) – Rule 2
Counts of the two photos are subtracted per coin type:
- coins went **up** only → green "You added 2 quarters and 1 dime (+$0.60)"
- any coin type went **down** → red "Coins missing: …"
- nothing changed → grey "No change"
- if either photo has unsure/overlapping coins, the message says to check that photo (Rule 3).

### How to run
```bash
python scripts/ask_photo.py data/samples/coins_1.jpg "Do I have enough for laundry? It's $3"
python scripts/compare_photos.py before.jpg after.jpg
python scripts/evaluate_assistant.py          # add --llm to use the model when the rules fail
python -m pytest tests
```
Or open **`backend_demo.ipynb`** in JupyterLab and run all cells.

### Results so far (run on the Jetson, `backend_demo.ipynb`)
- **Ollama + llama3.2:1b:** available from `jetson_labs_dev` at `localhost:11434`.
- **Amount finder:** 30 / 30 test questions correct with the text rules alone
  (`data/test_questions.csv`, goal ≥ 90%), < 1 ms per question.
- **Answer time:** about 5 s for the first question (the model loads into memory), then
  0.4–1.5 s per question – within the 5-second goal.
- **Tests:** 20 passing (9 Project 1 + 11 CoinSense 2.0).

**Example (`data/samples/coins_1.jpg`):** the detector found 3 pennies, 2 dimes and 3 quarters
($0.98) with 3 unsure coins, so Rule 3 applied and every question was answered with
*"I'm not sure about 3 coins. Please spread them out and try again."*

### Observations
- In the first run the language model shortened the Rule 3 warning to just *"You have $0.98."*
  and answered *"How much money is here?"* with only *"$0.98"*. Warnings (Rule 3, no coins) are now
  always shown word for word, and the model's wording is only kept if it still contains the key
  facts (the amount still needed, "enough", or the request for an amount); otherwise the template
  answer is used.
- The before/after message first showed the net change next to the missing coin
  (*"1 quarter (+$0.10)"*). It now shows the value of the missing coins, the added coins and the
  net change separately: *"Coins missing: 1 quarter (-$0.25); added … (+$0.35); net +$0.10"*.
- The Project 1 detector still misses some coins (in `coins_1.jpg` several quarters were not
  found), so answers can only be as good as the count. Next: my own before/after photo pairs for
  the change-detection evaluation, and more training photos.

---

## CoinSense 2.0 – Frontend (Project 2)

`app.py` was extended with the two new features. It still runs on the Jetson and is opened from
the laptop's browser:
```bash
docker start ollama                     # on the Jetson, outside jetson_labs_dev
# inside jetson_labs_dev, conda env yolo_gpu, in /home/jetson_labs/Coinsense
python run_app.py
```
Open **http://192.168.55.1:8501**.

`run_app.py` starts CUDA in the main thread and then launches Streamlit. Running
`streamlit run app.py` directly crashed with a segmentation fault as soon as a photo was
processed: the fault handler showed it inside `torch.cuda.is_available()`, called for the first
time from Streamlit's script thread. Starting CUDA first in the main thread fixes it.

**Tab 1 – 🪙 Count & Ask**
- Input: upload a photo, a sample photo from `data/samples/`, the laptop camera, or the Jetson USB webcam
- Project 1 results stay: photo with coin boxes, total, colored status banner, count table,
  coins / unsure / overlaps, roll-ready messages, count history with CSV download
- **Ask CoinSense box:** type a question (or click an example) and the answer appears as a chat
  message with a colored banner (green = enough, red = need more, yellow = spread coins out,
  grey = no amount / no coins). Under each answer: the amount found, the coins to add, whether the
  sentence was worded by Llama 3.2 or is the template answer, and the time it took.
  A new photo starts a new conversation.

**Tab 2 – 🔁 Before / After**
- Upload a **Before** and an **After** photo (or tick "Use the two sample photos")
- Colored banner with the change (green = coins added, red = coins missing, grey = no change,
  yellow = check the photos), both annotated photos side by side, the totals and the change, and a
  table with the +/– for each coin type

**Sidebar**
- Minimum / "sure" confidence sliders (Rule 3), optional target amount (Project 1 Rule 1)
- **Language model:** shows whether Ollama + llama3.2:1b is running; a switch turns the model's
  wording on or off (off = template answers only)

![CoinSense 2.0 – Count & Ask](outputs/frontend2_ask.png)

![CoinSense 2.0 – Before / After](outputs/frontend2_compare.png)

## Next stage
Final presentation: live demo on the Jetson (coins under the webcam, ask a question, add coins and
compare), evaluation with my own before/after photo pairs, and more training photos for nickels.
