#  Agent Lightning - Football Analysis Training

โปรเจกต์ training AI Agent สำหรับวิเคราะห์ผลฟุตบอล โดยใช้ [Agent Lightning](https://microsoft.github.io/agent-lightning/) framework

##  สถาปัตยกรรม

```
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│   Terminal 1    │      │   Terminal 2    │      │   Terminal 3    │
│                 │      │                 │      │                 │
│   agl store     │◀────▶│  run_runner.py  │◀────▶│run_algorithm.py │
│   (Store)       │      │    (Worker)     │      │   (Training)    │
│   Port 4747     │      │                 │      │                 │
└─────────────────┘      └─────────────────┘      └─────────────────┘
```

##  Prerequisites

```bash
# ต้องตั้งค่า Groq API Key ใน .env
GROQ_API_KEY=your_api_key_here
```

##  วิธีใช้งาน

### ขั้นตอนที่ 1: Start Store (Terminal 1)

```bash
cd ~/Agents_Lighting
./run_store.sh
```

หรือ

```bash
source venv/bin/activate
agl store
```

 ควรเห็น: `INFO: Uvicorn running on http://localhost:4747`

---

### ขั้นตอนที่ 2: Start Runner (Terminal 2)

```bash
cd ~/Agents_Lighting
source venv/bin/activate
python run_runner.py
```

ควรเห็น: `Runner ready! Waiting for tasks...`

---

### ขั้นตอนที่ 3: Run Algorithm (Terminal 3)

```bash
cd ~/Agents_Lighting
source venv/bin/activate
python run_algorithm.py
```

 ควรเห็น:

- `[Algo] Testing Prompt 1/3...`
- `[Rollout] LLM returned: ...` (ใน Terminal 2)
-  `Best Prompt: ...`

---

##  ไฟล์หลัก


| ไฟล์               | หน้าที่                       |
| ------------------ | ----------------------------- |
| `run_store.sh`     | Start LightningStore server   |
| `run_runner.py`    | Worker ที่รัน Agent กับ tasks |
| `run_algorithm.py` | Algorithm ที่หา best prompt   |
| `config.yaml`      | Configuration                 |


##  การ Customize

### เพิ่ม Training Data

แก้ไข `TRAIN_DATASET` ใน `run_algorithm.py`:

```python
TRAIN_DATASET = [
    {
        "match_context": "ข้อมูลการแข่งขัน...",
        "question": "คำถาม...",
        "ground_truth_winner": "คำตอบที่ถูกต้อง"
    },
    # เพิ่มได้เรื่อยๆ
]
```

### เพิ่ม Prompt Templates

แก้ไข `PROMPTS_TO_TEST` ใน `run_algorithm.py`:

```python
PROMPTS_TO_TEST = [
    "Prompt template 1... {context}",
    "Prompt template 2... {context}",
]
```

##  เอกสารเพิ่มเติม

- [Agent Lightning Docs](https://microsoft.github.io/agent-lightning/)
- [Write First Algorithm Tutorial](https://microsoft.github.io/agent-lightning/stable/how-to/write-first-algorithm/)


