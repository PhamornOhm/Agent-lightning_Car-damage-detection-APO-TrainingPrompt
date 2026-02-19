import os
import io
import sys
import json
import asyncio
import base64
import random
import logging
import difflib
from typing import TypedDict, List, Optional

import csv
import requests
from PIL import Image
from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv

import re
from typing import cast

from agentlightning import Trainer, PromptTemplate, setup_logging
from agentlightning.algorithm.apo import APO
from agentlightning.adapter import TraceToMessages
from agentlightning.litagent import rollout
from agentlightning.types import Dataset
from agentlightning.execution.client_server import ClientServerExecutionStrategy

# ========================================
# 1. Configuration & Setup
# ========================================

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

if not os.environ.get("OPENROUTER_API_KEY"):
    print("Error: OPENROUTER_API_KEY not found in .env")
    print("Please set OPENROUTER_API_KEY=sk-or-v1-xxxxx")
    sys.exit(1)

import datetime

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'car_dataset_balanced.json')
TOKEN_LOG_FILE = os.path.join(BASE_DIR, 'token_log_car.jsonl')
BEST_PROMPT_PATH = os.path.join(BASE_DIR, 'best_prompt_car.txt')

def setup_process_logging():
    """Setup detailed file logging for the APO process with timestamped filename."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(BASE_DIR, f"training_{timestamp}.log")
    
    # Use 'a' mode to append to the file
    file_handler = logging.FileHandler(log_filename, mode='a', encoding='utf-8')
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    
    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)
    root_logger.setLevel(logging.INFO) # Capture INFO logs from library
    print(f"All process and console logs will be saved to: {log_filename}")
    return log_filename



# ========================================
# 2. Data Structures
# ========================================

class CarDamageTask(TypedDict):
    """Data structure for car damage detection task."""
    image_url: str
    license_plate: str
    ai_response: str        # Previous AI response (reference)
    human_feedback: str     # Ground truth feedback from human


# ========================================
# 3. Helper Functions (Image & Data)
# ========================================

def load_dataset() -> List[CarDamageTask]:
    """Load dataset from JSON file (supports both flat and pre-split format)."""
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset file not found: {DATASET_PATH}")
        print("Please run: python augment_dataset.py")
        sys.exit(1)

    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Pre-split format (from augment_dataset.py)
    if isinstance(data, dict) and 'train' in data:
        print(f"Loaded pre-split dataset:")
        print(f"  Train: {len(data['train'])} | Val: {len(data['val'])} | Test: {len(data['test'])}")
        return data

    # Flat format (legacy)
    print(f"Loaded dataset: {len(data)} entries")
    return data


def split_dataset(data, train_ratio=0.70, val_ratio=0.15):
    """Split dataset. Uses pre-split if available, otherwise random split."""
    # Pre-split format → ใช้เลย ไม่ต้อง split ใหม่
    if isinstance(data, dict) and 'train' in data:
        train = data['train']
        val = data['val']
        test = data['test']
        print(f"Using pre-split: Train={len(train)} | Val={len(val)} | Test={len(test)}")
        return train, val, test

    # Legacy: random split (fallback)
    random.seed(42)
    shuffled = data.copy()
    random.shuffle(shuffled)
    
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val:]
    
    print(f"Dataset Split: Train={len(train)} | Val={len(val)} | Test={len(test)}")
    return train, val, test

IMAGE_CACHE = {}

def download_and_encode_image(image_url: str, max_size: int = 768) -> Optional[str]:
    """
    Download image from URL or load from local file, resize, and encode to base64.
    Supports both remote URLs and local file paths (for augmented images).
    """
    if image_url in IMAGE_CACHE:
        return IMAGE_CACHE[image_url]

    try:
        # Local file support (for augmented images)
        if os.path.isfile(image_url):
            img = Image.open(image_url)
        else:
            response = requests.get(image_url, timeout=15)
            response.raise_for_status()
            img = Image.open(io.BytesIO(response.content))

        # Start resize logic
        if max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        # Convert to RGB if needed (handling PNG alpha channel)
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')

        # Encode to base64
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=85)
        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

        IMAGE_CACHE[image_url] = img_base64
        return img_base64

    except Exception as e:
        print(f"Failed to load image {image_url}: {e}")
        return None


def get_openrouter_client():
    """Create OpenAI-compatible client for OpenRouter."""
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        timeout=60.0,
    )


# ========================================
# 4. Prompts & Scoring
# ========================================

def baseline_prompt() -> PromptTemplate:
    """Optimized Thai prompt for Gemini 2.5 Flash - Balanced length."""
    return PromptTemplate(
        template="""
คุณคือผู้ตรวจสอบรถยนต์ที่ระมัดระวังมาก (Conservative Inspector)

 สำคัญ: สมมติฐานเริ่มต้น = ไม่มีความเสียหาย
รถส่วนใหญ่ปกติ รายงาน DAMAGE เฉพาะเมื่อมั่นใจ 100% เท่านั้น

เกณฑ์การรายงาน DAMAGE (ต้องชัดเจนมาก):
✓ รอยบุบ: เส้นแสงสะท้อนหักงอแบบฉับพลัน ไม่ใช่ส่วนโค้งปกติ
✓ รอยขีดข่วน: เส้นคมชัด กินลึกเนื้อสี ไม่ใช่คราบบนผิว
✓ รอยแตก: วัสดุแยกออกจริงๆ มองเห็นชัดเจน

สิ่งที่ต้องระวัง (ห้ามรายงานเป็น DAMAGE):
✗ เงาสะท้อนต้นไม้ ตึก หรือคน บนตัวรถ
✗ คราบสกปรก คราบดิน โคลน (ขอบฟุ้ง)
✗ ส่วนเว้าโค้งของตัวรถ (body curve)
✗ ลวดลาย เส้นดีไซน์ของรถ
✗ เงาจากมุมแสง

ขั้นตอนการตรวจสอบ:
1. หาบริเวณที่น่าสงสัย
2. ตรวจสอบ: เส้นแสงมีการหักงอกะทันหันหรือไม่?
3. ยืนยัน: ไม่ใช่คราบสกปรก/เงา/ดีไซน์?
4. ตัดสินใจตามหลักฐานที่พบ: หากพบความเสียหายชัดเจน ให้ระบุ DAMAGE ถ้าไม่พบหรือเป็นเพียงรอยเปื้อน ให้ระบุ NO_DAMAGE

กฎสำคัญ: ไม่แน่ใจ = ไม่มีความเสียหาย

วิเคราะห์รถคันนี้: {context}

รูปแบบคำตอบ (ต้องทำตามนี้เท่านั้น):
Decision: [DAMAGE หรือ NO_DAMAGE]
Confidence: [0.00-1.00]
Location: [ตำแหน่งเฉพาะ หรือ NONE]
Type: [รอยบุบ/รอยขีดข่วน/รอยแตก/NONE]
Evidence: [อธิบายสั้นๆ 1 ประโยค]
""",
        engine="f-string"
    )

def parse_ground_truth(feedback: str, task: dict = None) -> Optional[str]:
    """Parse ground truth from human feedback or explicit ground_truth field."""
    # Check explicit ground_truth field first
    if task and 'ground_truth' in task:
        gt = task['ground_truth'].upper()
        if gt in ('DAMAGE', 'NO_DAMAGE'):
            return gt

    feedback_lower = feedback.lower()

    no_damage_signals = [
        'ไม่ใช่', 'ไม่มี', 'ปกติ', 'คราบ',
        'สกปรก', 'โคลน', 'เงา', 'แสงสะท้อน', 'ดีไซน์',
        'ส่วนเว้า', 'โค้ง', 'นูน', 'รูปแบบ',
        'ฝน', 'ยาง', 'ละออง', 'เลอะ'
    ]

    damage_signals = [
        'รอยบุบ', 'แตก', 'เสียหาย',
        'บุบ', 'ฉีก', 'ร้าว',
        'ขีดข่วน', 'ถลอก', 'ขูด', 'เผยอ'
    ]

    # เช็ค NO_DAMAGE ก่อน
    if any(s in feedback_lower for s in no_damage_signals):
        return "NO_DAMAGE"

    if any(s in feedback_lower for s in damage_signals):
        return "DAMAGE"

    return None

def compute_score(ai_answer: str, task: CarDamageTask) -> float:
    """
    Compute reward by parsing Decision field directly.
    
    Reward Matrix:
    - TN (True Negative):  +1.0  (ถูก: ไม่มีความเสียหาย)
    - TP (True Positive):  +1.2  (ถูก: มีความเสียหาย - boost เพราะ rare)
    - FP (False Positive): -1.0  (ผิด: บอกว่ามีแต่ไม่มี - penalty หนัก)
    - FN (False Negative): -0.5  (ผิด: พลาดไม่เจอ)
    - Invalid Format:      -0.5  (ไม่ตอบตาม format)
    """
    feedback = task.get('human_feedback', '')
    if not feedback:
        return 0.5

    # === Step 1: Parse AI Decision ===
    decision_match = re.search(r"Decision:\s*(DAMAGE|NO_DAMAGE)", ai_answer, re.IGNORECASE)
    
    if not decision_match:
        # ตอบไม่ตาม format → ลงโทษ
        print(f"[Reward] Format Error: No valid Decision field found")
        return -0.5
    
    ai_decision = decision_match.group(1).upper()

    # === Step 2: Parse Ground Truth ===
    ground_truth = parse_ground_truth(feedback, task)
    
    if ground_truth is None:
        print(f"[Reward] Cannot parse ground truth from feedback")
        return 0.0

    # === Step 3: Reward Matrix ===
    if ground_truth == "NO_DAMAGE":
        if ai_decision == "NO_DAMAGE":
            score = 1.0  # TN (True Negative)
            print(f"[Reward] TN = {score}")
        else:
            score = -1.0  # FP (False Positive)
            print(f"[Reward] FP = {score}")
    else:
        # Ground Truth = DAMAGE
        if ai_decision == "DAMAGE":
            score = 1.2  # TP (True Positive) - boost เพราะ rare
            print(f"[Reward] TP = {score}")
        else:
            score = -0.7  # FN (False Negative)
            print(f"[Reward] FN = {score}")

    return score


# ========================================
# 5. Agent Implementation
# ========================================

@rollout
def car_damage_agent(task: CarDamageTask, prompt_template: PromptTemplate) -> float:
    """
    Main agent function executed during APO rollout.
    Decorated with @rollout to capture traces for gradient optimization.
    """
    client = get_openrouter_client()

    try:
        system_prompt = prompt_template.format(
            context="Car Damage Inspection Task"
        )
    except Exception:
        system_prompt = prompt_template.template.replace('{context}', 'Car Damage Inspection Task')

    user_content = [
        {"type": "text", "text": "ช่วยตรวจสอบความเสียหายของรถคันนี้หน่อย"}
    ]

    # Add Image
    img_base64 = download_and_encode_image(task['image_url'])
    if img_base64:
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}
        })
    else:
        print(f"[Agent] Failed to load image: {task.get('image_url', '')[:50]}")
        return 0.0

    try:
        # Call Vision Model via OpenRouter
        response = client.chat.completions.create(
            model="google/gemini-2.5-flash",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.0,
            max_tokens=500,
        )
        answer = response.choices[0].message.content.strip()

        # Log Token Usage
        token_in = response.usage.prompt_tokens if response.usage else 0
        token_out = response.usage.completion_tokens if response.usage else 0
        
        try:
            with open(TOKEN_LOG_FILE, 'a', encoding='utf-8') as f:
                f.write(json.dumps({"in": token_in, "out": token_out}) + '\n')
        except Exception:
            pass

        print(f"[Agent] Plate: {task.get('license_plate', 'N/A')}")
        print(f"[Agent] AI Answer: {answer[:100]}...")
        
        score = compute_score(answer, task)
        print(f"[Agent] Score: {score}")

        return score

    except Exception as e:
        print(f"[Agent] API Error: {e}")
        return 0.0


# ========================================
# 6. Main Execution Logic
# ========================================

def run_apo_training(current_log_file=None):
    """Execute the full APO training loop."""
    print("Starting APO for Car Damage Detection")
    print("========================================")
    print("Goal: Optimize system prompt for car damage detection using Vision API")
    print("Model: google/gemini-2.5-flash (OpenRouter)")
    
    # Load Data with 3-way split
    all_data = load_dataset()
    train_data, val_data, test_data = split_dataset(all_data)

    # Initialize APO Algorithm
    apo_client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        timeout=120.0,
    )

    algo = APO[CarDamageTask](
        apo_client,
        gradient_model="google/gemini-2.5-flash",
        apply_edit_model="google/gemini-2.5-flash",
        val_batch_size=min(len(val_data), 12),       # Use full validation set (max 36)
        gradient_batch_size=min(len(train_data), 8), # Stable Feedback
        beam_width=3,                                # No branching (Fastest)
        branch_factor=3,                             # 1 variant (Cheapest)
        beam_rounds=3,                               # 1 round (Quick check)
    )

    strategy = ClientServerExecutionStrategy(
        n_runners=4,                                 # Parallel execution (Fastest)
        server_port=4747,
        graceful_timeout=30.0,
    )

    trainer = Trainer(
        algorithm=algo,
        strategy=strategy,
        n_runners=1,
        initial_resources={
            "prompt_template": baseline_prompt()
        },
        adapter=TraceToMessages(),
    )

    print(f"Training Config: Rounds={algo.beam_rounds}, Beam={algo.beam_width}")
    print("Starting Training Loop...")

    try:
        trainer.fit(
            agent=car_damage_agent,
            train_dataset=cast(Dataset[CarDamageTask], train_data),
            val_dataset=cast(Dataset[CarDamageTask], val_data),
        )

        # Get best prompt from algorithm
        best_prompt = algo.get_best_prompt()
        print("\nAPO Training Complete!")
        print("Best Prompt Found:")
        print("-" * 60)
        print(best_prompt.template)
        print("-" * 60)

        with open(BEST_PROMPT_PATH, 'w', encoding='utf-8') as f:
            f.write(best_prompt.template)
        print(f"Saved to: {BEST_PROMPT_PATH}")

    except Exception as e:
        print(f"Training failed: {e}")

    print_cost_summary()
    
    try:
        if os.path.exists(BEST_PROMPT_PATH):
            with open(BEST_PROMPT_PATH, 'r', encoding='utf-8') as f:
                best_prompt_content = f.read()
            
            baseline_content = baseline_prompt().template
            
            # Pass test_data for final evaluation
            asyncio.run(generate_training_report(baseline_content, best_prompt_content, test_data, current_log_file))
    except Exception as e:
        print(f"Evaluation failed: {e}")


def print_cost_summary():
    """Calculate and print estimated cost."""
    if not os.path.exists(TOKEN_LOG_FILE):
        return

    total_in = 0
    total_out = 0
    calls = 0

    with open(TOKEN_LOG_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                d = json.loads(line)
                total_in += d.get('in', 0)
                total_out += d.get('out', 0)
                calls += 1
            except (json.JSONDecodeError, KeyError, ValueError):
                pass

    cost_usd = (total_in / 1e6 * 0.15) + (total_out / 1e6 * 0.60)
    cost_thb = cost_usd * 34

    print("\nToken Usage Summary (Gemini 2.5 Flash)")
    print("========================================")
    print(f"Total Input:  {total_in:,}")
    print(f"Total Output: {total_out:,}")
    print(f"API Calls:    {calls}")
    print(f"Est. Cost:    ${cost_usd:.4f} (~{cost_thb:.2f} THB)")
    print("========================================")


def test_single_image(index: int = 0):
    """Run a single test case to verify setup."""
    print("Testing single image inference...")
    
    data = load_dataset()
    if not data: return

    task = data[index]
    print(f"Image: {task['image_url'][:60]}...")
    
   
    prompt = baseline_prompt()
    score = car_damage_agent(task, prompt)
    
    print(f"Test Score: {score}")




# ========================================
# 7. Evaluation & Reporting
# ========================================

class DualWriter:
    """Duplicate a stream (stdout/stderr) to a file and the original stream."""
    def __init__(self, original_stream, log_file):
        self.original_stream = original_stream
        self.log_file = log_file

    def write(self, message):
        self.original_stream.write(message)
        self.log_file.write(message)
        self.log_file.flush() # Force flush to catch everything immediately

    def flush(self):
        self.original_stream.flush()
        self.log_file.flush()

    def isatty(self):
        return getattr(self.original_stream, 'isatty', lambda: False)()

def setup_dual_logging(filename):
    """Setup dual logging for both stdout and stderr."""
    log_file = open(filename, "a", encoding='utf-8', buffering=1)
    
    sys.stdout = DualWriter(sys.stdout, log_file)
    sys.stderr = DualWriter(sys.stderr, log_file) 
    return log_file


def analyze_training_log(log_path):
    """Parse captured log to extract per-round scores."""
    history = []
    if not os.path.exists(log_path):
        return history
        
    current_round = None
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            # Pattern matching for APO output (adjust based on actual lib output)
            # Typically: "Round 1/4" or "Round 1:"
            round_match = re.search(r"Round\s+(\d+)", line, re.IGNORECASE)
            if round_match:
                current_round = int(round_match.group(1))
                
            
            # Match "Candidate score" or similar variations
            score_match = re.search(r"(?:Best |Candidate )?Score\s*[:=]\s*([\d\.]+)", line, re.IGNORECASE)
            if score_match and current_round is not None:
                score = float(score_match.group(1))
                # Update or add if new round
                found = False
                for item in history:
                    if item['round'] == current_round:
                        item['score'] = max(item['score'], score) # Keep best
                        found = True
                        break
                if not found:
                    history.append({'round': current_round, 'score': score})
    
    return sorted(history, key=lambda x: x['round'])

async def get_eval_response(client, image_url, prompt):
    """Get AI response for evaluation - uses base64 encoding like training agent."""
    img_base64 = download_and_encode_image(image_url)
    if not img_base64:
        return "Error: Failed to download image"

    try:
        response = await client.chat.completions.create(
            model="google/gemini-2.5-flash",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
                    ]
                }
            ],
            temperature=0.0,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"

##async def judge_response(client, ai_response, human_feedback):
##    judge_prompt = f"""
##    Compare AI Analysis vs Human Feedback.
##    
##    AI: "{ai_response}"
##    Human: "{human_feedback}"
    
##    Classify the result into exactly one category:
##    - TP (True Positive): Human says Damage, AI Correctly finds it (and correct type).
##    - TN (True Negative): Human says No Damage, AI Correctly says No Damage.
##    - FP (False Positive): Human says No Damage (or dirt/shadow), but AI says Damage.
##    - FN (False Negative): Human says Damage, but AI says No Damage.
##    - MISMATCH: Human says Damage A, AI says Damage B (Wrong Type).
    
##    Answer only with one of: TP, TN, FP, FN, MISMATCH.
##    """
##    try:
##        response = await client.chat.completions.create(
##            model="google/gemini-2.5-flash",
##            messages=[{"role": "user", "content": judge_prompt}],
##            temperature=0.0
##        )
##        return response.choices[0].message.content.strip().upper()
##    except:
##        return "ERROR"##

def classify_verdict(ai_answer: str, human_feedback: str, task: dict = None):
    """Classify AI response vs human feedback using shared parse_ground_truth."""
    decision_match = re.search(r"Decision:\s*(DAMAGE|NO_DAMAGE)", ai_answer, re.IGNORECASE)
    if not decision_match:
        return "ERROR"

    ai_decision = decision_match.group(1).upper()
    ground_truth = parse_ground_truth(human_feedback, task)

    if ground_truth is None:
        return "ERROR"

    if ground_truth == "DAMAGE":
        return "TP" if ai_decision == "DAMAGE" else "FN"
    else:
        return "TN" if ai_decision == "NO_DAMAGE" else "FP"


async def evaluate_prompt_set(name, prompt_content, data_samples, client):
    print(f"   > Evaluating '{name}' on {len(data_samples)} images...")
    
    metrics = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    results = []

    for i, item in enumerate(data_samples):
        ai_resp = await get_eval_response(client, item['image_url'], prompt_content)

        verdict = classify_verdict(ai_resp, item['human_feedback'], item)

        if verdict in metrics:
            metrics[verdict] += 1

        is_correct = verdict in ["TP", "TN"]

        results.append({
            "image_url": item['image_url'],
            "ai_response": ai_resp,
            "human_feedback": item['human_feedback'],
            "verdict": verdict,
            "is_correct": is_correct
        })

        print(f"     [{i+1}/{len(data_samples)}] {verdict} | Human: {item['human_feedback'][:30]}...")

    # ===== Metric Calculation =====
    total = len(data_samples)
    correct = metrics["TP"] + metrics["TN"]
    accuracy = (correct / total) * 100 if total > 0 else 0

    precision = (
        metrics["TP"] / (metrics["TP"] + metrics["FP"])
        if (metrics["TP"] + metrics["FP"]) > 0 else 0
    ) * 100

    recall = (
        metrics["TP"] / (metrics["TP"] + metrics["FN"])
        if (metrics["TP"] + metrics["FN"]) > 0 else 0
    ) * 100

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "metrics": metrics
    }, results


async def generate_training_report(baseline_content, best_content, test_data_list, log_filename):
    print("\n" + "="*40)
    print("STARTING FINAL EVALUATION (Baseline vs Optimized)")
    print("="*40)
    
    # Analyze History from Log
    history = analyze_training_log(log_filename)
    
    # Setup
    client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
    
    # Use Passed Test Data (Held-out Set)
    test_samples = test_data_list  # Evaluate on full test set (36 images)
    
    # 1. Evaluate Baseline
    base_stats, base_results = await evaluate_prompt_set("Baseline Prompt", baseline_content, test_samples, client)
    
    # 2. Evaluate Best
    best_stats, best_results = await evaluate_prompt_set("Optimized Prompt", best_content, test_samples, client)
    
    imp_acc = best_stats['accuracy'] - base_stats['accuracy']
    
    # 3. Write Report
    report = f"# APO Training History & Evaluation\n\n"
    
    if history:
        report += f"## 📈 Training Progression\n"
        report += f"| Round | Best Score |\n| :--- | :---: |\n"
        for item in history:
            report += f"| {item['round']} | {item['score']:.4f} |\n"
        report += "\n"
    
    report += f"## 📊 Final Performance Metrics\n"
    report += f"| Metric | Baseline | Optimized | Change |\n"
    report += f"| :--- | :---: | :---: | :---: |\n"
    
    metrics_list = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-Score", "f1")
    ]
    
    for label, key in metrics_list:
        b_val = base_stats[key]
        o_val = best_stats[key]
        diff = o_val - b_val
        icon = "🟢" if diff > 0 else "🔴" if diff < 0 else "⚪"
        report += f"| **{label}** | {b_val:.1f}% | {o_val:.1f}% | {icon} {diff:+.1f}% |\n"
        
    report += f"\n**Confusion Matrix (Optimized):** TP={best_stats['metrics']['TP']}, TN={best_stats['metrics']['TN']}, FP={best_stats['metrics']['FP']}, FN={best_stats['metrics']['FN']}\n\n"
    
    # 4. Prompt Diff
    report += f"## 🔄 Prompt Changes (Diff)\n"
    report += "Comparison between Baseline (Red) and Optimized (Green) prompts:\n\n"
    
    diff = difflib.unified_diff(
        baseline_content.splitlines(),
        best_content.splitlines(),
        fromfile='Baseline',
        tofile='Optimized',
        lineterm=''
    )
    
    diff_text = '\n'.join(list(diff))
    if diff_text:
        report += f"```diff\n{diff_text}\n```\n\n"
    else:
        report += "*No changes detected in prompt text.*\n\n"

    # 5. Full Optimized Prompt
    report += f"## 📝 Full Optimized Prompt\n"
    report += f"<details>\n<summary>Click to view full prompt text</summary>\n\n```text\n{best_content}\n```\n</details>\n\n"

    # 6. Methodology
    report += f"## 📚 Methodology & Data Confidence\n"
    report += f"**How Metrics are Calculated:**\n"
    report += f"- **Evaluation Set:** {len(test_samples)} held-out test images.\n"
    report += f"- **Ground Truth:** Human labels from `car_dataset.json`.\n"
    report += f"- **Evaluation Logic:** Deterministic rule-based parsing from Decision field.\n"
    report += f"  - **TP (True Positive):** AI correctly identifies damage.\n"
    report += f"  - **TN (True Negative):** AI correctly identifies no damage.\n"
    report += f"  - **FP (False Positive):** AI hallucinates damage (e.g. shadow/dirt).\n"
    report += f"  - **FN (False Negative):** AI misses real damage.\n\n"


    report += f"## 🔍 Detailed Logs (First 5 Samples)\n"
    for i in range(min(5, len(test_samples))):
        base_res = base_results[i]
        best_res = best_results[i]
        
        status = "SAME"
        if best_res['is_correct'] and not base_res['is_correct']: status = "IMPROVED ✅"
        if not best_res['is_correct'] and base_res['is_correct']: status = "REGRESSED ❌"
        
        report += f"### Sample {i+1} ({status})\n"
        report += f"**Ground Truth:** {base_res['human_feedback']}\n"
        report += f"- **Baseline:** {base_res['verdict']} | {base_res['ai_response'][:100]}...\n"
        report += f"- **Optimized:** {best_res['verdict']} | {best_res['ai_response'][:100]}...\n"
        report += f"[Image Link]({base_res['image_url']})\n\n"
        report += "---\n"
        
    with open("training_history.md", "w", encoding='utf-8') as f:
        f.write(report)
        
    print(f"\nREPORT SAVED: training_history.md")

    # 7. Save CSV Data
    csv_file = "evaluation_results.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Image_URL", "Ground_Truth", "Baseline_Answer", "Baseline_Verdict", "Optimized_Answer", "Optimized_Verdict", "Status"])
        
        for i in range(len(test_samples)):
            base = base_results[i]
            best = best_results[i]
            
            status = "SAME"
            if best['is_correct'] and not base['is_correct']: status = "IMPROVED"
            if not best['is_correct'] and base['is_correct']: status = "REGRESSED"
            
            writer.writerow([
                base['image_url'],
                base['human_feedback'],
                base['ai_response'],
                base['verdict'],
                best['ai_response'],
                best['verdict'],
                status
            ])
            
    print(f"DATA EXPORTED: {csv_file}")
    print(f"Accuracy: {base_stats['accuracy']:.1f}% -> {best_stats['accuracy']:.1f}%")
    print("="*40 + "\n")



if __name__ == "__main__":
    # Setup Log Capture
    current_log_file = None
    if not any(arg.startswith('--') for arg in sys.argv[1:]): # Only log full runs
        # Initialize logging and get filename
        current_log_file = setup_process_logging()
        # Also redirect stdout/stderr to this file
        setup_dual_logging(current_log_file)

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='Test run with 1 image')
    parser.add_argument('--index', type=int, default=0, help='Index for test image')
    parser.add_argument('--report-only', action='store_true', help='Generate report from existing files only')
    parser.add_argument('--log-file', type=str, default="training.log", help='Log file to analyze for report-only mode')
    
    args = parser.parse_args()

    if args.test:
        test_single_image(args.index)
    elif args.report_only:
        # Regenerate report
        target_log = args.log_file
        if os.path.exists(BEST_PROMPT_PATH):
            with open(BEST_PROMPT_PATH, 'r', encoding='utf-8') as f:
                best_prompt_content = f.read()
            baseline_content = baseline_prompt().template
            
            # Load Data and Split (to get held-out test set)
            all_data = load_dataset()
            _, _, test_data = split_dataset(all_data)
            
            asyncio.run(generate_training_report(baseline_content, best_prompt_content, test_data, target_log))
        else:
            print(f"Error: {BEST_PROMPT_PATH} not found.")
    else:
        # Main Training Run
        try:
            run_apo_training(current_log_file=current_log_file)
            # Note: run_apo_training calls generate_training_report internally now
            # so we don't need to call it again here unless we want to split logic differently.
            # But wait, run_apo_training calls it with current_log_file which might be None if not setup correctly.
            # Let's rely on run_apo_training to do it since it has access to split data variables.
                
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise

