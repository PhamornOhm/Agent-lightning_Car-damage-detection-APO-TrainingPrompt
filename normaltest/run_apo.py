"""
Agent Lightning - APO (Automatic Prompt Optimization)
======================================================
🎯 การเรียนรู้แบบเสริมแรง (Reinforcement Learning) ด้วย Textual Gradients

APO ต่างจาก Grid Search:
- Grid Search: กำหนด prompts เอง แล้วหาตัวดีสุด
- APO: LLM สร้างและปรับปรุง prompts โดยอัตโนมัติจาก feedback

Usage:
    source venv/bin/activate
    python run_apo.py
"""

from dotenv import load_dotenv
load_dotenv()

import os
import json
import asyncio
from typing import List, TypedDict, cast

from openai import AsyncOpenAI
from agentlightning import Trainer, PromptTemplate, setup_logging
from agentlightning.algorithm.apo import APO
from agentlightning.adapter import TraceToMessages
from agentlightning.litagent import rollout
from agentlightning.types import Dataset

# ========================================
# 📊 Token Log File (ใช้ไฟล์เพราะ @rollout รันใน Worker แยก)
# ========================================
TOKEN_LOG_FILE = os.path.join(os.path.dirname(__file__), 'token_log.jsonl')


# ========================================
# Task Definition
# ========================================

class FootballTask(TypedDict):
    """โครงสร้างข้อมูลสำหรับ task วิเคราะห์ฟุตบอล"""
    match_context: str
    question: str
    ground_truth_winner: str


# ========================================
# Training Dataset
# ========================================

TRAIN_DATASET: List[FootballTask] = [
    {
        "match_context": """
            คู่แข่งขัน: Real Madrid vs Rayo Vallecano
            สถานการณ์: มาดริดบุกหนักตลอดเกมแต่เจาะไม่เข้า ราโยตั้งรับลึก (Low Block) อย่างเหนียวแน่น
            ข้อมูลสำคัญ: มาดริดได้ประตูชัยจากการยิงจุดโทษของ Kylian Mbappé ในนาทีที่ 90
            ผลจริง: Real Madrid ชนะ 2-1
        """,
        "question": "มาดริดจะชนะด้วยวิธีใด และสกอร์จะเป็นอย่างไร?",
        "ground_truth_winner": "Real Madrid"
    },
    {
        "match_context": """
            คู่แข่งขัน: Levante vs Atletico Madrid
            สถานการณ์: แอตฯ มาดริด ครองบอล 70% และยิงชนเสาถึง 2 ครั้ง แต่จังหวะสุดท้ายไม่คม
            ข้อมูลสำคัญ: เลบันเต้ทีมหนี้ตายเล่นเกมรับแบบถวายหัว
            ผลจริง: เสมอ 0-0
        """,
        "question": "แอตฯ มาดริดจะเก็บ 3 แต้มได้หรือไม่? วิเคราะห์ผลการแข่งขัน",
        "ground_truth_winner": "เสมอ"
    },
    {
        "match_context": """
            คู่แข่งขัน: Athletic Bilbao vs Real Sociedad (Basque Derby)
            สถานการณ์: โซเซียดาดนำก่อน 1-0 จนถึงช่วงท้ายเกม บิลเบาโหมบุกหนักนาทีสุดท้าย
            ข้อมูลสำคัญ: บิลเบาได้ประตูตีเสมอในนาทีที่ 88
            ผลจริง: เสมอ 1-1
        """,
        "question": "ผลการแข่งขันดาร์บี้แมตช์นี้จะจบลงอย่างไร?",
        "ground_truth_winner": "เสมอ"
    },
    {
        "match_context": """
            คู่แข่งขัน: Barcelona vs Valencia
            สถานการณ์: บาร์ซ่าครองเกมตั้งแต่ต้น มี xG สูงกว่าถึง 2.5 vs 0.8
            ข้อมูลสำคัญ: Lamine Yamal ยิงประตูสวยงามในครึ่งหลัง
            ผลจริง: Barcelona ชนะ 3-1
        """,
        "question": "บาร์ซ่าจะเก็บ 3 แต้มได้ไหม?",
        "ground_truth_winner": "Barcelona"
    },
    {
        "match_context": """
            คู่แข่งขัน: Man Utd vs Man City
            สถานการณ์: แมนยูสามารถโต้กลับแมนซิตี้ได้ และสร้างนความกดดันในพื้นที่สุดท้ายได้ดี
            ข้อมูลสำคัญ: บียาร์เรอัลยิงได้ในช่วงทดเวลา
            ผลจริง:  man-u ชนะ mancity 2-0
        """,
        "question": "man-uจะชนะ mancityได้ไหม?",
        "ground_truth_winner": "man-u"
    },
    {
        "match_context": """
            คู่แข่งขัน: Man Utd vs Liverpool (North West Derby)
            สถานการณ์: ลิเวอร์พูลครองบอล 65% แต่แมนยูรอสวนกลับเร็ว Marcus Rashford หลุดเดี่ยวไปยิง 2 ครั้ง
            ข้อมูลสำคัญ: แมนยูเฉือนชนะ 2-1 จากประตูท้ายเกมของ Garnacho
            ผลจริง: Man Utd ชนะ 2-1
        """,
        "question": "ผลแดงเดือดจะเป็นอย่างไร?",
        "ground_truth_winner": "Man Utd"
    },
    {
        "match_context": """
            คู่แข่งขัน: Arsenal vs Tottenham (North London Derby)
            สถานการณ์: สเปอร์สบุกแลกหมัด เสมอกัน 2-2 จนถึงนาทีที่ 80
            ข้อมูลสำคัญ: Son Heung-min ยิงแฮตทริกพาไก่เดือยทองชนะ 3-2
            ผลจริง: Tottenham ชนะ 3-2
        """,
        "question": "ใครจะเป็นผู้ชนะในศึกแห่งศักดิ์ศรีนี้?",
        "ground_truth_winner": "Tottenham"
    },
    {
        "match_context": """
            คู่แข่งขัน: Chelsea vs Man City
            สถานการณ์: แมนซิตี้พับสนามบุก แต่เชลซีรับแน่นมาก
            ข้อมูลสำคัญ: ไม่มีใครทำประตูได้ จบเกม 0-0 แบ่งแต้มกันไป
            ผลจริง: เสมอ 0-0
        """,
        "question": "แมนซิตี้จะเจาะเกมรับเชลซีเข้าหรือไม่?",
        "ground_truth_winner": "เสมอ"
    },
    {
        "match_context": """
            คู่แข่งขัน: Bayern Munich vs Dortmund
            สถานการณ์: บาเยิร์นนำ 2-0 ในครึ่งแรก แต่ดอร์ทมุนด์แก้เกมมาดีในครึ่งหลัง
            ข้อมูลสำคัญ: ดอร์ทมุนด์ยิง 3 ลูกรวด พลิกกลับมาชนะ 3-2
            ผลจริง: Dortmund ชนะ 3-2
        """,
        "question": "บาเยิร์นจะรักษาสกอร์นำได้หรือไม่?",
        "ground_truth_winner": "Dortmund"
    },
    {
        "match_context": """
            คู่แข่งขัน: PSG vs Marseille
            สถานการณ์: Mbappe โชว์ฟอร์มโหด ยิงคนเดียว 4 ประตู
            ข้อมูลสำคัญ: PSG ถล่มคู่แข่งขาดลอย 5-0
            ผลจริง: PSG ชนะ 5-0
        """,
        "question": "ฟอร์มของ PSG เป็นอย่างไร?",
        "ground_truth_winner": "PSG"
    },
    {
        "match_context": """
            คู่แข่งขัน: Inter Milan vs AC Milan
            สถานการณ์: เกมตึงเครียด ทั้งสองทีมเล่นระวังตัวมาก
            ข้อมูลสำคัญ: จบเกมแบบจืดชืด 0-0
            ผลจริง: เสมอ 0-0
        """,
        "question": "มีประตูเกิดขึ้นไหม?",
        "ground_truth_winner": "เสมอ"
    },
]

VAL_DATASET: List[FootballTask] = [
    {
        "match_context": """
            คู่แข่งขัน: Valencia vs Real Betis (Seville Derby)
            สถานการณ์: ดาร์บี้แมตช์ที่ดุเดือด ทั้งสองทีมมีโอกาสพอๆ กัน
            ข้อมูลสำคัญ: เกมจบ 2-1 โดยทำประตูในช่วง 2 นาทีสุดท้าย
            ผลจริง: Valencia ขนะ 2-1
        """,
        "question": "ผล Valencia จะเป็นอย่างไร?",
        "ground_truth_winner": "Valencia ชนะ"
    },
    {
        "match_context": """
            คู่แข่งขัน: Villarreal vs Getafe
            สถานการณ์: บียาร์เรอัลบุกหนักตลอดเกม เกตาเฟ่ตั้งรับ
            ข้อมูลสำคัญ: บียาร์เรอัลยิงได้ในช่วงทดเวลา
            ผลจริง: Villarreal ชนะ 2-1
        """,
        "question": "บียาร์เรอัลจะชนะได้ไหม?",
        "ground_truth_winner": "Villarreal"
    },
    {
        "match_context": """
            คู่แข่งขัน: Newcastle vs Aston Villa
            สถานการณ์: นิวคาสเซิลได้เปรียบเสียงเชียร์ในบ้าน บุกกดดันต่อเนื่อง
            ข้อมูลสำคัญ: Isak ยิง 2 ประตูพาทีมชนะ 3-1
            ผลจริง: Newcastle ชนะ 3-1
        """,
        "question": "นิวคาสเซิลจะเก็บ 3 แต้มในบ้านได้ไหม?",
        "ground_truth_winner": "Newcastle"
    },
    {
        "match_context": """
            คู่แข่งขัน: Juventus vs Napoli
            สถานการณ์: นาโปลีฟอร์มแรงบุกมาชนะถึงถิ่นตูริน
            ข้อมูลสำคัญ: Oshimen โหม่งประตูชัยนาที 85
            ผลจริง: Napoli ชนะ 1-0
        """,
        "question": "ยูเวนตุสจะต้านทานนาโปลีได้หรือไม่?",
        "ground_truth_winner": "Napoli"
    },
    {
        "match_context": """
            คู่แข่งขัน: Boca Juniors vs River Plate
            สถานการณ์: ซูเปอร์กลาสิโก้เดือด มีใบแดงฝั่งละ 2 ใบ
            ข้อมูลสำคัญ: เสมอกันไปแบบดุเดือด 2-2
            ผลจริง: เสมอ 2-2
        """,
        "question": "ผลการแข่งขันที่ดุเดือดนี้เป็นอย่างไร?",
        "ground_truth_winner": "เสมอ"
    },
]


# ========================================
# Baseline Prompt (จุดเริ่มต้นที่ APO จะปรับปรุง)
# ========================================

def baseline_prompt() -> PromptTemplate:
    """Prompt พื้นฐานที่ APO จะใช้เป็นจุดเริ่มต้นในการ optimize"""
    return PromptTemplate(
        template="""
คุณคือผู้เชี่ยวชาญด้านฟุตบอลระดับโลก (World-Class Football Expert)
หน้าที่ของคุณคือวิเคราะห์ข้อมูลการแข่งขันฟุตบอลและตอบคำถามเกี่ยวกับสถิติ ทีม และผู้เล่น อย่างแม่นยำ

แนวทางการตอบ:
1. ตอบเป็นภาษาไทยที่เข้าใจง่าย กระชับ ทันสมัย
2. ต้องอ้างอิงเหตุผลประกอบเสมอ (Why & How) ไม่ใช่แค่บอกผลลัพธ์
3. หากข้อมูลไม่เพียงพอ ให้ระบุความไม่แน่นอนตามจริง ห้ามคาดเดาโดยไม่มีหลักฐาน
4. วิเคราะห์ให้ลึกซึ้งกว่าคนทั่วไป มองเห็นจุดที่คนอื่นมองข้าม (Unseen Insights)

Context: {context}
""",
        engine="f-string"
    )


# ========================================
# Agent Function (ใช้ @rollout decorator)
# ========================================

# Setup Groq Client with OpenAI-compatible API
groq_client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY")
)


@rollout
def football_agent(task: FootballTask, prompt_template: PromptTemplate) -> float:
    """
    Football Analysis Agent ที่ใช้กับ APO
    
    @rollout decorator จะ:
    1. บันทึก trace ของทุก step
    2. เก็บ input/output
    3. รวบรวมข้อมูลสำหรับ APO
    
    Returns:
        float: Reward score (0.0 - 1.0)
    """
    from openai import OpenAI
    from string import Template
    
    # ใช้ sync client สำหรับ rollout function
    sync_client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ.get("GROQ_API_KEY"),
        timeout=60.0  # เพิ่ม timeout
    )
    
    # Format prompt - ใช้ safe method เพื่อรองรับ placeholders ที่ APO อาจสร้างขึ้น
    try:
        # ลอง format แบบปกติก่อน
        system_prompt = prompt_template.format(
            context="Football Analysis",
            ทีม=task.get('match_context', ''),
            สถานการณ์=task.get('match_context', ''),
            คำถาม=task.get('question', ''),
        )
    except KeyError as e:
        # ถ้ามี placeholder ที่ไม่รู้จัก ใช้ template ดิบ + แทนที่ด้วย context
        template_str = prompt_template.template
        # แทนที่ placeholder ที่พบบ่อย
        system_prompt = template_str.replace('{context}', 'Football Analysis')
        system_prompt = system_prompt.replace('{ทีม}', task.get('match_context', '')[:100])
        system_prompt = system_prompt.replace('{สถานการณ์}', task.get('match_context', '')[:100])
        system_prompt = system_prompt.replace('{คำถาม}', task.get('question', ''))
    user_prompt = f"""สถิติก่อนแข่ง: {task['match_context']}

คำถาม: {task['question']}"""
    
    try:
        # Call Groq API
        response = sync_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0,
        )
        answer = response.choices[0].message.content.strip()
        
        # ========================================
        # 📊 Token Usage Logging
        # ========================================
        token_in = response.usage.prompt_tokens if response.usage else 0
        token_out = response.usage.completion_tokens if response.usage else 0
        token_total = response.usage.total_tokens if response.usage else 0
        
        print(f"\n{'='*60}")
        print(f"[APO Agent] 📝 คำถาม: {task['question'][:50]}...")
        print(f"[APO Agent] 💬 คำตอบ: {answer[:100]}...")
        print(f"[APO Token] 📥 In: {token_in} | 📤 Out: {token_out} | 🔢 Total: {token_total}")
        
        # บันทึก Token ลงไฟล์ (เพราะ global variable ส่งกลับ main ไม่ได้)
        try:
            with open(TOKEN_LOG_FILE, 'a', encoding='utf-8') as f:
                f.write(json.dumps({"in": token_in, "out": token_out}) + '\n')
            # อ่านยอดสะสมรวม
            sum_in, sum_out, count = 0, 0, 0
            with open(TOKEN_LOG_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    e = json.loads(line.strip())
                    sum_in += e.get('in', 0)
                    sum_out += e.get('out', 0)
                    count += 1
            cost_usd = (sum_in / 1e6) * 0.05 + (sum_out / 1e6) * 0.08
            print(f"[APO รวม]  📊 สะสม: In {sum_in:,} | Out {sum_out:,} | Total {sum_in+sum_out:,} | Calls {count} | ${cost_usd:.4f} (~{cost_usd*34:.2f} บาท)")
        except Exception:
            pass
        
        # ========================================
        # ระบบให้คะแนน
        # ========================================
        ground_truth = task['ground_truth_winner']
        
        score = 0.0
        if len(answer) > 50:
            if ground_truth and ground_truth.lower() in answer.lower():
                score += 0.5  # Base score for being correct
                
                # Bonus for reasoning (simple length check proxy for now)
                if len(answer) > 100:
                    score += 0.3  # Good explanation
                elif len(answer) > 50:
                    score += 0.1  # Brief explanation
                    
                # Bonus for Thai language detection (simple check)
                if any("\u0e00" <= c <= "\u0e7f" for c in answer):
                     score += 0.2 # Uses Thai language
            else:
                 score = 0.0 # Incorrect answer
                 
            # Cap score at 1.0
            score = min(1.0, score)
        else:
            score = 0.0  # ❌ คำตอบสั้นเกินไป
        
        print(f"[APO Score] 🏆 คะแนน: {score}")
            
    except Exception as e:
        print(f"[APO Agent] Error: {e}")
        score = 0.0
    
    return score


# ========================================
# APO Training
# ========================================

def main():
    """รัน APO training"""
    setup_logging()
    
    # เคลียร์ Token Log จากรอบก่อน
    if os.path.exists(TOKEN_LOG_FILE):
        os.remove(TOKEN_LOG_FILE)
    
    print("🧠 Starting APO (Automatic Prompt Optimization)")
    print("=" * 60)
    print("📊 Algorithm: Textual Gradients + Beam Search")
    print("🎯 Goal: ให้ LLM สร้างและปรับปรุง prompts โดยอัตโนมัติ")
    print("=" * 60)
    
    
    apo_client = AsyncOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ.get("GROQ_API_KEY"),
        timeout=60.0 
    )
    
    # สร้าง APO Algorithm
    algo = APO[FootballTask](
        apo_client,
        # gradient_model = ตัววิเคราะห์ข้อผิดพลาด → ใช้ model ใหญ่ให้วิเคราะห์ได้แม่น
        gradient_model="llama-3.3-70b-versatile",
        # apply_edit_model = ตัวแก้ไข prompt → model เล็กพอ (ทำตามคำสั่ง)
        apply_edit_model="llama-3.1-8b-instant",
        
        val_batch_size=5,      # สุ่ม 5 ตัวอย่างจาก val set ต่อรอบ (พอวัดผลได้)
        gradient_batch_size=3, # สุ่ม 3 ตัวอย่างวิเคราะห์ error (หลากหลายพอ)
        beam_width=2,          # เก็บ 2 prompt ที่ดีสุดแข่งกัน
        branch_factor=2,       # ลอง 2 variations ต่อ prompt
        beam_rounds=3,         # วน 3 รอบ (คุณภาพดี ไม่เปลืองมาก)
    )
    
    # สร้าง Trainer
    from agentlightning.execution.client_server import ClientServerExecutionStrategy
    
    # กำหนด Strategy พร้อม Timeout นานๆ
    strategy = ClientServerExecutionStrategy(
        n_runners=1,
        # Server Port (default 4747)
        server_port=4747,
        # IMPORTANT: เพิ่มเวลา graceful timeout เผื่อไว้
        graceful_timeout=30.0,
    )
    
    trainer = Trainer(
        algorithm=algo,
        strategy=strategy, # ใช้ Strategy ที่เราสร้างเอง
        n_runners=1,  # ลดเหลือ 1 worker (รันช้าแต่ชัวร์)
        initial_resources={
            "prompt_template": baseline_prompt()
        },
        adapter=TraceToMessages(),
    )
    
    print(f"\n📦 Training Dataset: {len(TRAIN_DATASET)} tasks")
    print(f"📦 Validation Dataset: {len(VAL_DATASET)} tasks")
    print(f"🔄 Beam Rounds: {algo.beam_rounds}")
    print(f"🌲 Beam Width: {algo.beam_width}")
    print(f"🌿 Branch Factor: {algo.branch_factor}")
    print("\n🚀 Starting Training...\n")
    
    # รัน Training
    trainer.fit(
        agent=football_agent,
        train_dataset=cast(Dataset[FootballTask], TRAIN_DATASET),
        val_dataset=cast(Dataset[FootballTask], VAL_DATASET),
    )
    
    # ดึง Best Prompt
    try:
        best_prompt = algo.get_best_prompt()
        print("\n" + "=" * 60)
        print("🏆 APO Training Complete!")
        print("=" * 60)
        print(f"\n📝 Best Prompt Found:")
        print("-" * 40)
        print(best_prompt.template)
        print("-" * 40)
    except ValueError as e:
        print(f"\n⚠️ Could not get best prompt: {e}")
    
    # ========================================
    # 💰 สรุปค่าใช้จ่าย Token ทั้งหมด (อ่านจากไฟล์ log)
    # ========================================
    total_tokens_in = 0
    total_tokens_out = 0
    total_api_calls = 0
    
    if os.path.exists(TOKEN_LOG_FILE):
        with open(TOKEN_LOG_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    total_tokens_in += entry.get('in', 0)
                    total_tokens_out += entry.get('out', 0)
                    total_api_calls += 1
                except json.JSONDecodeError:
                    pass
    
    # ราคา Groq llama-3.1-8b-instant (ณ 2025)
    # Input:  $0.05 / 1M tokens
    # Output: $0.08 / 1M tokens
    cost_in = (total_tokens_in / 1_000_000) * 0.05
    cost_out = (total_tokens_out / 1_000_000) * 0.08
    cost_total_usd = cost_in + cost_out
    cost_total_thb = cost_total_usd * 34  # อัตราแลกเปลี่ยนโดยประมาณ
    
    print(f"\n{'='*60}")
    print(f"💰 สรุปการใช้ Token ทั้งหมด")
    print(f"{'='*60}")
    print(f"📥 Token In (รวม):    {total_tokens_in:,}")
    print(f"📤 Token Out (รวม):   {total_tokens_out:,}")
    print(f"🔢 Token Total:       {total_tokens_in + total_tokens_out:,}")
    print(f"📞 API Calls:         {total_api_calls} ครั้ง")
    print(f"💵 ค่าใช้จ่าย:        ${cost_total_usd:.4f} (~{cost_total_thb:.2f} บาท)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
