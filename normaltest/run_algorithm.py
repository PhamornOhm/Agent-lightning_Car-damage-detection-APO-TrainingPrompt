"""
Agent Lightning - Algorithm (Training Controller)
==================================================
รันใน Terminal 3

Algorithm ทำหน้าที่:
1. กำหนด prompt templates ที่จะทดสอบ
2. ส่ง tasks ไปยัง Store (enqueue_rollout)
3. รอ Runner ประมวลผล
4. ดึง results และ rewards
5. หา prompt ที่ดีที่สุด

Usage:
    source venv/bin/activate
    python run_algorithm.py
"""

from dotenv import load_dotenv
load_dotenv()

import agentlightning as agl
from agentlightning import find_final_reward, PromptTemplate
import asyncio
import json



TRAIN_DATASET = [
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
    }
]


PROMPTS_TO_TEST = [
    "คุณคือผู้เชี่ยวชาญด้านฟุตบอล วิเคราะห์ข้อมูลและตอบคำถามจากสถิติที่ได้รับ. Context: {context}",
    "คุณคือนักวิเคราะห์ฟุตบอลระดับโลก พิจารณา xG, ฟอร์ม 5 นัดหลัง และสภาพตัวผู้เล่น สรุปผลว่าใครจะชนะ. Context: {context}",
    "คุณคือ AI ที่เชี่ยวชาญการทำนายผลฟุตบอล วิเคราะห์อย่างละเอียดและสรุปสกอร์. Context: {context}",
]


async def find_best_prompt(store, prompts_to_test, tasks):
    """
    Algorithm หลัก - หา prompt ที่ดีที่สุดจากการทดสอบทุก combination
    """
    results = []
    
    for prompt_idx, prompt_text in enumerate(prompts_to_test):
        print(f"\n{'='*60}")
        print(f"[Algo] Testing Prompt {prompt_idx + 1}/{len(prompts_to_test)}")
        print(f"[Algo] Template: '{prompt_text[:50]}...'")
        
        prompt_template = PromptTemplate(
            template=prompt_text,
            engine="f-string" 
        )
        resources_update = await store.add_resources(
            resources={"prompt_template": prompt_template}
        )
        print(f"[Algo] Resources updated (ID: {resources_update.resources_id})")
        
        prompt_rewards = []
        
        for task_idx, task in enumerate(tasks):
            task_input = json.dumps(task, ensure_ascii=False)
            print(f"\n[Algo] Task {task_idx + 1}/{len(tasks)}: {task['question'][:40]}...")
            
            rollout = await store.enqueue_rollout(
                input=task_input,
                resources_id=resources_update.resources_id,
            )
            print(f"[Algo] Queued rollout: {rollout.rollout_id}")
            
            print(f"[Algo] Waiting for Runner to process...")
            await store.wait_for_rollouts(rollout_ids=[rollout.rollout_id])
            
            completed_rollout = await store.get_rollout_by_id(rollout.rollout_id)
            spans = await store.query_spans(rollout.rollout_id)
            
            try:
                final_reward = find_final_reward(spans)
            except:
                final_reward = 0.0
            print(f"[Algo] Completed! Reward: {final_reward}")
            
            prompt_rewards.append(final_reward if final_reward else 0.0)
        
        avg_reward = sum(prompt_rewards) / len(prompt_rewards) if prompt_rewards else 0
        results.append((prompt_text, avg_reward))
        print(f"\n[Algo] Prompt {prompt_idx + 1} Average Reward: {avg_reward:.2f}")
    
    print(f"\n{'='*60}")
    print(f"[Algo] All Results:")
    for i, (prompt, reward) in enumerate(results):
        print(f"  {i+1}. Reward: {reward:.2f} - '{prompt[:40]}...'")
    
    best_prompt, best_reward = max(results, key=lambda x: x[1])
    print(f"\n [Algo] Best Prompt: '{best_prompt[:50]}...'")
    print(f" [Algo] Best Reward: {best_reward:.2f}")
    
    return best_prompt, best_reward


async def main():
    print(" Starting Algorithm (Training Controller)...")
    print(" Connecting to Store at http://localhost:4747\n")
    
    store = agl.LightningStoreClient("http://localhost:4747")
    
    print(" Starting Training Loop...")
    print(f" Testing {len(PROMPTS_TO_TEST)} prompts on {len(TRAIN_DATASET)} tasks\n")
    
    best_prompt, best_reward = await find_best_prompt(
        store=store,
        prompts_to_test=PROMPTS_TO_TEST,
        tasks=TRAIN_DATASET
    )
    
    print(f"\n Training Complete!")
    print(f" Best prompt saved. You can now use it in production.")


if __name__ == "__main__":
    asyncio.run(main())
