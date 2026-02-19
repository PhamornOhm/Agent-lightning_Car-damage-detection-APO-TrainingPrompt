"""
Agent Lightning - Runner (Worker)
==================================
รันใน Terminal 2

Runner ทำหน้าที่:
1. เชื่อมต่อกับ LightningStore server
2. ดึง tasks จาก queue (dequeue_rollout)
3. รัน Agent กับ task
4. ส่ง results กลับไปยัง Store

Usage:
    source venv/bin/activate
    python run_runner.py
"""

from dotenv import load_dotenv
load_dotenv()

import agentlightning as agl
from agentlightning import LitAgent, LitAgentRunner, NamedResources, Rollout, RolloutRawResult
from openai import OpenAI
import os
import asyncio
import json
import opentelemetry.trace as trace

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY")
)

tracer = trace.get_tracer("football_agent")

class FootballAgent(LitAgent[str]):
    """
    Football Analysis Agent - inherit from LitAgent
    
    Task type is str (JSON string containing match data)
    """
    
    def rollout(self, task: str, resources: NamedResources, rollout: Rollout) -> RolloutRawResult:
        try:
            task_data = json.loads(task)
        except:
            task_data = {"question": task}
        
        # 1. Prepare Prompt Span
        with tracer.start_as_current_span("prepare_prompt") as span:
            match_context = task_data.get("match_context", "")
            question = task_data.get("question", "")
            ground_truth = task_data.get("ground_truth_winner", "")
            
            prompt_template = resources.get("prompt_template", "คุณคือผู้เชี่ยวชาญด้านฟุตบอล")
            if hasattr(prompt_template, 'format'):
                system_prompt = prompt_template.format(context="Football Analysis")
            else:
                system_prompt = str(prompt_template)
            
            user_prompt = f"""สถิติก่อนแข่ง: {match_context}

คำถาม: {question}"""
            
            # Record prompt attributes
            span.set_attribute("system_prompt", system_prompt)
            span.set_attribute("user_prompt", user_prompt)
        
        score = 0.0
        try:
            # 2. Call LLM Span
            with tracer.start_as_current_span("call_llm") as span:
                # เรียก LLM
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ]
                )
                answer = response.choices[0].message.content.strip()
                
                # Record response attributes
                span.set_attribute("llm_response", answer)
                span.set_attribute("model", "llama-3.3-70b-versatile")
                
                print(f"\n{'='*60}")
                print(f"[Rollout] 📝 คำถาม: {question}")
                print(f"[Rollout] 💬 คำตอบ:")
                print(answer)
                print(f"{'='*60}\n")
            
            # คำนวณ reward
            if len(answer) > 50:
                if ground_truth and ground_truth.lower() in answer.lower():
                    score = 1.0
                else:
                    score = 0.5
            else:
                score = 0.0
                
        except Exception as e:
            print(f"[Rollout] Error: {e}")
            score = 0.0
        
        return score


async def main():
    print("Starting Runner (Worker)...")
    print("Connecting to Store at http://localhost:4747")
    
    store = agl.LightningStoreClient("http://localhost:4747")
    
    agent = FootballAgent()
    
    runner = LitAgentRunner[str](tracer=agl.OtelTracer())
    
    print(" Runner ready! Waiting for tasks...")
    print(" Press Ctrl+C to stop\n")
    
    with runner.run_context(agent=agent, store=store):
        await runner.iter() 

if __name__ == "__main__":
    asyncio.run(main())
