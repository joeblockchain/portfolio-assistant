# AI Portfolio Assistant

A tool-calling AI agent that lets recruiters explore Joe's background, skills, projects and internship experience through natural conversation.

**Live demo:** https://sites.google.com/view/zhuang-jingkun-job-seeking-web/home

**API health check:** https://portfolio-assistant-tueb.onrender.com/health

## Features
- Tool-calling agent with 7 structured tools (project list, project detail, all project details, skills, education, resume guide, contact, semantic retrieval)
- Model-driven routing via DeepSeek function calling (no keyword matching)
- Session-based multi-turn memory with TTL and turn limits
- Bounded tool-calling loop with `max_steps`
- Deployed on Render; embedded as a chat widget on a Google Sites portfolio

## Tech Stack
- FastAPI, Qdrant, DeepSeek API, FastEmbed
- Python 3.11+

## Architecture
User question → FastAPI `/ask` → AgentRuntime → model decides tool calls → ToolRegistry executes → results fed back → final answer

## Run Locally
```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY=your_key
uvicorn app:app --reload

## What I Learned
- Why keyword-based routing breaks down when users phrase the same question differently, and how model-driven tool selection via function calling fixes it
- How to keep multi-turn conversation state in a stateless FastAPI service, including session TTL and turn limits so memory doesn't grow unbounded
- How to diagnose real deployment issues on a free-tier platform: missing modules after a partial GitHub upload, memory limits causing process restarts, and frontend/backend version mismatches
