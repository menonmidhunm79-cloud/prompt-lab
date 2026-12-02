---
title: PROMPT LAB
emoji: ⚡
colorFrom: green
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# ⚡ PROMPT·LAB — Electro-Biomorph Prompt Evaluation Studio

An interactive studio for writing and grading prompts. Pick a domain (Business, HR, …) and difficulty, write a prompt, and get it scored against a rubric by an LLM — with strengths, weaknesses, missing components and an optimized rewrite. A **Battle** mode runs two prompts side by side, and your history can be exported as JSON or a Markdown report.

Powered by [Groq](https://groq.com) (`gpt-oss-20b`, `gpt-oss-120b`, `llama-3.3-70b-versatile`).

**🔗 Live demo:** _add your link here_

![screenshot](screenshot.png)

## Run locally

```bash
git clone https://github.com/<your-username>/prompt-lab.git
cd prompt-lab
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here      # Windows PowerShell: $env:GROQ_API_KEY="your_key_here"
python app.py
```

Open http://localhost:7860.

Get a free API key at https://console.groq.com/keys.

## Run in Google Colab

The original notebook is in `notebooks/Prompt_Studio_Biomorph.ipynb` — run cell 1 (installs packages and asks for your key), then cell 2.

## Deploy

- **Hugging Face Spaces (Docker):** create a Space with SDK = Docker, push this repo, and add `GROQ_API_KEY` under *Settings → Variables and secrets*.
- **Render:** New → Web Service → connect this repo. Build command `pip install -r requirements.txt`, start command from `Procfile`, and add `GROQ_API_KEY` as an environment variable.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — (required) | Your Groq API key |
| `MAX_PROMPT_CHARS` | `6000` | Longest prompt the server will accept |
| `PORT` | `7860` | Port to listen on |

## Project structure

```
app.py               # Flask server + the whole UI (HTML/CSS/JS)
requirements.txt
Dockerfile           # for Hugging Face Spaces / any Docker host
Procfile             # for Render / Heroku-style hosts
notebooks/           # original Colab notebook
```
