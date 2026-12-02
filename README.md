# ⚡ PROMPT·LAB — Electro-Biomorph Prompt Evaluation Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/menonmidhunm79-cloud/prompt-lab/blob/main/Prompt_Studio_Biomorph.ipynb)

An interactive studio for writing and grading prompts. An LLM judge scores your prompt on six criteria (**Role, Goal, Context, Constraints, Format, Style**) using strict JSON-schema output, explains each score, and generates an optimized rewrite.

**🔗 Live demo:****🔗 Live demo:https://prompt-lab-3cwv.onrender.com
![PROMPT·LAB screenshot](screenshot.png)

## Features

- 🎯 **Challenge picker:** choose a domain (Business, HR, …) and a difficulty level
- 🧑‍⚖️ **LLM-as-a-judge scoring** with strengths, weaknesses, missing components and recommendations
- ✨ **Optimized prompt** generated for you
- 📊 **Radar chart** of your six scores, plus a score history
- ⚔️ **Battle mode:** run two prompts side by side and compare their outputs
- ⚡ **Live quick-scan** in the browser as you type
- 💾 **Export** your history as JSON or a Markdown report
- 🌿 Custom electro-biomorph UI with a spring-physics caret and kinetic typography

Powered by [Groq](https://groq.com) (`gpt-oss-20b`, `gpt-oss-120b`, `llama-3.3-70b-versatile`). Built with Python, Flask and vanilla HTML/CSS/JS.

## Run locally

```bash
git clone https://github.com/menonmidhunm79-cloud/prompt-lab.git
cd prompt-lab
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here      # Windows PowerShell: $env:GROQ_API_KEY="your_key_here"
python app.py
```

Open http://localhost:7860. Get a free API key at https://console.groq.com/keys.

## Run in Google Colab

Click the **Open in Colab** badge above, run cell 1 (installs packages and asks for your Groq key), then run cell 2.

## Deploy your own copy

This app is hosted on [Render](https://render.com) (free plan):

1. New → Web Service → connect this repo
2. Language: **Python 3**
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120 app:app`
5. Add `GROQ_API_KEY` as an environment variable

## Project structure

```
app.py                         # Flask server + the full UI
Prompt_Studio_Biomorph.ipynb   # original Colab notebook
requirements.txt
Dockerfile                     # for Hugging Face Spaces / Docker hosts
Procfile                       # for Render
LICENSE
```

## License

See [LICENSE](LICENSE).
