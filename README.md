---
title: Sepsis AI Agent
emoji: 🏥
colorFrom: pink
colorTo: gray
sdk: docker
pinned: false
license: mit
short_description: AI-powered sepsis simulation engine for clinical decision-making
---

## 🚀 Sepsis AI Agent

An AI-driven healthcare simulation system for **sepsis management** built using an OpenEnv-compliant environment.  
The agent interacts with backend APIs (`/reset`, `/step`, `/state`) to simulate real-time clinical decision-making across:

- Mild Sepsis  
- Severe Sepsis  
- Septic Shock  

It evaluates patient vitals such as heart rate, blood pressure, oxygen saturation, respiratory rate, lactate levels, and SOFA score, and selects appropriate treatments like antibiotics, fluid resuscitation, oxygen therapy, and vasopressors.

---

## ⚙️ Prerequisites

Make sure you have:

- Python **3.10 or 3.11** (recommended)  
- pip installed  
- Internet connection (for installing dependencies)

---

## ⚙️ Step-by-Step Setup & Run

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd sepsis-ai-agent


2. Create virtual environment (recommended)

Windows
py -3.11 -m venv venv
venv\Scripts\activate
Linux / Mac

python3 -m venv venv
source venv/bin/activate

3. Install dependencies
  
pip install --upgrade pip
pip install -r requirements.txt

4. Start backend API
python backend_api.py

👉 You should see:
Uvicorn running on http://0.0.0.0:7860
⚠️ Keep this terminal running.

5. Open a new terminal and activate environment again
Windows
venv\Scripts\activate
Linux / Mac
source venv/bin/activate


6. Verify backend is working
curl http://127.0.0.1:7860/health

7. Run the inference agent
set API_BASE_URL=http://127.0.0.1:7860
python inference.py





Manual API Testing (Optional)
Reset environment
curl -X POST http://127.0.0.1:7860/reset -H "Content-Type: application/json" -d "{\"scenario\":\"mild_sepsis\"}"

// output sucessfully 
