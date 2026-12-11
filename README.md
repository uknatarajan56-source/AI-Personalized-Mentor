# AI Personalized Mentor

**Internship Task:** AI-AG-007  
**Domain:** Advanced GenAI Applications – Adaptive Learning  
**Stack:** Python, Pandas, Scikit-learn, Streamlit, JSON

## Project overview
AI Personalized Mentor is an adaptive learning application that maintains learner profiles, recommends relevant learning resources, generates a learning path, tracks progress and gives feedback. It uses TF-IDF text features and cosine similarity for content-based recommendations. Assessment results can update learner focus areas and skill level.

## Features
- Learner profile creation and profile selection
- 12 learning resources across multiple topics and difficulty levels
- TF-IDF + cosine similarity content recommendation
- Recommendation explanations and skill-level adjustment
- Personalized learning path with estimated duration
- Start/complete learning resource tracking
- Topic-based knowledge assessments
- Feedback based on progress and weak areas
- Learning analytics dashboard
- JSON and CSV report export
- JSON storage; no database required

## Setup (Windows)
1. Install Python 3.10 or later.
2. Extract this repository and open its folder in VS Code.
3. Open the terminal in the project folder.
4. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

5. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

6. Start the application:

```powershell
streamlit run app.py
```

7. Streamlit will open the app in your browser. If it does not, use the local URL printed in the terminal.

## Run tests
```powershell
python -m pytest -q
```

## Project structure
```text
ai_personalized_mentor/
├── app.py
├── mentor.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── data/
│   ├── content.json
│   └── learners.json
└── tests/
    └── test_mentor.py
```

## Recommendation method
1. Combine the learner's interests, goals, weak areas and skill level into profile text.
2. Convert resource descriptions and profile text into TF-IDF vectors.
3. Calculate cosine similarity between the learner profile and each resource.
4. Add small rule-based boosts for current learning and focus areas.
5. Reduce the score for resources that are too advanced for a beginner.
6. Exclude completed resources and sort by final score.

The displayed relevance percentage is a normalized ranking indicator, not a guarantee of learning success or a calibrated probability.

## Data and privacy
The app stores profiles and progress in local JSON files under `data/`. Use fictional/demo learner information for public demonstrations. Do not upload real personal or sensitive student information.

## Task reference
Task ID: **AI-AG-007**  
Task Name: **AI Personalized Mentor**

## Submission checklist
- [ ] Run the app and verify each page
- [ ] Capture at least five screenshots from different features
- [ ] Review and personalize this README
- [ ] Prepare a 1–2 page project report
- [ ] Record a demo video and upload it
- [ ] Create a public GitHub repository and push the project
- [ ] Submit the GitHub and video links through the internship portal/blog

## Limitations
- Recommendations are content-based and depend on the quality of profile and resource text.
- The sample assessment is a small rule-based knowledge check, not a validated examination.
- The app is a prototype and does not use a hosted language model or external course catalogue.
