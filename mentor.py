"""Core logic for the AI Personalized Mentor internship project."""
from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).parent / "data"
CONTENT_FILE = DATA_DIR / "content.json"
LEARNERS_FILE = DATA_DIR / "learners.json"

DEFAULT_CONTENT = [
    {"id":"C001","title":"Python Basics","topic":"Python","level":"Beginner","duration":120,"type":"Video","description":"Learn variables, data types, conditions, loops and functions.","tags":["python","programming","basics"]},
    {"id":"C002","title":"Python Practice Lab","topic":"Python","level":"Beginner","duration":90,"type":"Exercise","description":"Practice Python syntax with beginner coding problems.","tags":["python","programming","practice"]},
    {"id":"C003","title":"Data Structures","topic":"Computer Science","level":"Intermediate","duration":180,"type":"Course","description":"Learn arrays, linked lists, stacks, queues, trees and graphs.","tags":["data structures","algorithms","computer science"]},
    {"id":"C004","title":"Pandas for Data Analysis","topic":"Data Science","level":"Intermediate","duration":150,"type":"Video","description":"Clean, transform and analyze data using Pandas DataFrames.","tags":["pandas","data analysis","python"]},
    {"id":"C005","title":"Statistics for Data Science","topic":"Mathematics","level":"Beginner","duration":180,"type":"Course","description":"Understand descriptive statistics, probability and distributions.","tags":["statistics","probability","math"]},
    {"id":"C006","title":"SQL for Data Science","topic":"Database","level":"Beginner","duration":120,"type":"Video","description":"Learn SQL queries, filtering, joins and data extraction.","tags":["sql","database","data"]},
    {"id":"C007","title":"Data Visualization with Matplotlib","topic":"Data Science","level":"Intermediate","duration":90,"type":"Video","description":"Create charts and graphs to communicate data insights.","tags":["matplotlib","visualization","python"]},
    {"id":"C008","title":"Machine Learning Fundamentals","topic":"AI and ML","level":"Intermediate","duration":240,"type":"Course","description":"Explore supervised learning, unsupervised learning and model evaluation.","tags":["machine learning","ml","algorithms","ai"]},
    {"id":"C009","title":"Deep Learning Foundations","topic":"AI and ML","level":"Advanced","duration":300,"type":"Course","description":"Study neural networks, backpropagation and deep learning concepts.","tags":["deep learning","neural networks","ai"]},
    {"id":"C010","title":"Natural Language Processing","topic":"AI and ML","level":"Advanced","duration":240,"type":"Course","description":"Process text using tokenization, TF-IDF and language models.","tags":["nlp","natural language","text processing"]},
    {"id":"C011","title":"Git and Version Control","topic":"Tools","level":"Beginner","duration":60,"type":"Video","description":"Use Git, commits, branches and remote repositories.","tags":["git","version control","tools"]},
    {"id":"C012","title":"Build a Data Science Mini Project","topic":"Data Science","level":"Advanced","duration":360,"type":"Project","description":"Apply Python, Pandas and machine learning to a complete project.","tags":["project","python","data science","machine learning"]},
]

DEFAULT_LEARNERS = {
    "L001": {
        "name":"Aarav","interests":["AI and ML","Data Science"],"skill_level":"Intermediate",
        "completed":["C001"],"in_progress":["C008"],"weak_areas":["Mathematics","Statistics"],
        "learning_style":"Visual","goals":["Become a Data Scientist"],"assessment_scores":{},
        "created_at":"2026-01-01T00:00:00+00:00"
    },
    "L002": {
        "name":"Mira","interests":["Python","Tools"],"skill_level":"Beginner",
        "completed":[],"in_progress":["C001"],"weak_areas":["Python"],"learning_style":"Hands-on",
        "goals":["Learn Python programming"],"assessment_scores":{},
        "created_at":"2026-01-01T00:00:00+00:00"
    }
}

class PersonalizedMentor:
    """Personalized learning engine using TF-IDF similarity and rule-based adaptation."""

    def __init__(self, data_dir: Path | str = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.content_file = self.data_dir / "content.json"
        self.learners_file = self.data_dir / "learners.json"
        self.content = self._load_or_create(self.content_file, DEFAULT_CONTENT)
        self.learners = self._load_or_create(self.learners_file, DEFAULT_LEARNERS)
        self._fit_recommender()

    @staticmethod
    def _load_or_create(path: Path, default: Any) -> Any:
        if not path.exists():
            path.write_text(json.dumps(default, indent=2), encoding="utf-8")
            return json.loads(json.dumps(default))
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            raise ValueError(f"Could not read valid JSON data from {path}")

    def _save_learners(self) -> None:
        self.learners_file.write_text(json.dumps(self.learners, indent=2), encoding="utf-8")

    def _fit_recommender(self) -> None:
        documents = [
            f"{item['title']} {item['topic']} {item['description']} {' '.join(item.get('tags', []))}"
            for item in self.content
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.content_matrix = self.vectorizer.fit_transform(documents)

    def list_learners(self) -> list[dict]:
        return [{"id": key, **value} for key, value in self.learners.items()]

    def add_learner(self, learner_id: str, profile: dict) -> None:
        learner_id = learner_id.strip().upper()
        if not learner_id or learner_id in self.learners:
            raise ValueError("Enter a new, non-empty learner ID.")
        if not profile.get("name", "").strip():
            raise ValueError("Learner name is required.")
        profile.setdefault("completed", [])
        profile.setdefault("in_progress", [])
        profile.setdefault("weak_areas", [])
        profile.setdefault("assessment_scores", {})
        profile.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        self.learners[learner_id] = profile
        self._save_learners()

    def get_learner(self, learner_id: str) -> dict:
        if learner_id not in self.learners:
            raise KeyError("Learner not found.")
        return self.learners[learner_id]

    def recommend_content(self, learner_id: str, top_n: int = 5) -> list[dict]:
        learner = self.get_learner(learner_id)
        profile_text = " ".join(
            learner.get("interests", []) + learner.get("weak_areas", []) +
            learner.get("goals", []) + [learner.get("skill_level", "Beginner")]
        )
        profile_vector = self.vectorizer.transform([profile_text])
        similarities = cosine_similarity(profile_vector, self.content_matrix)[0]
        results = []
        for index, item in enumerate(self.content):
            if item["id"] in learner.get("completed", []):
                continue
            score = float(similarities[index])
            if item["id"] in learner.get("in_progress", []):
                score += 0.15
            if item["topic"].lower() in [x.lower() for x in learner.get("weak_areas", [])]:
                score += 0.20
            if learner.get("skill_level") == "Beginner" and item["level"] == "Advanced":
                score *= 0.55
            elif learner.get("skill_level") == "Advanced" and item["level"] == "Beginner":
                score *= 0.80
            reasons = []
            if item["topic"].lower() in [x.lower() for x in learner.get("interests", [])]:
                reasons.append("matches an interest")
            if item["topic"].lower() in [x.lower() for x in learner.get("weak_areas", [])]:
                reasons.append("supports a focus area")
            if item["id"] in learner.get("in_progress", []):
                reasons.append("continues your current learning")
            if not reasons:
                reasons.append("matches your profile keywords")
            results.append({
                "content": item, "score": score,
                "relevance": round(min(score, 1.0) * 100, 1),
                "reason": ", ".join(reasons)
            })
        return sorted(results, key=lambda x: x["score"], reverse=True)[:max(1, top_n)]

    def generate_learning_path(self, learner_id: str) -> dict:
        learner = self.get_learner(learner_id)
        recs = self.recommend_content(learner_id, top_n=len(self.content))
        steps = []
        for number, rec in enumerate(recs, start=1):
            item = rec["content"]
            steps.append({
                "step": number, "content_id": item["id"], "title": item["title"],
                "level": item["level"], "type": item["type"],
                "duration": item["duration"], "reason": rec["reason"]
            })
        minutes = sum(step["duration"] for step in steps)
        return {
            "learner_name": learner["name"], "skill_level": learner["skill_level"],
            "goals": learner.get("goals", []), "steps": steps,
            "total_minutes": minutes, "total_hours": round(minutes / 60, 1)
        }

    def mark_started(self, learner_id: str, content_id: str) -> None:
        learner = self.get_learner(learner_id)
        if content_id not in {x["id"] for x in self.content}:
            raise ValueError("Unknown content ID.")
        if content_id not in learner["completed"] and content_id not in learner["in_progress"]:
            learner["in_progress"].append(content_id)
        self._save_learners()

    def mark_completed(self, learner_id: str, content_id: str) -> None:
        learner = self.get_learner(learner_id)
        if content_id not in {x["id"] for x in self.content}:
            raise ValueError("Unknown content ID.")
        if content_id not in learner["completed"]:
            learner["completed"].append(content_id)
        if content_id in learner["in_progress"]:
            learner["in_progress"].remove(content_id)
        self._save_learners()

    def track_progress(self, learner_id: str) -> dict:
        learner = self.get_learner(learner_id)
        completed = set(learner.get("completed", []))
        active = set(learner.get("in_progress", []))
        total = len(self.content)
        completed_minutes = sum(x["duration"] for x in self.content if x["id"] in completed)
        active_minutes = sum(x["duration"] for x in self.content if x["id"] in active)
        pct = (len(completed) / total * 100) if total else 0
        return {
            "learner_name": learner["name"], "completed_count": len(completed),
            "in_progress_count": len(active), "total_content": total,
            "completion_percentage": round(pct, 1),
            "hours_completed": round(completed_minutes / 60, 1),
            "hours_in_progress": round(active_minutes / 60, 1),
            "feedback": self.generate_feedback(learner_id)
        }

    def generate_feedback(self, learner_id: str) -> list[str]:
        learner = self.get_learner(learner_id)
        progress = len(learner.get("completed", [])) / max(len(self.content), 1) * 100
        if progress == 0:
            feedback = ["Start with a beginner-friendly resource to build a strong foundation."]
        elif progress < 30:
            feedback = ["Good start. Keep a steady learning routine and complete one topic at a time."]
        elif progress < 60:
            feedback = ["You are making steady progress. Try applying concepts in a small project."]
        elif progress < 80:
            feedback = ["Strong progress. Review difficult concepts and attempt an advanced topic."]
        else:
            feedback = ["Excellent progress. Revise key concepts and build a portfolio project."]
        if learner.get("weak_areas"):
            feedback.append("Give extra practice to: " + ", ".join(learner["weak_areas"]) + ".")
        next_items = self.recommend_content(learner_id, 1)
        if next_items:
            feedback.append("Suggested next resource: " + next_items[0]["content"]["title"] + ".")
        return feedback

    def assess(self, learner_id: str, topic: str, answers: list[str]) -> dict:
        """Small built-in knowledge check. Answers are compared after normalization."""
        bank = {
            "Python": [
                ("Which keyword defines a function in Python?", "def"),
                ("Which data type stores key-value pairs?", "dictionary"),
                ("Which loop is commonly used to iterate over a sequence?", "for"),
            ],
            "Data Science": [
                ("Which Python library is commonly used for tabular data?", "pandas"),
                ("What does CSV stand for? (write comma separated values)", "comma separated values"),
                ("Which chart is useful for showing a distribution?", "histogram"),
            ],
            "AI and ML": [
                ("What type of learning uses labelled examples?", "supervised"),
                ("Which task predicts a continuous numeric value?", "regression"),
                ("What does NLP stand for? (natural language processing)", "natural language processing"),
            ],
            "Database": [
                ("Which SQL command retrieves rows?", "select"),
                ("Which SQL clause filters rows?", "where"),
                ("What does DBMS stand for? (database management system)", "database management system"),
            ],
        }
        questions = bank.get(topic, bank["Python"])
        correct = 0
        for idx, (_, expected) in enumerate(questions):
            given = answers[idx].strip().lower() if idx < len(answers) else ""
            if given == expected:
                correct += 1
        score = round(correct / len(questions) * 100)
        learner = self.get_learner(learner_id)
        learner.setdefault("assessment_scores", {})[topic] = score
        if score < 50 and topic not in learner["weak_areas"]:
            learner["weak_areas"].append(topic)
        elif score >= 80 and topic in learner["weak_areas"]:
            learner["weak_areas"].remove(topic)
        # Adjust one level at a time using assessment evidence.
        levels = ["Beginner", "Intermediate", "Advanced"]
        current = learner.get("skill_level", "Beginner")
        index = levels.index(current) if current in levels else 0
        if score >= 80 and index < 2:
            learner["skill_level"] = levels[index + 1]
        elif score < 40 and index > 0:
            learner["skill_level"] = levels[index - 1]
        self._save_learners()
        return {"topic": topic, "correct": correct, "total": len(questions),
                "score": score, "new_skill_level": learner["skill_level"]}

    def statistics(self) -> dict:
        frame = pd.DataFrame(self.content)
        return {
            "total_content": len(self.content),
            "total_learners": len(self.learners),
            "content_by_level": frame["level"].value_counts().to_dict(),
            "content_by_topic": frame["topic"].value_counts().to_dict()
        }

    def export_report(self, learner_id: str) -> dict:
        learner = self.get_learner(learner_id)
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "learner_id": learner_id, "profile": learner,
            "progress": self.track_progress(learner_id),
            "recommendations": self.recommend_content(learner_id, 5),
            "learning_path": self.generate_learning_path(learner_id)
        }
