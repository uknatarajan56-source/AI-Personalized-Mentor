import json
from pathlib import Path
from mentor import PersonalizedMentor

def make_engine(tmp_path):
    return PersonalizedMentor(tmp_path)

def test_sample_content_and_learners_load(tmp_path):
    engine = make_engine(tmp_path)
    assert len(engine.content) >= 10
    assert "L001" in engine.learners

def test_recommendations_exclude_completed(tmp_path):
    engine = make_engine(tmp_path)
    recs = engine.recommend_content("L001", 20)
    ids = [x["content"]["id"] for x in recs]
    assert "C001" not in ids

def test_learning_path_has_duration(tmp_path):
    engine = make_engine(tmp_path)
    path = engine.generate_learning_path("L001")
    assert path["total_minutes"] > 0
    assert path["total_hours"] > 0
    assert path["steps"]

def test_progress_updates_after_completion(tmp_path):
    engine = make_engine(tmp_path)
    before = engine.track_progress("L002")["completed_count"]
    engine.mark_completed("L002", "C001")
    after = engine.track_progress("L002")["completed_count"]
    assert after == before + 1

def test_assessment_updates_profile(tmp_path):
    engine = make_engine(tmp_path)
    result = engine.assess("L002", "Python", ["def", "dictionary", "for"])
    assert result["score"] == 100
    assert result["new_skill_level"] == "Intermediate"

def test_add_learner_persists(tmp_path):
    engine = make_engine(tmp_path)
    engine.add_learner("L003", {
        "name":"Test Learner", "interests":["Python"], "skill_level":"Beginner",
        "learning_style":"Hands-on", "goals":["Learn Python"], "weak_areas":[],
        "completed":[], "in_progress":[]
    })
    saved = json.loads((Path(tmp_path) / "learners.json").read_text())
    assert saved["L003"]["name"] == "Test Learner"
