"""Streamlit user interface for AI Personalized Mentor."""
import json
import pandas as pd
import streamlit as st
from mentor import PersonalizedMentor

st.set_page_config(page_title="AI Personalized Mentor", page_icon="🧑‍🏫", layout="wide")
mentor = PersonalizedMentor()

st.title("🧑‍🏫 AI Personalized Mentor")
st.caption("An adaptive learning companion powered by TF-IDF recommendations and learner progress.")

with st.sidebar:
    st.header("Learner")
    learner_ids = list(mentor.learners.keys())
    selected_id = st.selectbox("Choose learner profile", learner_ids)
    st.divider()
    page = st.radio("Navigate", ["Overview", "Recommendations", "Learning Path",
                                 "Knowledge Assessment", "Manage Profile", "Analytics & Export"])

learner = mentor.get_learner(selected_id)
progress = mentor.track_progress(selected_id)

if page == "Overview":
    st.subheader(f"Welcome, {learner['name']}!")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Completion", f"{progress['completion_percentage']}%")
    c2.metric("Completed", f"{progress['completed_count']}/{progress['total_content']}")
    c3.metric("In progress", progress["in_progress_count"])
    c4.metric("Hours completed", progress["hours_completed"])
    st.progress(progress["completion_percentage"] / 100)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Your learning profile")
        st.write("**Skill level:**", learner["skill_level"])
        st.write("**Interests:**", ", ".join(learner["interests"]))
        st.write("**Learning style:**", learner["learning_style"])
        st.write("**Goals:**", ", ".join(learner["goals"]))
        st.write("**Focus areas:**", ", ".join(learner["weak_areas"]) or "None")
    with right:
        st.markdown("#### Mentor feedback")
        for note in progress["feedback"]:
            st.info(note)
    st.markdown("#### Recent assessment scores")
    scores = learner.get("assessment_scores", {})
    if scores:
        st.bar_chart(pd.Series(scores, name="Score (%)"))
    else:
        st.write("No assessment completed yet. Open Knowledge Assessment to begin.")

elif page == "Recommendations":
    st.subheader("Recommended learning resources")
    st.write("Recommendations are ranked using TF-IDF text similarity, learner interests, focus areas, current learning and skill level.")
    recs = mentor.recommend_content(selected_id, 8)
    for rec in recs:
        item = rec["content"]
        with st.container(border=True):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"**{item['title']}** · {item['topic']}")
                st.caption(f"{item['level']} | {item['type']} | {item['duration']} minutes")
                st.write("Why this was suggested:", rec["reason"])
            with col2:
                st.metric("Match", f"{rec['relevance']}%")
                if item["id"] in learner["in_progress"]:
                    st.success("In progress")
                elif st.button("Start", key=f"start_{item['id']}"):
                    mentor.mark_started(selected_id, item["id"])
                    st.success("Added to your in-progress list. Refresh the page to update.")
                if item["id"] in learner["in_progress"] and st.button("Mark complete", key=f"done_{item['id']}"):
                    mentor.mark_completed(selected_id, item["id"])
                    st.success("Progress saved. Refresh the page to update.")

elif page == "Learning Path":
    st.subheader("Your personalized learning path")
    path = mentor.generate_learning_path(selected_id)
    st.write(f"**Goal:** {', '.join(path['goals']) or 'Build foundational skills'}")
    st.write(f"**Estimated remaining time:** {path['total_hours']} hours")
    for step in path["steps"]:
        st.markdown(f"**{step['step']}. {step['title']}**")
        st.caption(f"{step['level']} · {step['type']} · {step['duration']} minutes · {step['reason']}")
        st.divider()

elif page == "Knowledge Assessment":
    st.subheader("Quick knowledge check")
    topic = st.selectbox("Choose a topic", ["Python", "Data Science", "AI and ML", "Database"])
    banks = {
        "Python": [
            ("Which keyword defines a function in Python?", ["def", "function", "func"]),
            ("Which data type stores key-value pairs?", ["dictionary", "list", "tuple"]),
            ("Which loop is commonly used to iterate over a sequence?", ["for", "if", "switch"]),
        ],
        "Data Science": [
            ("Which Python library is commonly used for tabular data?", ["pandas", "numpy", "flask"]),
            ("What does CSV stand for?", ["comma separated values", "computer system version", "central storage variable"]),
            ("Which chart is useful for showing a distribution?", ["histogram", "pie chart", "flowchart"]),
        ],
        "AI and ML": [
            ("What type of learning uses labelled examples?", ["supervised", "unsupervised", "reinforcement"]),
            ("Which task predicts a continuous numeric value?", ["regression", "classification", "clustering"]),
            ("What does NLP stand for?", ["natural language processing", "neural learning program", "network link protocol"]),
        ],
        "Database": [
            ("Which SQL command retrieves rows?", ["select", "insert", "update"]),
            ("Which SQL clause filters rows?", ["where", "order by", "group by"]),
            ("What does DBMS stand for?", ["database management system", "data backup memory service", "database model syntax"]),
        ]
    }
    with st.form("assessment_form"):
        answers = []
        for i, (question, options) in enumerate(banks[topic]):
            answers.append(st.radio(f"{i+1}. {question}", options, key=f"{topic}_{i}"))
        submitted = st.form_submit_button("Submit assessment")
    if submitted:
        result = mentor.assess(selected_id, topic, answers)
        st.metric("Your score", f"{result['score']}%")
        st.write(f"Correct answers: {result['correct']} / {result['total']}")
        st.success(f"Your profile level is now: {result['new_skill_level']}")
        st.caption("The result updates your focus areas and may adjust your learning level.")

elif page == "Manage Profile":
    st.subheader("Create a learner profile")
    with st.form("profile_form"):
        learner_id = st.text_input("New learner ID (example: L003)")
        name = st.text_input("Learner name")
        interests = st.multiselect("Interests", ["Python", "Data Science", "AI and ML", "Database", "Tools", "Computer Science", "Mathematics"])
        level = st.selectbox("Current skill level", ["Beginner", "Intermediate", "Advanced"])
        style = st.selectbox("Preferred learning style", ["Visual", "Reading", "Hands-on", "Auditory"])
        goals = st.text_input("Learning goals (comma-separated)")
        weak = st.text_input("Topics to improve (comma-separated)")
        submitted = st.form_submit_button("Create profile")
    if submitted:
        try:
            mentor.add_learner(learner_id, {
                "name": name, "interests": interests, "skill_level": level,
                "learning_style": style, "goals": [x.strip() for x in goals.split(",") if x.strip()],
                "weak_areas": [x.strip() for x in weak.split(",") if x.strip()],
                "completed": [], "in_progress": [], "assessment_scores": {}
            })
            st.success("Profile created. Select the new learner from the sidebar.")
        except ValueError as exc:
            st.error(str(exc))
    st.markdown("#### Current learner profile")
    st.json({"id": selected_id, **learner})

elif page == "Analytics & Export":
    st.subheader("Learning analytics")
    stats = mentor.statistics()
    a, b = st.columns(2)
    a.metric("Learning resources", stats["total_content"])
    b.metric("Learner profiles", stats["total_learners"])
    st.markdown("#### Content by difficulty")
    st.bar_chart(pd.Series(stats["content_by_level"]))
    st.markdown("#### Content by topic")
    st.bar_chart(pd.Series(stats["content_by_topic"]))
    st.markdown("#### Learner progress")
    rows = []
    for lid, profile in mentor.learners.items():
        p = mentor.track_progress(lid)
        rows.append({"Learner": profile["name"], "Level": profile["skill_level"],
                     "Completed": p["completed_count"], "Completion (%)": p["completion_percentage"]})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    report = mentor.export_report(selected_id)
    st.download_button("Download learner report (JSON)",
                       data=json.dumps(report, indent=2),
                       file_name=f"{selected_id}_learning_report.json",
                       mime="application/json")
    st.download_button("Download learner progress (CSV)",
                       data=pd.DataFrame([{"Learner": learner["name"], **progress}]).drop(columns=["feedback"]).to_csv(index=False),
                       file_name=f"{selected_id}_progress.csv", mime="text/csv")

st.caption("Internship project AI-AG-007 | Data is stored locally in JSON files.")
