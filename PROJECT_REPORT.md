# Project Report: AI Personalized Mentor

**Task ID:** AI-AG-007  
**Domain:** Advanced GenAI Applications – Adaptive Learning  
**Technology:** Python, Pandas, Scikit-learn, Streamlit, JSON

## 1. Introduction
AI Personalized Mentor is a prototype intelligent tutoring application designed to support learners with personalized resource recommendations, learning paths and progress feedback. The system uses learner interests, goals, current skill level and focus areas to rank learning resources.

## 2. Objectives
- Maintain learner profiles and learning preferences.
- Recommend learning resources relevant to each learner.
- Generate a structured learning path.
- Track completed and in-progress resources.
- Assess topic knowledge and adapt the learner profile.
- Present learning statistics and export progress reports.

## 3. System implementation
The project is implemented in Python. Streamlit provides the web interface, Pandas supports tabular analytics, and Scikit-learn provides TF-IDF vectorization and cosine similarity. Learner and content data are stored in JSON files, so a database is not required.

The recommendation engine combines profile keywords (interests, goals, weak areas and skill level) into text. TF-IDF converts the text into numerical vectors. Cosine similarity measures the match between the learner profile and each resource. The engine then applies simple rules: completed resources are excluded, in-progress and weak-area resources receive a score boost, and advanced resources are down-ranked for beginners.

## 4. Main modules
1. **Learner Profile Management:** creates and stores learner interests, goals, learning style and skill level.
2. **Content Recommendation:** ranks resources using TF-IDF and cosine similarity.
3. **Learning Path Generation:** arranges recommended resources and calculates estimated learning time.
4. **Progress Tracking:** records started and completed resources and calculates completion percentage.
5. **Knowledge Assessment:** provides short topic quizzes and uses scores to update focus areas and skill level.
6. **Personalized Feedback:** generates next-step guidance based on progress and focus areas.
7. **Analytics and Export:** displays resource and learner statistics and exports JSON/CSV reports.

## 5. Testing approach
The project includes automated unit tests for profile creation, recommendation filtering, progress tracking, learning path generation and assessment adaptation. Manual testing should also be performed in the Streamlit interface before submission.

## 6. Conclusion
The project demonstrates a practical adaptive-learning prototype using content-based recommendation and rule-based adaptation. It can be extended with a larger learning-resource catalogue, validated assessments, learner authentication, and more advanced NLP or language-model capabilities.
