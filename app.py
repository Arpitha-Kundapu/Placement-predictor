import streamlit as st
import pandas as pd
import json
import random
import plotly.express as px
import plotly.graph_objects as go
import pymongo
import bcrypt
import time
import io
import re # Used for robust AI response parsing
import os # NEW: To read .env file

# --- NEW: Load .env file ---
from dotenv import load_dotenv
load_dotenv() 

# --- NEW IMPORTS FOR AI ANALYSIS ---
import google.generativeai as genai
from PyPDF2 import PdfReader
# -----------------------------------

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(layout="centered")

# --- 2. YOUR FULL UI/UX DESIGN SYSTEM (CSS) ---
st.markdown("""
<style>
/* -------------------------------------------------------------------------- */
/* FOUNDATION COLORS                              */
/* -------------------------------------------------------------------------- */
:root {
    --page-bg: #fafafa;
    --card-bg: #ffffff;
    --input-bg: #f1f5f9; /* Corrected typo */
    --header-text: #1e3a8a;
    --body-text: #374151;
    --placeholder-text: #9ca3af;
    --primary-action: #f97316;
    --success: #0d9488;
    --focus: #1e3a8a;
    --warning: #fbbf24;
    --alert: #dc2626;
    --border-light: #d1d5db;
}

/* -------------------------------------------------------------------------- */
/* GLOBAL STYLES                               */
/* -------------------------------------------------------------------------- */
body {
    background-color: var(--page-bg);
}

/* Center the main content block */
.block-container {
    max-width: 750px; /* 1000px for dashboard */
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* TPO Dashboard Wide Mode */
[data-testid="stSidebar"] + .block-container {
    max-width: 1000px;
}

/* Headers */
h1, h2, h3 {
    color: var(--header-text);
    font-weight: 700;
}
p, span, label {
    color: var(--body-text);
}

/* -------------------------------------------------------------------------- */
/* CARD & CONTAINER                            */
/* -------------------------------------------------------------------------- */
div[data-testid="stVerticalBlock"] .st-emotion-cache-1jicfl2 {
    background-color: var(--card-bg);
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    padding: 24px;
    margin-bottom: 24px;
}

div[data-testid="stVerticalBlock"] .st-emotion-cache-1jicfl2 h3 {
    font-size: 16px;
    font-weight: 600;
    color: var(--header-text);
    margin-bottom: 16px;
    border-bottom: 2px solid var(--input-bg);
    padding-bottom: 8px;
}

/* -------------------------------------------------------------------------- */
/* INPUT FIELDS (CRITICAL FIX)                          */
/* -------------------------------------------------------------------------- */
div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-testid="stSelectbox-Input"] {
    background-color: var(--input-bg);
    border: 1px solid var(--border-light);
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 15px;
    color: var(--body-text);
    transition: all 0.2s ease;
}

div[data-testid="stTextInput"] ::placeholder,
div[data-testid="stNumberInput"] ::placeholder {
    color: var(--placeholder-text);
    font-style: italic;
}

div[data-testid="stTextInput"] input:focus,
div[data-testid="stNumberInput"] input:focus,
div[data-testid="stSelectbox"] div[data-testid="stSelectbox-Input"]:focus {
    outline: none;
    border-color: var(--focus);
    background-color: var(--card-bg); /* Turns white when typing */
    box-shadow: 0 0 0 3px rgba(30, 58, 138, 0.1);
}

/* -------------------------------------------------------------------------- */
/* FILE UPLOADER                                */
/* -------------------------------------------------------------------------- */
div[data-testid="stFileUploader"] {
    background: #fafafa;
    border: 2px dashed var(--border-light);
    border-radius: 8px;
    padding: 24px;
    text-align: center;
    cursor: pointer;
    transition: 0.2s ease;
}
div[data-testid="stFileUploader"]:hover {
    border-color: var(--success);
    background: #f0fdfa; /* Light teal */
}

/* -------------------------------------------------------------------------- */
/* BUTTONS                                    */
/* -------------------------------------------------------------------------- */
.stButton>button, .stFormSubmitButton>button {
    background-color: var(--primary-action);
    color: white;
    border-radius: 8px;
    border: none;
    padding: 12px 24px;
    font-weight: 600;
    font-size: 16px;
    transition: all 0.2s ease;
}
.stButton>button:hover, .stFormSubmitButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0,0,0,0.15);
}

/* -------------------------------------------------------------------------- */
/* LOGIN/QUIZ/TPO UI                             */
/* -------------------------------------------------------------------------- */
div[data-testid="stTabs"] {
    background-color: var(--input-bg);
    border-radius: 12px;
    padding: 16px;
}
div[data-testid="stMetric"] {
    background: var(--card-bg);
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
</style>
""", unsafe_allow_html=True)


# --- 3. DATABASE & API CONNECTIONS (SECURE) ---

@st.cache_resource
def init_connection():
    try:
        # --- UPDATED TO USE .env ---
        mongo_uri = os.getenv("MONGO_URI")
        if not mongo_uri:
            st.error("MongoDB URI not found. Did you set it in your .env file?")
            return None
        client = pymongo.MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        db = client["placement_db"]
        return db
    except Exception as e:
        st.error(f"Error connecting to MongoDB: {e}.")
        return None

db = init_connection()

@st.cache_resource
def init_gemini():
    try:
        # --- UPDATED TO USE .env ---
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            st.error("Gemini API Key not found. Did you set it in your .env file?")
            return None
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-pro') 
        return model
    except Exception as e:
        st.error(f"Error connecting to Gemini API: {e}.")
        return None

# --- ML MODEL IS NO LONGER LOADED ---

if db is None or init_gemini() is None:
    st.stop()

users_collection = db["users"]
results_collection = db["results"]
gemini_model = init_gemini()
# ml_model is no longer needed

# --- 4. AUTHENTICATION & HELPER FUNCTIONS ---

def hash_password(password):
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())

def check_password(password, hashed):
    return bcrypt.checkpw(password.encode('utf-8'), hashed)

# --- quiz_bank.json is no longer loaded ---

def extract_pdf_text(uploaded_file):
    if uploaded_file is None:
        return ""
    try:
        pdf_bytes = uploaded_file.getvalue()
        pdf_file = io.BytesIO(pdf_bytes)
        pdf_reader = PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.warning(f"Could not read PDF file: {uploaded_file.name}. Error: {e}")
        return ""

# --- "PURE" AI FUNCTION 1 ---
def get_skills_from_ai(profile_info, combined_text):
    """
    Analyzes profile and combined text to extract a "raw list" of all skills.
    """
    try:
        prompt = f"""
        You are an expert tech recruiter. Your task is to analyze the student's resume text and profile.
        You must find all technical skills, programming languages, and frameworks.

        **Student Profile:**
        - Department: {profile_info.get('department')}
        - CGPA: {profile_info.get('cgpa')}
        - GitHub/Project Link: {profile_info.get('github_link')}

        **Uploaded Text (from Resume and Certificates):**
        ---
        {combined_text}
        ---

        **Instructions:**
        1. Read all the text.
        2. Extract all technical skills (e.g., Java, React, SQL, Nodejs, HTML, CSS, Git, Oops, MySQL).
        3. Return *only* a simple, comma-separated list of the skills you found.
        4. Do not add any other text, quotes, formatting, or explanations.

        **Good Example Response:**
        Java, JavaScript, C, SQL, Nodejs, Firebase, React, HTML, CSS, Oops, Git, MySQL
        """
        
        response = gemini_model.generate_content(prompt)
        
        ai_text = response.text.strip()
        ai_text = ai_text.replace("`", "").replace("json", "").replace("\n", "")
        found_skills = ai_text.split(',')
        
        cleaned_skills = []
        for skill in found_skills:
            cleaned = skill.strip().strip("[]'\"., ")
            if cleaned:
                cleaned_skills.append(cleaned)
        
        return list(set(cleaned_skills)) # Return the "raw" list
        
    except Exception as e:
        st.session_state.ai_debug_response = f"PYTHON ERROR: {e}"
        return []
# --- END OF AI FUNCTION 1 ---

# --- AI FUNCTION 2: JOB RECOMMENDER ---
def get_ai_job_recommendation(profile, skill_scores):
    """
    Calls Gemini API to get a dynamic job recommendation.
    """
    try:
        scores_text = "\n".join(f"- {skill}: {score:.1f}/10" for skill, score in skill_scores.items())
        
        prompt = f"""
        You are an expert AI Career Coach. A student has just taken a skill test.

        **Student Profile:**
        - Department: {profile.get('department')}
        - CGPA: {profile.get('cgpa')}

        **Skill Scores (out of 10):**
        {scores_text}

        **Your Task:**
        1. Analyze their **strongest** skills. Recommend **one** specific job title for them right now.
        2. Identify their **weakest** testable skill.
        3. Suggest **one** *new, more advanced* job title they could get if they improved that weak skill.

        **Return your answer ONLY as a valid JSON object with these exact 5 keys:**
        {{
          "current_job": "...",
          "current_reason": "...",
          "weakest_skill": "...",
          "improvement_job": "...",
          "improvement_reason": "..."
        }}
        """
        
        response = gemini_model.generate_content(prompt)
        
        json_text = response.text.strip()
        json_match = re.search(r'\{.*\}', json_text, re.DOTALL)
        
        if json_match:
            json_str = json_match.group(0)
            return json.loads(json_str)
        else:
            st.warning("AI gave a response, but it was not in the correct JSON format.")
            st.code(response.text) # Show the broken response
            return None
            
    except Exception as e:
        st.error(f"AI Recommendation Error: {e}")
        return None
# --- END OF AI FUNCTION 2 ---

# --- NEW AI FUNCTION 3: DYNAMIC QUIZ GENERATOR ---
def generate_quiz_from_ai(skill_list):
    """
    Asks Gemini to invent a quiz for the given skills.
    This is SLOW and RISKY for a demo.
    """
    try:
        num_questions = 4 # 4 questions per skill
        prompt = f"""
        You are a strict technical quiz generator.
        Generate {num_questions} multiple-choice questions for *each* of the following skills: {skill_list}.

        You MUST return your answer as a single, valid JSON list.
        Each object in the list must have 4 keys:
        1. "skill": string (the skill name from the list)
        2. "question": string (the question text)
        3. "options": list[string] (a list of 3 possible answers)
        4. "answer": string (the correct answer, which MUST be one of the strings from the 'options' list)

        Do NOT include any text before or after the JSON list (e.g., no "Here is your quiz:").
        
        Example JSON:
        [
          {{
            "skill": "Java",
            "question": "What is the JVM?",
            "options": ["Java Virtual Machine", "Java Very-fast Machine", "Java Visual Mainframe"],
            "answer": "Java Virtual Machine"
          }},
          {{
            "skill": "SQL",
            "question": "Which command retrieves data?",
            "options": ["GET", "SELECT", "OPEN"],
            "answer": "SELECT"
          }}
        ]
        """
        
        response = gemini_model.generate_content(prompt)
        
        json_text = response.text.strip()
        
        start = json_text.find('[')
        end = json_text.rfind(']')
        
        if start == -1 or end == -1:
            st.session_state.ai_debug_response = f"AI Quiz Error: Did not return JSON. Response: {json_text}"
            raise ValueError("AI did not return a valid JSON list.")
        
        json_text = json_text[start:end+1]
        
        quiz_list = json.loads(json_text)
        return quiz_list
        
    except Exception as e:
        st.session_state.ai_debug_response = f"PYTHON ERROR: {e}\n\nAI RESPONSE: {response.text}"
        return None
# --- END OF AI FUNCTION 3 ---

# --- NEW AI FUNCTION 4: PLACEMENT PREDICTOR ---
def get_ai_placement_prediction(profile, overall_score):
    """
    Calls Gemini to predict placement chance based on 3 criteria.
    """
    try:
        prompt = f"""
        You are an AI placement predictor. Analyze the student's data.

        **Student Data:**
        - CGPA: {profile.get('cgpa')}
        - Overall Quiz Score: {overall_score:.0f}%
        - Internships Completed: {profile.get('internships')}

        **Instructions:**
        1. Based on this data, estimate a placement probability percentage.
        2. Return *only* the number for the percentage. Do not add '%', text, or explanations.

        **Good Example Response:**
        82
        """
        
        response = gemini_model.generate_content(prompt)
        
        ai_text = response.text.strip()
        percentage = re.search(r'\d+', ai_text)
        
        if percentage:
            return float(percentage.group(0)) / 100.0 # Convert "82" to 0.82
        else:
            st.warning("AI Prediction Error: Could not parse percentage from response.")
            st.code(ai_text)
            return 0.0

    except Exception as e:
        st.error(f"AI Prediction Error: {e}")
        return 0.0
# --- END OF AI FUNCTION 4 ---


# --- NEW AI FUNCTION 5: PLACEMENT CHATBOT ---
def get_placement_advice(chat_history):
    """
    Calls Gemini API to answer student questions about placement.
    """
    system_prompt = """
    You are "Placement Pal," a helpful AI assistant for college students.
    Your only purpose is to answer questions about placement preparation.
    This includes:
    - How to build a good resume.
    - Tips for job interviews.
    - How to answer common interview questions (e.g., "Tell me about yourself").
    - Advice on finding internships.
    - Explanations of technical concepts for interviews (e.g., "What is OOPS?").
    
    Keep your answers concise, practical, and encouraging.
    If the user asks a question not related to placements, politely steer them
    back to the topic. Do not answer off-topic questions (like math problems or world history).
    """
    
    messages_to_send = [
        {"role": "user", "parts": [system_prompt]},
        {"role": "model", "parts": ["Got it! I'm Placement Pal. How can I help you prepare for your placements today?"]}
    ] + chat_history[-10:] # Send last 10 messages
    
    try:
        response = gemini_model.generate_content(messages_to_send)
        return response.text
    except Exception as e:
        return f"Sorry, I'm having a little trouble connecting. Error: {e}"
# --- END OF AI FUNCTION 5 ---


# --- 5. SESSION STATE ---
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.email = ""
    st.session_state.role = ""
    st.session_state.page = "login"
    st.session_state.profile_analyzed = False 

# --- 6. LOGOUT BUTTON ---
if st.session_state.logged_in:
    def logout():
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.session_state.logged_in = False
        st.session_state.page = "login"
        st.rerun()
    st.sidebar.button("Logout", on_click=logout)


# ==============================================================================
# ---                        LOGIN / SIGNUP PAGE                           ---
# ==============================================================================
if not st.session_state.logged_in:
    
    st.title("🎯 AI Placement Predictor")
    st.markdown("<p style='text-align: center; font-size: 18px; font-weight: 300; color: #374151; margin-top: -10px;'>Predict Your Career Path with Intelligent Assessment</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    student_tab, tpo_tab = st.tabs(["Student Login/Signup", "TPO Login"])

    with student_tab:
        login_subtab, signup_subtab = st.tabs(["Login", "Sign Up"])
        with login_subtab:
            with st.form("student_login_form"):
                email = st.text_input("Email")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Login"):
                    user = users_collection.find_one({"email": email, "role": "student"})
                    if user and check_password(password, user["password"]):
                        st.session_state.logged_in = True
                        st.session_state.email = email
                        st.session_state.role = "student"
                        st.session_state.page = "profile"
                        st.session_state.profile_analyzed = False
                        st.session_state.profile = {} 
                        st.rerun()
                    else: st.error("Invalid email or password")
        with signup_subtab:
            with st.form("student_signup_form"):
                email = st.text_input("Email")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Sign Up"):
                    if users_collection.find_one({"email": email}): st.error("Email already exists.")
                    else:
                        users_collection.insert_one({"email": email, "password": hash_password(password), "role": "student"})
                        st.success("Account created! Please login.")
                        
    with tpo_tab:
        with st.form("tpo_login_form"):
            email = st.text_input("Email", placeholder="tpo@admin.com")
            password = st.text_input("Password", type="password", placeholder="tpo123")
            if st.form_submit_button("Login"):
                if email == "tpo@admin.com" and password == "tpo123":
                    st.session_state.logged_in = True
                    st.session_state.email = email
                    st.session_state.role = "tpo"
                    st.rerun()
                else: st.error("Invalid TPO credentials")


# ==============================================================================
# ---                        STUDENT DASHBOARD                             ---
# ==============================================================================
elif st.session_state.role == "student":

    # --- CHATBOT UI (IN SIDEBAR) ---
    st.sidebar.title("🤖 Placement Pal")
    st.sidebar.write("Questions about resumes or interviews? Ask me!")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "model", "parts": ["Hi! I'm Placement Pal. How can I help you prepare for your placements today?"]}
        ]

    with st.sidebar.container(height=300):
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["parts"][0])

    if prompt := st.sidebar.chat_input("Ask about placements..."):
        st.session_state.messages.append({"role": "user", "parts": [prompt]})
        
        with st.spinner("Placement Pal is thinking..."):
            response_text = get_placement_advice(st.session_state.messages)
        
        st.session_state.messages.append({"role": "model", "parts": [response_text]})
        st.rerun()
    # --- END OF CHATBOT UI ---


    # --- PAGE 1: STUDENT PROFILE & AI ANALYSIS ---
    if st.session_state.page == "profile":
        st.title("👤 Complete Your Profile")
        st.write("Our AI will analyze this information to build your skill profile.")
        
        with st.form(key="profile_form"):
            with st.container():
                st.subheader("Personal Information")
                name = st.text_input("Full Name", placeholder="e.g., Riya Sharma", value=st.session_state.get('profile', {}).get('name', ''))
                usn = st.text_input("USN / Roll Number", placeholder="e.g., 1AB19CS001", value=st.session_state.get('profile', {}).get('usn', ''))
            
            with st.container():
                st.subheader("Academic Details")
                cgpa = st.number_input("Current CGPA (out of 10)", min_value=1.0, max_value=10.0, value=st.session_state.get('profile', {}).get('cgpa', 8.0), step=0.01)
                
                dept_options = ["Computer Science", "Electronics", "Mechanical", "Information Technology", "Civil"]
                default_dept = st.session_state.get('profile', {}).get('department')
                try:
                    dept_index = dept_options.index(default_dept)
                except ValueError:
                    dept_index = 0
                department = st.selectbox("Department", dept_options, index=dept_index)
            
            with st.container():
                st.subheader("Professional Portfolio")
                resume = st.file_uploader("Upload Resume (PDF only, Required)", type=["pdf"])
                internship_cert = st.file_uploader("Upload Internship Certificate (PDF, Optional)", type=["pdf"])
                internships_completed = st.number_input("How many internships have you completed?", min_value=0, max_value=10, step=1, value=st.session_state.get('profile', {}).get('internships', 0))
                github_link = st.text_input("GitHub or Project Link", placeholder="https.://github.com/yourname", value=st.session_state.get('profile', {}).get('github_link', ''))

            analyze_button = st.form_submit_button("Analyze My Profile 🤖")
            
            if analyze_button:
                if not name or not usn or not cgpa or not department or not resume:
                    st.error("Please fill in all fields and upload your resume.")
                else:
                    with st.spinner("AI is analyzing your resume and certificates..."):
                        st.session_state.profile = {
                            "email": st.session_state.email, "name": name, "usn": usn,
                            "cgpa": cgpa, "department": department, 
                            "github_link": github_link,
                            "internships": internships_completed 
                        }
                        
                        resume_text = extract_pdf_text(resume)
                        cert_text = extract_pdf_text(internship_cert)
                        combined_text = resume_text + "\n" + cert_text
                        
                        if resume_text:
                            # --- "ALL-AI" LOGIC ---
                            raw_ai_skills = get_skills_from_ai(st.session_state.profile, combined_text)
                            st.session_state.raw_ai_skills = raw_ai_skills
                            st.session_state.ai_debug_response = ", ".join(raw_ai_skills) # Store for debugging
                            
                            st.session_state.profile_analyzed = True
                            st.rerun()
                        else:
                            st.error("Could not read text from your Resume PDF. Please upload a valid file.")

        # --- SKILL CONFIRMATION STEP ---
        if st.session_state.profile_analyzed:
            with st.container():
                st.subheader("🤖 AI Analysis Complete")
                
                if st.session_state.get('raw_ai_skills'):
                    st.success(f"**Skills AI found:** {', '.join(st.session_state.raw_ai_skills)}")
                else:
                    st.error("AI could not extract any skills. Check debug info.")

                with st.expander("Show AI Debug Info (Click here if skills are wrong)"):
                    st.write("This is the raw, comma-separated list our AI found.")
                    st.code(st.session_state.get('ai_debug_response', 'No response yet.'))
                
                st.markdown("---")
                st.write("Please confirm the skills for your assessment:")
                
                # The options and default are now the RAW list from the AI
                confirmed_skills = st.multiselect(
                    "Select skills:", 
                    options=st.session_state.get('raw_ai_skills', []),
                    default=st.session_state.get('raw_ai_skills', []) 
                )
                
                if st.button("Start Assessment →"):
                    if not confirmed_skills:
                        st.warning("Please select at least one skill.")
                    else:
                        # --- "ALL-AI" QUIZ LOGIC ---
                        with st.spinner(f"AI is dynamically generating {len(confirmed_skills) * 4} questions... This may take a minute."):
                            
                            st.session_state.skills_to_test = confirmed_skills
                            # 2. Call AI to invent the quiz
                            final_quiz = generate_quiz_from_ai(confirmed_skills)
                            
                            if final_quiz: # If AI call was successful
                                random.shuffle(final_quiz) 
                                st.session_state.quiz = final_quiz
                                st.session_state.answers = {}
                                st.session_state.page = "quiz"
                                st.rerun()
                            else:
                                st.error("The AI quiz generator failed. Please try again or reduce the number of skills.")
                                # Show debug info if quiz gen failed
                                st.code(st.session_state.get('ai_debug_response', 'No response yet.'))
                        # --- END OF "ALL-AI" QUIZ LOGIC ---

    # --- PAGE 2: THE QUIZ ---
    elif st.session_state.page == "quiz":
        st.title("📝 Skill Assessment")
        
        progress = 0
        if 'quiz' in st.session_state and len(st.session_state.quiz) > 0:
            progress = int((len(st.session_state.answers) / len(st.session_state.quiz)) * 100)
        st.progress(progress)
        
        for i, q in enumerate(st.session_state.quiz):
            st.subheader(f"Question {i+1} ({q.get('skill', 'General')})")
            st.write(q.get('question', 'No question text found.'))
            # Ensure options are a list, default to empty list if key missing
            options = q.get('options', [])
            st.session_state.answers[i] = st.radio(f"Options for {i+1}", options, key=i, index=None)
        
        if st.button("Submit Assessment"):
            st.session_state.page = "results"
            st.rerun()

    # --- PAGE 3: THE RESULTS ---
    elif st.session_state.page == "results":
        st.title("🎯 Your Skill Profile")
        
        # Scoring Logic
        skill_scores = {skill: 0 for skill in st.session_state.skills_to_test}
        skill_totals = {skill: 0 for skill in st.session_state.skills_to_test}
        total_correct = 0

        for i, q in enumerate(st.session_state.quiz):
            skill = q.get('skill')
            if skill in skill_totals:
                skill_totals[skill] += 1
                if i in st.session_state.answers and st.session_state.answers[i] == q.get('answer'):
                    skill_scores[skill] += 1
                    total_correct += 1
        
        total_questions = len(st.session_state.quiz)
        overall_percentage = (total_correct / total_questions) * 100 if total_questions > 0 else 0
        
        if overall_percentage > 80: st.balloons()
        st.subheader(f"Overall Score: {overall_percentage:.0f}%")
        st.progress(int(overall_percentage))

        # --- THIS IS THE NEW "ALL-AI" PREDICTION BLOCK ---
        try:
            st.subheader("🤖 AI Placement Prediction")
            
            with st.spinner("AI is calculating your placement prediction..."):
                placement_chance = get_ai_placement_prediction(
                    st.session_state.profile,
                    overall_percentage
                )
            
            st.metric("Predicted Chance of Placement", f"{placement_chance * 100:.0f}%")
            
            # --- THIS IS THE 3-OPTION LOGIC YOU ASKED FOR ---
            if placement_chance > 0.75: # 75%+
                st.success("Our model predicts you are **Ready to be Placed**! (Placement Ready ✅)")
            elif placement_chance > 0.40: # 40% - 75%
                st.warning("Our model suggests you **Need Improvement** to be fully ready. (Needs Improvement ⚠️)")
            else: # Below 40%
                st.error("Our model predicts you are **Not Eligible** for placements right now. (Not Eligible ❌)")
            # --- END OF NEW LOGIC ---

        except Exception as e:
            st.error(f"Error running AI prediction: {e}")
        # --- END OF "ALL-AI" PREDICTION ---


        # Radar Chart
        st.subheader("Your Skill Profile (Score out of 10)")
        categories = list(skill_scores.keys())
        scores_out_of_10 = []
        for skill in categories:
            if skill_totals.get(skill, 0) > 0:
                score = (skill_scores[skill] / skill_totals[skill]) * 10
                scores_out_of_10.append(score)
            else:
                scores_out_of_10.append(0)
        
        st.session_state.skill_scores_dict = {cat: score for cat, score in zip(categories, scores_out_of_10)}

        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=scores_out_of_10, theta=categories, fill='toself', line=dict(color='#0d9488')
        ))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 10])))
        st.plotly_chart(fig, use_container_width=True)
        
        # --- AI JOB RECOMMENDATION ---
        st.subheader("🤖 AI Career Recommendation")
        with st.spinner("AI is generating your career recommendations..."):
            recommendation = get_ai_job_recommendation(
                st.session_state.profile, 
                st.session_state.skill_scores_dict
            )
            
            if recommendation:
                rec_html = """
                <div style="background: linear-gradient(135deg, #1e3a8a 0%, #0d9488 100%);
                            color: white; border-radius: 16px; padding: 32px;
                            box-shadow: 0 12px 32px rgba(30, 58, 138, 0.3);">
                """
                rec_html += f"<p style='color: white; opacity: 0.9; margin: 0;'>Based on your strong skills:</p>"
                rec_html += f"<h3 style='color: white; font-size: 24px; font-weight: 700; margin: 0;'>{recommendation.get('current_job')}</h3>"
                rec_html += f"<p style='color: white; opacity: 0.9;'>{recommendation.get('current_reason')}</p>"
                rec_html += "<hr style='border-color: rgba(255,255,255,0.3);'>"
                rec_html += f"<p style='color: white; opacity: 0.9; margin: 0;'>If you improve **{recommendation.get('weakest_skill')}**, you could also target:</p>"
                rec_html += f"<h3 style='color: white; font-size: 20px; font-weight: 700; margin: 0;'>{recommendation.get('improvement_job')}</h3>"
                rec_html += f"<p style='color: white; opacity: 0.9;'>{recommendation.get('improvement_reason')}</p>"
                rec_html += "</div>"
                st.markdown(rec_html, unsafe_allow_html=True)
            else:
                st.error("AI could not generate a recommendation.")
        # --- END OF AI JOB RECOMMENDATION ---
        
        # Improvement Links
        st.subheader("📈 Skills to Improve")
        has_weak_skills = False
        for skill, score in zip(categories, scores_out_of_10):
            if score < 7:
                has_weak_skills = True
                st.markdown(f"**{skill}**")
                st.progress(int(score * 10), text=f"Score: {score:.1f}/10")
                if skill == "Python": st.markdown("[📚 Learn Python Basics →](https://www.w3schools.com/python/)")
                elif skill == "SQL": st.markdown("[📚 Learn SQL Basics →](https://www.w3schools.com/sql/)")
                else: st.markdown(f"[📚 Practice {skill} →](https://www.google.com/search?q=how+to+improve+{skill}+skills)")
        if not has_weak_skills:
            st.success("Great job! All your skills are strong.")

        # --- REVIEW ANSWERS SECTION ADDED ---
        st.markdown("---")
        with st.expander("Click here to review your answers"):
            st.subheader("Your Answers")
            
            for i, q in enumerate(st.session_state.quiz):
                user_answer = st.session_state.answers.get(i)
                correct_answer = q.get('answer')
                
                st.markdown(f"**Question {i+1} ({q.get('skill', 'N/A')}):** {q.get('question', 'N/A')}")
                
                if user_answer == correct_answer:
                    st.success(f"Your answer: {user_answer} (Correct ✅)")
                else:
                    st.error(f"Your answer: {user_answer} (Incorrect ❌)")
                    st.info(f"Correct answer: {correct_answer}")
                
                st.markdown("---") 
        # --- END OF REVIEW ANSWERS ---

        # --- RETAKE QUIZ & SAVE BUTTONS ---
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Retake Assessment ↻"):
                st.session_state.page = "profile"
                st.session_state.profile_analyzed = True 
                st.rerun()
        
        with col2:
            if st.button("Save Profile & Finish"):
                with st.spinner("Saving your results..."):
                    final_result = {
                        **st.session_state.profile,
                        "overall_score": overall_percentage,
                        "skill_scores": {cat: score for cat, score in zip(categories, scores_out_of_10)},
                        "placement_prediction_ai": placement_chance, # Save the AI's prediction
                        "quiz_timestamp": pd.to_datetime('now')
                    }
                    results_collection.update_one(
                        {"email": st.session_state.email},
                        {"$set": final_result},
                        upsert=True
                    )
                    st.success("Your profile and results have been saved!")
                    st.session_state.page = "profile"
                    st.session_state.profile_analyzed = False 
                    time.sleep(2)
                    st.rerun()


# ==============================================================================
# ---                        TPO DASHBOARD                                   ---
# ==============================================================================
elif st.session_state.role == "tpo":
    
    st.title("📊 TPO Dashboard")
    
    try:
        live_data = list(results_collection.find({}, {"_id": 0})) 
        if not live_data:
            st.warning("No student data found in the database yet.")
            st.stop()
        
        df = pd.json_normalize(live_data)
        
        # --- TPO DASHBOARD USES AI PREDICTION ---
        if 'placement_prediction_ai' in df.columns:
            def set_readiness(chance):
                if chance > 0.75:
                    return 'Placement Ready'
                elif chance > 0.40:
                    return 'Needs Improvement'
                else:
                    return 'Needs Improvement'
                    
            df['Readiness'] = df['placement_prediction_ai'].apply(set_readiness)
            df['Prediction %'] = (df['placement_prediction_ai'] * 100).round(0)
        else:
             df['Readiness'] = df['overall_score'].apply(
                lambda x: 'Placement Ready' if x > 80 else 'Needs Improvement'
            )
             df['Prediction %'] = 'N/A'
        # --- END ---

    except Exception as e:
        st.error(f"Error reading from MongoDB: {e}")
        st.stop()
    
    # --- NEW TPO FILTER SECTION ---
    st.header("Filter Student Data")
    
    f_col1, f_col2 = st.columns(2)
    
    with f_col1:
        if 'department' in df.columns:
            dept_list = ["All"] + list(df['department'].unique())
        else:
            dept_list = ["All"]
        dept_filter = st.selectbox("Filter by Department", dept_list)
        name_search = st.text_input("Search by Name", placeholder="Enter student name...")

    with f_col2:
        if 'cgpa' in df.columns and not df.empty and df['cgpa'].notna().any():
            min_cgpa = float(df['cgpa'].min())
            max_cgpa = float(df['cgpa'].max())
            cgpa_range = st.slider(
                "Filter by CGPA Range", 
                min_value=min_cgpa, 
                max_value=max_cgpa, 
                value=(min_cgpa, max_cgpa)
            )
        else:
            cgpa_range = (0.0, 10.0)
    
    display_df = df.copy()

    if dept_filter != "All" and 'department' in display_df.columns: 
        display_df = display_df[display_df['department'] == dept_filter]
    
    if name_search and 'name' in display_df.columns:
        display_df = display_df[display_df['name'].str.contains(name_search, case=False, na=False)]

    if 'cgpa' in display_df.columns:
        display_df = display_df[
            (display_df['cgpa'] >= cgpa_range[0]) & 
            (display_df['cgpa'] <= cgpa_range[1])
        ]
    # --- END NEW TPO FILTER SECTION ---
    
    
    st.header("College-Wide Analytics (Filtered)")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Total Students", f"{len(display_df)}")
    with col2: st.metric("✅ Ready", f"{(display_df['Readiness'] == 'Placement Ready').sum()}")
    with col3: st.metric("⚠️ Needs Work", f"{(display_df['Readiness'] == 'Needs Improvement').sum()}")
    with col4: st.metric("Avg. Score", f"{display_df['overall_score'].mean():.0f}%" if not display_df.empty else "0%")
    st.markdown("---")
    
    st.header("Performance Overview (Filtered)")
    col_chart, col_table = st.columns([0.4, 0.6])
    
    with col_chart:
        st.subheader("Placement Readiness")
        if not display_df.empty and 'Readiness' in display_df.columns:
            pie_data = display_df['Readiness'].value_counts()
            fig_pie = px.pie(
                pie_data, values=pie_data.values, names=pie_data.index,
                hole=0.4, color=pie_data.index,
                color_discrete_map={'Placement Ready': '#0d9488', 'Needs Improvement': '#dc2626'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.warning("No data matches your filters.")
            
    with col_table:
        st.subheader("Student Performance Table")
        
        display_df['Readiness'] = display_df['Readiness'].apply(
            lambda x: f"✅ {x}" if x == 'Placement Ready' else f"❌ {x}"
        )
        
        columns_to_show = ['name', 'usn', 'department', 'cgpa', 'overall_score', 'Prediction %', 'Readiness', 'github_link']
        final_columns = [col for col in columns_to_show if col in display_df.columns]
        
        st.dataframe(
            display_df[final_columns],
            use_container_width=True
        )