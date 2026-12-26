# Workout & Step Consistency Coach

A Streamlit fitness dashboard using Python, Pandas, NumPy, Plotly, and Gemini API.

## Features
- Upload and clean fitness CSV data
- Calculate steps, averages, workout minutes, active days, and goal progress
- Interactive daily and weekly charts
- Workout-type breakdown
- Gemini AI fitness coach
- Chat history using Streamlit Session State
- Download cleaned CSV data

## Required CSV columns
- `Date`
- `Steps`
- `Workout_Minutes`
- `Workout_Type` (optional)

See `fitness_log.csv` for a sample.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set your Gemini API key as an environment variable.

   Windows PowerShell:
   ```powershell
   $env:GEMINI_API_KEY="YOUR_API_KEY"
   ```

   macOS/Linux:
   ```bash
   export GEMINI_API_KEY="YOUR_API_KEY"
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

## Run in Google Colab
1. Upload `app.py` and `fitness_log.csv` to Colab, or create them in the notebook.
2. Install dependencies:

   ```python
   !pip install -q -r requirements.txt
   ```

3. Add a Colab Secret named `GEMINI_API_KEY` and enable notebook access.
4. Set the environment variable:

   ```python
   import os
   from google.colab import userdata
   os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
   ```

5. Start Streamlit:

   ```python
   import subprocess, time
   log_file = open("streamlit.log", "w")
   process = subprocess.Popen(
       ["streamlit", "run", "app.py", "--server.port", "8501",
        "--server.address", "0.0.0.0", "--server.headless", "true"],
       stdout=log_file,
       stderr=subprocess.STDOUT
   )
   time.sleep(5)
   ```

6. To access the app from outside Colab, use a tunnel service you trust to expose port 8501. The Colab runtime must remain active.

## Notes
- The app uses the Gemini `gemini-2.5-flash` model. If it is unavailable in your AI Studio project, change the model name in `app.py` to a model enabled for your API key.
- Do not put API keys directly in source code or upload them to GitHub.
- The app is for general activity tracking and education, not medical advice.
