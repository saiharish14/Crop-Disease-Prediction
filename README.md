# CropCare — Smart Crop Disease Prediction

A responsive Flask web application that helps farmers and agricultural users identify potential crop diseases from observed symptoms, location (pincode & soil type), growing season, and weather conditions, along with actionable treatment recommendations.

## Features

- **18 Supported Crops Across 3 Seasons:**
  - **Kharif:** Rice, Maize, Cotton, Soybean, Groundnut, Sorghum
  - **Rabi:** Wheat, Barley, Chickpea, Mustard, Peas, Linseed
  - **Zaid:** Watermelon, Muskmelon, Cucumber, Bitter Gourd, Pumpkin, Ridge Gourd
- **Smart Prediction Form (`/predict-form`):**
  - Supports both pre-selected crops from the homepage (`/predict-form?crop=rice`) and direct selection via the crop dropdown (`/predict-form`).
  - Automatically maps the selected crop to its growing season (`Kharif`, `Rabi`, `Zaid`).
  - Displays crop-specific reference symptoms and common diseases for guidance.
- **Location, Soil & Weather Auto-Fill:**
  - Selecting a pincode populates the **District** and **Soil Type** from `data/pincode_soil_map.csv`.
  - Fetches live temperature, humidity, and rainfall via the OpenWeather API when `OPENWEATHER_API_KEY` is configured, and falls back to season-aware defaults otherwise.
- **Disease Diagnosis & Treatment Advice:**
  - Predicts crop diseases using word-boundary, crop-aware symptom matching and environmental risk indicators, returning a confidence score and targeted treatment guidance.
- **Responsive Design:** Tested across small mobile (`320px`), mobile (`360px`), tablet (`768px`), laptop (`1024px`), and desktop (`1440px`) viewports.

## Project Structure

```text
├── app.py                      # Flask app, routes, weather helper, prediction & advice logic
├── crop_symptoms_data.py       # Reference symptoms and diseases per crop
├── run.py                      # Local runner with configurable port and browser launch
├── train.py                    # Model/scaler training helper (uses data/crop_data.csv)
├── requirements.txt            # Python dependencies
├── Procfile                    # Gunicorn entry point for deployment
├── .env.example                # Environment variable template
├── data/
│   ├── crop_data.csv           # Crop dataset
│   └── pincode_soil_map.csv    # Pincode -> District & Soil Type mapping
├── static/
│   ├── styles.css              # Shared stylesheet
│   └── images/
│       ├── cropcare-logo.svg   # Navbar brand logo
│       ├── favicon.svg         # Browser tab favicon
│       ├── watermelon.jpg      # Watermelon crop card image
│       └── placeholder.svg     # Fallback crop image
└── templates/
    ├── index.html              # Landing page & crop catalog
    └── form.html               # Disease prediction form & results view
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/saiharish14/crop-disease-prediction.git
cd crop-disease-prediction
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install packages:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your values:

```env
OPENWEATHER_API_KEY=your_openweather_api_key_here
FLASK_SECRET_KEY=your_flask_secret_key_here
```

> If `OPENWEATHER_API_KEY` is omitted, the app automatically uses seasonal fallback weather values.

### 4. Run the application

```bash
python run.py
```

Or using Flask CLI:

```bash
flask --app app run --host 127.0.0.1 --port 5000 --debug
```

*(If port `5000` is already in use, specify another port such as `--port 5050` or set `PORT=5050`.)*

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Renders the landing page and seasonal crop cards |
| `GET` | `/predict-form` | Renders the prediction form (accepts optional `?crop=<name>`) |
| `GET` | `/get-location` | Returns district, soil type, and weather for `pincode` and `season` |
| `GET` | `/get-crop-symptoms/<crop_name>` | Returns reference symptoms list for a crop |
| `GET` | `/get-crop-diseases/<crop_name>` | Returns reference diseases list for a crop |
| `POST` | `/predict` | Accepts JSON or form input and returns predicted disease, confidence, and advice |
