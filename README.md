# Aim4Next - GenAI Investor Scout

AI-powered investment opportunity discovery and analysis platform.

## Features

- 🔍 **Smart Company Scouting** - AI-driven company discovery
- 📊 **Intelligent Scoring** - Multi-factor investment scoring
- 💬 **AI Chat Interface** - Interactive company analysis
- 📈 **Portfolio Tracking** - Save and export investment picks
- ⚙️ **Customizable Profiles** - Personalized investment criteria

## Setup

1. Clone the repository:
    ```bash
    git clone <your-repo-url>
    cd scout_app
    ```

2. Create and activate virtual environment:
    ```bash
    python -m venv .venv
    .venv\Scripts\activate  # Windows
    source .venv/bin/activate  # macOS/Linux
    ```

3. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

4. Create `.env` file with your OpenAI API key:
    ```bash
    openai_api_key=your-openai-api-key-here
    ```

5. Run the application:
    ```bash
    streamlit run scout_app.py
    ```

## Usage

1. Configure your investor profile in the sidebar
2. Click "Run Scout" to discover companies
3. Review and analyze ranked candidates
4. Use the AI chat to ask specific questions
5. Save interesting companies for later review

## Requirements

- Python 3.8+
- OpenAI API key (optional, for AI chat features)

## License

MIT License

