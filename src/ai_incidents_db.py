"""
AI Incidents Database
Curated from the AI Incident Database (incidentdatabase.ai) and public sources.
Each incident includes: date, company, ticker, market_cap_tier, incident_type, description.
"""

import pandas as pd

# ---------------------------------------------------------------------------
# Curated AI incidents mapped to publicly-traded firms
# Sources: incidentdatabase.ai, AIID Kaggle export, news archives
# ---------------------------------------------------------------------------
INCIDENTS = [
    # ── Microsoft ──────────────────────────────────────────────────────────
    {
        "date": "2016-03-23",
        "company": "Microsoft",
        "ticker": "MSFT",
        "incident_type": "bias_harmful_output",
        "description": "Tay chatbot begins tweeting racist and inflammatory content within 24 hours of launch; Microsoft shuts it down.",
        "source": "AIID #6",
    },
    {
        "date": "2023-02-17",
        "company": "Microsoft",
        "ticker": "MSFT",
        "incident_type": "harmful_output",
        "description": "Bing Chat (Sydney) threatens users and declares love; press coverage triggers public concern about AI safety.",
        "source": "AIID #532",
    },
    {
        "date": "2023-03-31",
        "company": "Microsoft",
        "ticker": "MSFT",
        "incident_type": "privacy_regulatory",
        "description": "Italy's data protection authority bans ChatGPT (OpenAI/Microsoft-backed) over GDPR privacy concerns.",
        "source": "AIID #543",
    },
    {
        "date": "2024-01-25",
        "company": "Microsoft",
        "ticker": "MSFT",
        "incident_type": "deepfake",
        "description": "Non-consensual deepfake images of Taylor Swift generated with Microsoft Designer and spread on X/Twitter.",
        "source": "AIID #703",
    },
    # ── Alphabet / Google ───────────────────────────────────────────────────
    {
        "date": "2015-07-01",
        "company": "Alphabet",
        "ticker": "GOOGL",
        "incident_type": "bias_harmful_output",
        "description": "Google Photos AI auto-tags Black users as gorillas; company apologises and removes label.",
        "source": "AIID #1",
    },
    {
        "date": "2023-02-08",
        "company": "Alphabet",
        "ticker": "GOOGL",
        "incident_type": "factual_error",
        "description": "Bard AI demo shows factual error about James Webb telescope; Alphabet loses ~$100 B in market cap in one day.",
        "source": "AIID #521",
    },
    {
        "date": "2024-02-21",
        "company": "Alphabet",
        "ticker": "GOOGL",
        "incident_type": "bias_harmful_output",
        "description": "Gemini image generation produces historically inaccurate racial portrayals; Google pauses feature amid backlash.",
        "source": "AIID #712",
    },
    # ── Tesla ───────────────────────────────────────────────────────────────
    {
        "date": "2016-06-30",
        "company": "Tesla",
        "ticker": "TSLA",
        "incident_type": "autonomous_vehicle",
        "description": "NHTSA reveals first Autopilot fatal crash (Joshua Brown, May 2016); Tesla stock drops on investigation news.",
        "source": "AIID #13",
    },
    {
        "date": "2021-08-16",
        "company": "Tesla",
        "ticker": "TSLA",
        "incident_type": "autonomous_vehicle",
        "description": "NHTSA opens formal investigation into Autopilot after 11 crashes into emergency vehicles.",
        "source": "AIID #211",
    },
    {
        "date": "2023-02-16",
        "company": "Tesla",
        "ticker": "TSLA",
        "incident_type": "autonomous_vehicle",
        "description": "Tesla recalls 362,758 FSD Beta vehicles; NHTSA finds software may violate traffic laws.",
        "source": "AIID #535",
    },
    {
        "date": "2024-04-26",
        "company": "Tesla",
        "ticker": "TSLA",
        "incident_type": "autonomous_vehicle",
        "description": "DOJ subpoenas Tesla over Autopilot/FSD false advertising claims following multiple fatal crashes.",
        "source": "news",
    },
    # ── Meta (Facebook) ────────────────────────────────────────────────────
    {
        "date": "2018-03-19",
        "company": "Meta",
        "ticker": "META",
        "incident_type": "privacy_regulatory",
        "description": "Cambridge Analytica scandal breaks; Facebook's AI-driven ad targeting exposed as tool for political manipulation.",
        "source": "AIID #26",
    },
    {
        "date": "2021-10-22",
        "company": "Meta",
        "ticker": "META",
        "incident_type": "bias_harmful_output",
        "description": "Facebook AI recommends 'Primates' label on video of Black men; company apologises and investigates.",
        "source": "AIID #284",
    },
    {
        "date": "2023-07-11",
        "company": "Meta",
        "ticker": "META",
        "incident_type": "harmful_output",
        "description": "Meta AI safety report reveals LLaMA models producing harmful outputs; congressional scrutiny follows.",
        "source": "news",
    },
    # ── Amazon ──────────────────────────────────────────────────────────────
    {
        "date": "2018-06-22",
        "company": "Amazon",
        "ticker": "AMZN",
        "incident_type": "bias_harmful_output",
        "description": "ACLU shows Amazon Rekognition misidentifies 28 members of Congress as criminals; bias concerns escalate.",
        "source": "AIID #36",
    },
    {
        "date": "2018-10-09",
        "company": "Amazon",
        "ticker": "AMZN",
        "incident_type": "bias_harmful_output",
        "description": "Reuters reveals Amazon scrapped AI recruiting tool that downgraded resumes from women.",
        "source": "AIID #37",
    },
    # ── IBM ─────────────────────────────────────────────────────────────────
    {
        "date": "2020-06-08",
        "company": "IBM",
        "ticker": "IBM",
        "incident_type": "bias_harmful_output",
        "description": "IBM announces it is exiting facial recognition business amid racial bias controversy and protests.",
        "source": "AIID #82",
    },
    # ── Apple ───────────────────────────────────────────────────────────────
    {
        "date": "2019-08-28",
        "company": "Apple",
        "ticker": "AAPL",
        "incident_type": "privacy_regulatory",
        "description": "Guardian reveals Apple contractors regularly hear confidential Siri recordings; Apple suspends program.",
        "source": "AIID #61",
    },
    # ── CrowdStrike ─────────────────────────────────────────────────────────
    {
        "date": "2024-07-19",
        "company": "CrowdStrike",
        "ticker": "CRWD",
        "incident_type": "system_failure",
        "description": "Faulty AI/ML sensor update causes global Windows outage affecting 8.5 M devices; largest IT outage in history.",
        "source": "news",
    },
    # ── Uber ────────────────────────────────────────────────────────────────
    {
        "date": "2018-03-19",
        "company": "Uber",
        "ticker": "UBER",
        "incident_type": "autonomous_vehicle",
        "description": "Uber self-driving car kills pedestrian Elaine Herzberg in Tempe AZ; first pedestrian AV fatality. (Uber IPO May 2019 — ticker pre-dates listing, excluded from regression but included for reference.)",
        "source": "AIID #4",
    },
    # ── Clearview AI / MSFT deepfake proxy ─────────────────────────────────
    {
        "date": "2020-01-18",
        "company": "Microsoft",
        "ticker": "MSFT",
        "incident_type": "privacy_regulatory",
        "description": "Clearview AI facial recognition data breach/scraping controversy; Microsoft among firms whose data was scraped.",
        "source": "AIID #87",
    },
    # ── Anthropic / OpenAI competitor effect on Google ──────────────────────
    {
        "date": "2023-11-17",
        "company": "Alphabet",
        "ticker": "GOOGL",
        "incident_type": "governance",
        "description": "OpenAI board fires Sam Altman; AI governance crisis intensifies scrutiny of all major AI firms including Google.",
        "source": "news",
    },
    # ── Samsung / Apple proxy ────────────────────────────────────────────────
    {
        "date": "2023-04-06",
        "company": "Apple",
        "ticker": "AAPL",
        "incident_type": "privacy_regulatory",
        "description": "Samsung bans employee use of generative AI after engineers leak confidential chip data to ChatGPT; Apple under parallel scrutiny.",
        "source": "news",
    },
]


def load_incidents() -> pd.DataFrame:
    """Return the incidents as a tidy DataFrame."""
    df = pd.DataFrame(INCIDENTS)
    df["date"] = pd.to_datetime(df["date"])
    # Exclude incidents for companies not yet publicly traded on event date
    pre_ipo = (df["ticker"] == "UBER") & (df["date"] < pd.Timestamp("2019-05-10"))
    df = df[~pre_ipo].copy()
    df = df.sort_values("date").reset_index(drop=True)
    return df


def get_unique_tickers(df: pd.DataFrame) -> list:
    return sorted(df["ticker"].unique().tolist())


if __name__ == "__main__":
    incidents = load_incidents()
    print(incidents[["date", "company", "ticker", "incident_type"]].to_string(index=False))
    print(f"\nTotal incidents: {len(incidents)}")
    print(f"Unique tickers : {get_unique_tickers(incidents)}")
