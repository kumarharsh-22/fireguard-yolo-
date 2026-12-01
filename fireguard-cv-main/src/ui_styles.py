"""
src/ui_styles.py - Design system and CSS injection for FireGuard Command Center.
"""

def get_command_center_css() -> str:
    """Returns custom CSS for the dark command-center aesthetic."""
    return """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Global Reset & Base */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .stApp {
        background-color: #0B0F19 !important;
        color: #E5E7EB !important;
    }
    
    header[data-testid="stHeader"] {
        background-color: rgba(11, 15, 25, 0.8) !important;
        backdrop-filter: blur(8px);
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1F2937 !important;
    }
    
    /* Sidebar Brand Section */
    .brand-container {
        padding: 16px 8px 20px 8px;
        border-bottom: 1px solid #1F2937;
        margin-bottom: 20px;
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F9FAFB;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-title span.flame {
        color: #E87532;
        text-shadow: 0 0 12px rgba(232, 117, 50, 0.4);
    }
    .brand-subtitle {
        font-size: 0.72rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #9CA3AF;
        margin-top: 4px;
    }
    
    /* Sleek Radio Navigation & Controls (Eliminates Default Clunky Radio Dots Everywhere) */
    div[role="radiogroup"] input[type="radio"] {
        display: none !important;
    }
    div[role="radiogroup"] div[data-testid="stMarkdownContainer"] p {
        margin: 0 !important;
        color: inherit !important;
    }

    /* Sidebar Radio Navigation */
    div[data-testid="stSidebar"] div[role="radiogroup"] {
        display: flex;
        flex-direction: column;
        gap: 4px;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 9px 14px;
        margin: 0;
        cursor: pointer;
        transition: all 0.18s ease-in-out;
        color: #9CA3AF !important;
        font-weight: 500;
        font-size: 0.9rem;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: #1A2234;
        color: #F3F4F6 !important;
        border-color: #2D3748;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
    div[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: rgba(232, 117, 50, 0.12) !important;
        border-color: rgba(232, 117, 50, 0.45) !important;
        color: #F97316 !important;
        font-weight: 600;
    }

    /* Horizontal Segmented Radio Filter Pills */
    div[role="radiogroup"]:not([data-testid="stSidebar"] *) {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
    }
    div[role="radiogroup"]:not([data-testid="stSidebar"] *) > label {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 6px;
        padding: 6px 14px;
        margin: 0;
        cursor: pointer;
        transition: all 0.15s ease-in-out;
        color: #9CA3AF !important;
        font-weight: 500;
        font-size: 0.85rem;
    }
    div[role="radiogroup"]:not([data-testid="stSidebar"] *) > label:hover {
        background: #1A2234;
        color: #F3F4F6 !important;
        border-color: #374151;
    }
    div[role="radiogroup"]:not([data-testid="stSidebar"] *) > label[data-checked="true"],
    div[role="radiogroup"]:not([data-testid="stSidebar"] *) > label:has(input:checked) {
        background: rgba(232, 117, 50, 0.15) !important;
        border-color: rgba(232, 117, 50, 0.6) !important;
        color: #F97316 !important;
        font-weight: 600;
        box-shadow: 0 0 8px rgba(232, 117, 50, 0.2);
    }

    /* Page Header Styles */
    .dashboard-header {
        margin-bottom: 24px;
        padding-bottom: 12px;
        border-bottom: 1px solid #1F2937;
    }
    .dashboard-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F9FAFB;
        letter-spacing: -0.02em;
        margin: 0 0 4px 0;
    }
    .dashboard-subtitle {
        font-size: 0.88rem;
        color: #9CA3AF;
        margin: 0;
    }

    /* KPI Cards */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 24px;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 18px 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        transition: transform 0.15s ease, border-color 0.15s ease;
    }
    .kpi-card:hover {
        border-color: #374151;
        transform: translateY(-2px);
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9CA3AF;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.65rem;
        font-weight: 700;
        color: #F9FAFB;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #6B7280;
        margin-top: 6px;
    }

    /* Content Surfaces / Panels */
    .panel-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 20px;
        margin-bottom: 20px;
    }
    .panel-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #F3F4F6;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    /* Alert Banners */
    .alert-banner {
        padding: 14px 18px;
        border-radius: 6px;
        font-size: 0.95rem;
        font-weight: 600;
        margin: 16px 0;
        display: flex;
        align-items: center;
        gap: 12px;
        letter-spacing: -0.01em;
    }
    .alert-high {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.4);
        color: #FCA5A5;
    }
    .alert-medium {
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.4);
        color: #FCD34D;
    }
    .alert-safe {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #6EE7B7;
    }

    /* Badges */
    .badge-pill {
        display: inline-flex;
        align-items: center;
        padding: 3px 9px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }
    .badge-fire {
        background: rgba(239, 68, 68, 0.2);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.5);
    }
    .badge-smoke {
        background: rgba(56, 189, 248, 0.2);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.5);
    }
    .badge-ready {
        background: rgba(16, 185, 129, 0.2);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }

    /* Primary and Secondary Buttons */
    div.stButton > button[kind="primary"] {
        background-color: #E87532 !important;
        border: 1px solid #C25E22 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 6px !important;
        padding: 8px 20px !important;
        transition: all 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #F97316 !important;
        box-shadow: 0 0 12px rgba(232, 117, 50, 0.4) !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #1F2937 !important;
        border: 1px solid #374151 !important;
        color: #D1D5DB !important;
        font-weight: 500 !important;
        border-radius: 6px !important;
        padding: 8px 18px !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #2D3748 !important;
        color: #F3F4F6 !important;
        border-color: #4B5563 !important;
    }

    /* Custom Slider Styling */
    div[data-testid="stSlider"] div[role="slider"] {
        background-color: #E87532 !important;
        border: 2px solid #FFFFFF !important;
        box-shadow: 0 0 8px rgba(232, 117, 50, 0.6) !important;
    }
    div[data-testid="stSlider"] [data-baseweb="slider"] div {
        color: #E5E7EB;
    }

    /* Expander Styling */
    div[data-testid="stExpander"] {
        background-color: #111827 !important;
        border: 1px solid #1F2937 !important;
        border-radius: 6px !important;
        margin-bottom: 14px !important;
    }
    div[data-testid="stExpander"] details summary {
        color: #E5E7EB !important;
        font-weight: 600 !important;
    }

    /* Dataframe and Table Styling */
    div[data-testid="stDataFrame"], .stTable {
        border: 1px solid #1F2937 !important;
        border-radius: 6px !important;
        background-color: #111827 !important;
    }

    /* Code chips */
    code {
        font-family: 'JetBrains Mono', monospace !important;
        background-color: #1F2937 !important;
        color: #F97316 !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
        font-size: 0.85em !important;
    }
</style>
"""
