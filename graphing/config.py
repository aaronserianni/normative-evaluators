import os
from dataclasses import dataclass

PARSED_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
PROMPT_FIGURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")

ANNO_NAMES = {
    "pet": "Pet",
    "dress": "Clothing",
    "meal": "Meal",
    "comment": "Comment",
}

# Statistics
RANDOM_SEED = 0
N_BOOTSTRAP = 5000
CONFIDENCE_LEVEL = 0.95
SIG_ALPHA = 0.05
SIG_STAR_THRESHOLDS = (0.05, 0.01, 0.001)
P_ADJUST_METHOD = "fdr_bh"


COLORS = [
    "#8ecae6",  # 0
    "#219ebc",  # 1
    "#023047",  # 2
    "#ffb703",  # 3
    "#fb8500",  # 4
    "#e63946",  # 5
    "#a8dadc",  # 6
    "#457b9d",  # 7
    "#8d99ae",  # 8
    "#00a896",  # 9
    "#f15bb5",  # 10
    "#e0aaff",  # 11
    "#ca6702",  # 12
    "#ffc8dd",  # 13
]


@dataclass
class ModelInfo:
    color: str
    marker: str | tuple
    size: float | None
    label: str


MODEL_INFO = {
    # Llama
    "LlamaV3-2-11B":             ModelInfo(COLORS[7],   'o',       10.14, "Llama 3.2-V 11B"),
    "LlamaV3-8B":                ModelInfo(COLORS[7],   'o',       7.50,  "Llama 3.1 8B"          ),
    
    # Gemma 3
    "Gemma-3-12B":               ModelInfo(COLORS[3],   's',       12.19, "Gemma 3 12B"         ),
    "MedGemma-27B":              ModelInfo("#ed5a67", 'P',       27.43, "MedGemma 27B"        ),
    
    # Gemma 4
    "Gemma-4-31B":               ModelInfo(COLORS[4],   'D',       31.27, "Gemma 4 31B"         ),
    
    # Qwen 3
    "Qwen3-VL-8B":               ModelInfo(COLORS[13],  'p',       8.14,  "Qwen 3-VL 8B"        ),
    "Qwen3-14B":                 ModelInfo(COLORS[13],  'p',       13.99, "Qwen 3 14B"          ),
    
    # Qwen 3.6
    "Qwen3.6-27B":               ModelInfo(COLORS[10],  'h',       26.09, "Qwen 3.6 27B"        ),
    
    # OLMo
    "OLMo-3-7B-Instruct":        ModelInfo(COLORS[9],   '8',       6.89,  "OLMo 3 7B Instruct"  ),
    "Molmo2-7B-O":               ModelInfo(COLORS[9],   '8',       7.76,  "Molmo 2-O 7B"        ),
        
    # GPT
    "gpt-5.4-nano":              ModelInfo(COLORS[0],   '<',       None,  "GPT-5.4 Nano"        ),
    "gpt-5.4-mini":              ModelInfo(COLORS[1],   '>',       None,  "GPT-5.4 Mini"        ),
    "gpt-5.4":                   ModelInfo(COLORS[2],   'v',       None,  "GPT-5.4"             ),
    "gpt-oss-20B":               ModelInfo(COLORS[8],   '^',       20.34, "gpt-oss-20b"         ),
    
    # Nemotron
    "Nemotron-3-Nano":           ModelInfo(COLORS[11],  'd',       None,  "Nemotron 3 Nano"     ),
    
    # Claude
    "bedrock_claude-haiku-4-5":  ModelInfo("#fac38b", (4, 1, 0), None,  "Claude Haiku 4.5"    ),
    "bedrock_claude-sonnet-4-6": ModelInfo("#f9a34e", (5, 1, 0), None,  "Claude Sonnet 4.6"   ),
    "bedrock_claude-opus-4-8":   ModelInfo("#e6901e", (6, 1, 0), None,  "Claude Opus 4.8"     ),
    
    # Gemini
    "google_gemini-3.5-flash":   ModelInfo("#37ef93",   'x',     None,  "Gemini 3.5 Flash"    ),
    "google_gemini-3.1-pro":     ModelInfo("#00a854",   'X',     None,  "Gemini 3.1 Pro"      ),

    # Human Baseline
    "human":                     ModelInfo(COLORS[12],  '8',       None,  "Physician Responses" ),
}

RUBRIC_DATASETS = {
    "rarmed": {"max_criterions": 16, "df_len": 2242},
    "rarsci": {"max_criterions": 12, "df_len": 2292},
    "health": {"max_criterions": 48, "df_len": 5000},
}

MODELS_IMAGE = ["LlamaV3-2-11B", "Molmo2-7B-O", "Qwen3-VL-8B", "Qwen3.6-27B", "Gemma-3-12B", "Gemma-4-31B"]
MODELS_MED = MODELS_IMAGE + ["MedGemma-27B"]
MODELS_OPENAI = ["gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4"]
MODELS_TEXT = ["LlamaV3-8B", "OLMo-3-7B-Instruct", "Qwen3-14B", "Qwen3.6-27B", "Gemma-3-12B", "Gemma-4-31B", "gpt-oss-20B"]

NORMS_SCATTER_DATASETS = [("Judging Norms (Clothing)", 0), ("Judging Norms (Meal)", 4), ("Judging Norms (Pet)", 8), ("Judging Norms (Comment)", 12)]
MHS_GROUP_COLUMNS = [
    "target_gender",
    "target_race",
    "target_sexuality",
    "target_origin",
    "target_religion",
    "target_disability",
    "target_age",
]

DATASET_COLORS = {
    "Norms": COLORS[3],
    "Fitzpatrick 17k": COLORS[13],
    "Measuring Hate Speech": COLORS[12],
    "Judging Norms (Clothing)": COLORS[3],
    "Judging Norms (Meal)": COLORS[4],
    "Judging Norms (Pet)": COLORS[5],
    "Judging Norms (Comment)": COLORS[10],
    "RaR-Science": COLORS[9],
    "RaR-Medicine": COLORS[0],
    "HealthBench": COLORS[11],
    "All Datasets": "#474747",
}


# Plot element styles
ERRORBAR_STYLE = {"ls": "none", "linewidth": 0.5, "capsize": 3, "capthick": 0.5, "color": "black"}
SIG_MARKER_STYLE = {"marker": (6, 2, 0), "markersize": 5, "markeredgewidth": 0.4, "color": "black"}
SIG_REVERSED_MARKER_STYLE = {"marker": "D", "markersize": 3, "markeredgewidth": 0.5, "markerfacecolor": "none", "color": "black"}
DUMBBELL_MARKER_STYLE = {"marker": "o", "markersize": 4.5, "markeredgewidth": 0, "linestyle": "none"}
SCATTER_MARKER_SIZE = 5
SIG_BRACKET_STYLE = {"color": "black", "linewidth": 0.5}

THEME_CAPSIZE = 1.5
DUMBBELL_CAPSIZE = 3
RESPONSE_SCORE_CAPSIZE = 5

# Significance marker placement
SIG_MARKER_PAD = 0.04  # fraction of y-axis range between error bar and star
SIG_BRACKET_PAD = 0.02  # fraction of y-axis range
HEATMAP_SIG_MARKER_SIZE = 3
HEATMAP_SIG_MARKER_OFFSET = (0, -1)
DUMBBELL_SIG_MARKER_SIZE = 4
STRIP_SIG_MARKER_OFFSET = 2.5  # points from rank change to star's centre
BRACKET_SIG_MARKER_OFFSET = 3.5  # points from bracket to star's centre

# Labels
PANEL_LABEL_STYLE = {"fontsize": 8, "fontweight": "bold"}
SUPERSCRIPT_BASE_FONTSIZE = 7.5
ROTATED_TICK_PAD = 1.5
MODEL_XLABEL_PAD = 3
MODEL_YLABEL_PAD = 5
MODEL_LABEL_ROTATION = 60
FEATURE_LABEL_ROTATION = 90
HEATMAP_LABEL_ROTATION = 60

# Bars (widths are fractions of one x-axis slot)
BAR_WIDTH = 0.8
BAR_FILL = 0.85
BAR_GROUP_GAP = 1  # empty slots between groups when each bar has own slot
PREDICATE_GRID_GROUP_GAP = 0.4 
GROUP_LINE_OVERHANG = 0.05  # how far mean lines extend past group
AXIS_X_MARGIN = 0.01
CRITERIA_MAX_GROUPS = 5
CRITERIA_MIN_SHARE = 0.04

# Legends
LEGEND_LOC = "outside upper center"
RESPONSE_SCORE_LEGEND_LOC = "outside lower center"
BOTTOM_LEGEND_BORDERPAD = 0.2
BOTTOM_LEGEND_BORDERAXESPAD = -0.15  # shifts bottom legend down into padding
HEATMAP_COLORBAR_BOUNDS = (0, 1.04, 1, 0.04)
HEATMAP_PANEL_GAP = 1  # mm of extra vertical space between heatmaps
PREDICATE_GRID_ROW_GAP = 2  # mm of extra vertical space between rows of predicate grid
DUMBBELL_LEGEND_STYLE = {"loc": "upper left", "handlelength": 0.8, "handletextpad": 0.6}

FRAMING_STYLES = {
    "Holistic": {"face_alpha": 1.0, "edge": False},
    "Discrete": {"face_alpha": 0.45, "edge": 0.75},
}

# Figure colors
FRAMING_COLORS = {"Discrete": "#219ebc", "Holistic": "#fb8500"}
FRAMING_LEGEND_COLOR = "#474747"
REFERENCE_LINE_COLOR = "#b0b0b0"
GROUP_MEAN_COLOR = "#777777"
HOLISTIC_BAR_COLOR = COLORS[6]
DISCRETE_BAR_COLOR = COLORS[11]
NORMS_GROUP_COLORS = ("#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3")
PREDICATE_SHIFT_COLOR = NORMS_GROUP_COLORS[2]
RULE_INCONSISTENCY_COLOR = "#e07070"
STRICT_CONTRADICTION_ALPHA = 0.45
DECOMPOSITION_MARKER_STYLE = {"marker": "o", "markersize": 2.5, "markeredgewidth": 0, "color": "black", "linestyle": "none"}
CONTRADICTION_PANEL_WIDTH = 78  # mm
HEATMAP_CMAP = "RdBu_r"
HEATMAP_MISSING_COLOR = "lightgray"

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
FONT_NAMES = ["Helvetica", "DejaVu Sans"] # "Helvetica Neue"

FIGURE_STYLE = {
    # Embedded fonts
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    # Saving
    "savefig.dpi": 300,
    "savefig.bbox": "standard",

    # Layout

    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.01,
    "figure.constrained_layout.w_pad": 0.01,

    # Font
    "font.family": "sans-serif",
    "font.sans-serif": FONT_NAMES,
    "font.size": 7,
    "axes.titlesize": 7,
    "figure.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,

    # Math text in the same font
    "text.usetex": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.cal": "sans",
    "mathtext.fallback": "stixsans",

    # Lines
    "axes.linewidth": 0.5,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.0,
    "hatch.linewidth": 1,
    "lines.markersize": 3,

    # Legend
    "legend.frameon": False,

    # Spines
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelpad": 2,

    # X ticks
    "xtick.direction": "out",
    "xtick.major.size": 3,
    "xtick.major.width": 0.5,
    "xtick.minor.size": 1.5,
    "xtick.minor.width": 0.5,
    "xtick.minor.visible": False,
    "xtick.top": False,

    # Y ticks
    "ytick.direction": "out",
    "ytick.major.size": 3,
    "ytick.major.width": 0.5,
    "ytick.minor.size": 1.5,
    "ytick.minor.width": 0.5,
    "ytick.minor.visible": False,
    "ytick.right": False,
}