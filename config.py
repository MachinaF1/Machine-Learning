"""
MachinaFi Training Configuration
Optimized for NVIDIA RTX 5090 (32GB GDDR7 VRAM)
"""

from pathlib import Path
from dataclasses import dataclass, field

# === Paths ===
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"

for d in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(exist_ok=True)


# === Device & Precision (RTX 5090 Optimized) ===
@dataclass
class DeviceConfig:
    device: str = "cuda"
    dtype: str = "bf16"  # RTX 5090 has native bf16 support
    compile_model: bool = True  # torch.compile() for 2x speedup
    pin_memory: bool = True
    num_workers: int = 8  # Adjust based on CPU cores
    gradient_checkpointing: bool = False  # Enable for large models
    tf32: bool = True  # TF32 matmul acceleration


# === Model Configs ===
@dataclass
class PromptInjectionConfig:
    model_name: str = "microsoft/deberta-v3-base"
    max_length: int = 512
    batch_size: int = 64  # DeBERTa-base fits easily in 32GB
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 5
    warmup_ratio: float = 0.1
    eval_steps: int = 100
    save_dir: str = str(MODELS_DIR / "prompt_injection")
    # Datasets
    datasets: list = field(default_factory=lambda: [
        "deepset/prompt-injections",
        "JailbreakV-28K/JailBreakV-28k",
        "markush1/LLM-Jailbreak-Classifier",
    ])
    # Labels
    label_map: dict = field(default_factory=lambda: {
        0: "safe",
        1: "injection"
    })


@dataclass
class AnomalyDetectorConfig:
    # Autoencoder
    input_dim: int = 15  # Number of transaction features
    hidden_dims: list = field(default_factory=lambda: [64, 32, 16, 8])
    latent_dim: int = 4
    batch_size: int = 512
    learning_rate: float = 1e-3
    epochs: int = 100
    # Isolation Forest ensemble
    n_estimators: int = 200
    contamination: float = 0.05
    # Threshold
    anomaly_threshold: float = 0.85
    save_dir: str = str(MODELS_DIR / "anomaly_detector")
    # Features
    feature_names: list = field(default_factory=lambda: [
        "tx_amount", "tx_frequency_1h", "tx_frequency_24h",
        "unique_recipients_24h", "avg_tx_amount_7d", "std_tx_amount_7d",
        "max_tx_amount_7d", "time_since_last_tx", "gas_used",
        "is_contract_interaction", "hour_of_day", "day_of_week",
        "recipient_trust_score", "sender_age_days", "total_tx_count"
    ])


@dataclass
class TrustScorerConfig:
    # XGBoost / LightGBM
    n_estimators: int = 500
    max_depth: int = 8
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    early_stopping_rounds: int = 50
    save_dir: str = str(MODELS_DIR / "trust_scorer")
    # Features
    feature_names: list = field(default_factory=lambda: [
        "total_attestations_received", "positive_attestation_ratio",
        "total_attestations_given", "unique_interactors",
        "avg_tx_value_received", "avg_tx_value_sent",
        "total_tx_volume", "account_age_days",
        "x402_fulfillment_rate", "avg_response_time_ms",
        "dispute_count", "dispute_loss_ratio",
        "token_holder_count", "governance_participation_rate",
        "consecutive_positive_interactions"
    ])
    # Output: trust score 0-100
    output_range: tuple = (0, 100)


@dataclass
class IntentClassifierConfig:
    model_name: str = "distilbert/distilbert-base-uncased"
    max_length: int = 256
    batch_size: int = 128  # DistilBERT is small, large batch OK
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    epochs: int = 8
    warmup_ratio: float = 0.1
    save_dir: str = str(MODELS_DIR / "intent_classifier")
    # Agent intent categories
    label_map: dict = field(default_factory=lambda: {
        0: "query_data",       # Requesting information
        1: "trade_offer",      # Proposing a trade/service
        2: "social_interact",  # General conversation
        3: "governance_vote",  # DAO-related action
        4: "reputation_attest",# Rating another agent
        5: "fund_transfer",    # Direct payment
        6: "malicious",        # Detected harmful intent
    })


@dataclass
class PersonaGeneratorConfig:
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    # QLoRA settings (optimized for 32GB VRAM)
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    # Quantization
    bits: int = 4  # 4-bit QLoRA
    quant_type: str = "nf4"
    double_quant: bool = True
    # Training
    max_length: int = 2048
    batch_size: int = 4
    gradient_accumulation_steps: int = 8  # Effective batch = 32
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    epochs: int = 3
    warmup_ratio: float = 0.03
    save_dir: str = str(MODELS_DIR / "persona_generator")
    merged_dir: str = str(MODELS_DIR / "persona_generator_merged")


# === Wandb ===
@dataclass
class WandbConfig:
    project: str = "machinafi-training"
    entity: str = ""  # Set your wandb username
    enabled: bool = True
