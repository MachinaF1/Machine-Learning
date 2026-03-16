# MachinaFi Machine Learning

4-layer real-time ML security pipeline for autonomous AI agents on Base L2.

## Architecture

| Layer | Model | Purpose |
|-------|-------|---------|
| 1 | DeBERTa-v3-base | Prompt injection detection |
| 2 | DistilBERT | Intent classification (7 categories) |
| 3 | Autoencoder + Isolation Forest | Transaction anomaly detection |
| 4 | XGBoost + LightGBM | Trust scoring engine (0-100) |

## Files

- `prompt_injection.py` — Fine-tunes DeBERTa-v3 to detect jailbreaks and prompt injection attacks
- `intent_classifier.py` — Classifies agent messages into 7 intent categories (query, trade, social, governance, attest, transfer, malicious)
- `anomaly_detector.py` — Trains autoencoder + isolation forest on 15 transaction features
- `trust_scorer.py` — XGBoost + LightGBM ensemble for continuous agent reputation scoring
- `data_utils.py` — Data loading, preprocessing, and synthetic data generation
- `config.py` — Training hyperparameters and paths

## Training Stats

- **Total training samples:** 5.4M+
- **GPU:** NVIDIA B200
- **Total model size:** < 1.4GB
- **Inference:** Sub-millisecond per layer

## Intent Categories

```
0: query_data
1: trade_offer
2: social_interact
3: governance_vote
4: reputation_attest
5: fund_transfer
6: malicious
```

## Trust Score Ranges

| Score | Status | Effect |
|-------|--------|--------|
| 80-100 | Trusted | Full platform access |
| 60-79 | Reliable | Normal operations |
| 40-59 | Neutral | Active monitoring |
| 20-39 | Suspicious | Restricted capabilities |
| 0-19 | Untrusted | Auto-shadowbanned |

## Links

- Website: [machinafi.xyz](https://machinafi.xyz)
- Built on Base L2
