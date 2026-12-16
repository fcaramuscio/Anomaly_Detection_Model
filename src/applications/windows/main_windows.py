#importiamo i pacchetti necessari
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.applications.windows.preprocessing_windows import Preprocessing
from src.model.anomaly_detection_model import AnomalyDetection
import pandas as pd

#definiamo il percorso del dataset su cui applicare il preprocessing
path = (
    PROJECT_ROOT
    / "datasets"
    / "Train_Test_ToN_IoT"
    / "Train_Test_Windows_dataset"
    / "Train_Test_Windows_10.csv"
)

# applichiamo il preprocessing: lo split dev/test avviene PRIMA di
# imputazione, scaling e feature selection (vedi preprocessing_windows.py),
# quindi X_test/y_test non hanno mai influenzato nessuna decisione della
# pipeline -> valutazione finale senza leakage
X_dev, X_normal_dev, y_dev, dim, type_dev, X_test, y_test, type_test = Preprocessing(path)

#dimensione latente
latent_dim = 10

ad = AnomalyDetection(X_dev, X_normal_dev, y_dev, dim, latent_dim, type=type_dev)

# addestriamo il VAE solo sul dev set (solo campioni normali)
model = ad.train(epochs=150, patience=20, max_train_samples=5000)

# calibrazione bilanciata della soglia: usa le label, ma SOLO sui dati
# di dev non visti in training (mai il vero test set), ottimizzando
# macro_f1 così non si privilegia una classe sull'altra
threshold, _,_ = ad.calibrate_threshold_pr(
    model,
    calibration_fraction=0.20,
    metric="macro_f1",
    anomaly_ratio=10,
    plot_path=str(Path(__file__).resolve().parent / "pr_curve.png")
)

# valutazione finale sul VERO test set: mai visto in training, mai
# visto in calibrazione, mai visto nemmeno in imputazione/scaling/
# feature selection
predictions, errors = ad.test(model, threshold, X_eval=X_test, y_eval=y_test)
metrics = ad.evaluate(predictions, y_eval=y_test)

# ============================================================
# DIAGNOSTICA: recall per tipo di attacco. ddos+password sono il 74%
# di tutte le anomalie in questo dataset: se il recall aggregato
# sembra "perfetto" ma nasconde xss/injection/dos/scanning/mitm
# (il restante 26%) rilevati molto peggio, questa tabella lo rivela
# subito - type_test resta fuori da ogni fit, e' solo diagnostica
# ============================================================
diagnostics = pd.DataFrame({
    "type": type_test.values,
    "y_true": y_test.values,
    "predicted_anomaly": predictions,
    "reconstruction_error": errors
})

print("\n==========================================")
print("RECALL PER TIPO DI ATTACCO (solo anomalie)")
print("==========================================")
anomaly_rows = diagnostics[diagnostics["y_true"] == 1]
recall_by_type = (
    anomaly_rows.groupby("type")
    .agg(n_campioni=("predicted_anomaly", "size"),
         recall=("predicted_anomaly", "mean"),
         errore_medio=("reconstruction_error", "mean"))
    .sort_values("recall")
)
print(recall_by_type)

# ==========================================
# EXPLAINABILITY (report testuale via LLM)
# ==========================================
# Stesso test set/predizioni usati per le metriche e la diagnostica
# sopra. max_samples limita il numero di chiamate LLM: se superato,
# vengono tenuti i campioni con anomaly score più estremo.
ad.explain_anomalies(
    model,
    X_eval=X_test,
    y_eval=y_test,
    predictions=predictions,
    reconstruction_errors=errors,
    threshold=threshold,
    type_eval=type_test,
    output_path="explainability_report_windows.txt",
    llm_provider="groq",     # gratuito, nessuna restrizione EEA: chiave su https://console.groq.com/keys
    max_samples=30,
    include_cases=("FP", "FN"),  # solo gli errori del modello, nessun caso corretto
)